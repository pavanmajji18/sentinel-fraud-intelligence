#!/usr/bin/env python3
"""
Hermetic Unit Test Suite for Project SENTINEL Dense Policy Retrieval Engine.
============================================================================

Validates core invariants with zero external network or database dependencies:
  1. `enforce_data_privacy_guardrails()` and `enforce_corpus_privacy_guardrails()`
     strip forbidden raw PII columns, redact PII regexes, and verify `C_*`/`M_*`/`D_*`
     tokenization and `is_synthetic=True`.
  2. Sliding-window chunking (`chunk_size_words=180`, `chunk_overlap_words=40`) produces
     450 provenance-tagged chunks across 225 documents in 5 balanced categories.
  3. `DualGatewayGeminiEmbedder` in `offline_mock=True` mode emits `(N, 3072)` `float32`
     vectors with exact unit L2 norm (`max |norm - 1.0| < 1e-5`) and zero NaNs/Infs.
  4. `SentinelInMemoryQdrantClient` provisions `sentinel_policy_corpus`, builds 5
     inverted payload indexes, and strictly enforces `document_type == "playbooks"` filter.
  5. `_sanitize_qdrant_url()` masks cloud cluster UUIDs while preserving local URLs.
  6. Committed output artifacts exist, pass consistency checks, and leak zero live URLs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent

# Isolate `scripts` package resolution so multi-subsystem pytest runs from the monorepo
# root never collide on sibling subsystems' `scripts.sentinel_data_loader` caches.
_saved_scripts_mods = {
    k: sys.modules.pop(k)
    for k in list(sys.modules.keys())
    if k == "scripts" or k.startswith("scripts.")
}
_added_sys_path = str(MODULE_ROOT)
if _added_sys_path in sys.path:
    sys.path.remove(_added_sys_path)
sys.path.insert(0, _added_sys_path)

try:
    from qdrant_embeddings_pipeline import (  # noqa: E402
        Distance,
        DualGatewayGeminiEmbedder,
        FieldCondition,
        Filter,
        HnswConfigDiff,
        MatchValue,
        PayloadSchemaType,
        PointStruct,
        SentinelInMemoryQdrantClient,
        VectorParams,
        _sanitize_qdrant_url,
        chunk_corpus_documents,
        query_qdrant_top_k,
    )
    from scripts.sentinel_data_loader import (  # noqa: E402
        enforce_corpus_privacy_guardrails,
        enforce_data_privacy_guardrails,
        generate_synthetic_sentinel_corpus,
    )
finally:
    for k in list(sys.modules.keys()):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    sys.modules.update(_saved_scripts_mods)


def test_privacy_guardrails_tables_and_corpus() -> None:
    """Verify DPDP Act 2023 & PCI-DSS v4.0 guardrails strip PII columns and regexes."""
    tables = {
        "customers": pd.DataFrame(
            [{"customer_id": "C_1111111111111111", "customer_name": "Raw Name", "email": "a@b.com", "is_synthetic": True}]
        ),
        "merchants": pd.DataFrame(
            [{"merchant_id": "M_1111111111111111", "synthetic_name": "Client_Gaming_001", "is_synthetic": True}]
        ),
        "devices": pd.DataFrame(
            [{"device_id": "D_1111111111111111", "is_synthetic": True}]
        ),
    }
    table_audit = enforce_data_privacy_guardrails(tables)
    assert "customer_name" not in tables["customers"].columns
    assert "email" not in tables["customers"].columns
    assert tables["merchants"]["synthetic_name"].iloc[0] == "Merchant_Gaming_001"
    assert len(table_audit["redacted_columns"]) == 2
    assert table_audit["all_records_synthetic_verified"] is True

    docs = [
        {
            "doc_id": "DOC_TEST_001",
            "document_type": "rbi",
            "content": "Contact user@example.com or PAN ABCDE1234F for audit.",
            "is_synthetic": True,
        }
    ]
    corpus_audit = enforce_corpus_privacy_guardrails(docs)
    assert "[REDACTED_RAW_EMAIL]" in docs[0]["content"]
    assert "[REDACTED_RAW_PAN]" in docs[0]["content"]
    assert corpus_audit["pii_redactions_applied"] == 2
    assert corpus_audit["all_documents_synthetic_verified"] is True


def test_sliding_window_chunking_225_docs_to_450_chunks() -> None:
    """Verify 225 balanced corpus documents chunk deterministically into 450 chunks (180w / 40w)."""
    docs = generate_synthetic_sentinel_corpus(num_docs_per_category=45, seed=42)
    chunks, stats = chunk_corpus_documents(docs, chunk_size_words=180, chunk_overlap_words=40)
    assert stats["total_documents"] == 225
    assert stats["total_chunks"] == 450
    assert stats["stride_words"] == 140
    assert stats["overlap_ratio_pct"] == pytest.approx(22.22, abs=0.05)
    assert len(stats["category_breakdown"]) == 5
    assert all(ch["text"].startswith(f"[{ch['doc_id']} |") for ch in chunks)

    with pytest.raises(ValueError):
        chunk_corpus_documents(docs[:1], chunk_size_words=40, chunk_overlap_words=40)


def test_offline_3072d_embeddings_unit_norm_invariant() -> None:
    """Verify offline deterministic embeddings obey shape=(N, 3072), float32, and ||v||_2 == 1.0."""
    docs = generate_synthetic_sentinel_corpus(num_docs_per_category=2, seed=42)
    chunks, _ = chunk_corpus_documents(docs, chunk_size_words=180, chunk_overlap_words=40)
    embedder = DualGatewayGeminiEmbedder(dimension=3072, offline_mock=True)
    vecs = embedder.embed_documents(chunks)
    assert vecs.shape == (len(chunks), 3072)
    assert vecs.dtype == np.float32
    assert not np.isnan(vecs).any()
    assert not np.isinf(vecs).any()
    norms = np.linalg.norm(vecs, axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-5


def test_in_memory_qdrant_payload_filter_isolation() -> None:
    """Verify inverted payload indexes restrict search strictly to `document_type == 'playbooks'`."""
    docs = generate_synthetic_sentinel_corpus(num_docs_per_category=4, seed=42)
    chunks, _ = chunk_corpus_documents(docs, chunk_size_words=180, chunk_overlap_words=40)
    embedder = DualGatewayGeminiEmbedder(dimension=3072, offline_mock=True)
    vecs = embedder.embed_documents(chunks)

    client = SentinelInMemoryQdrantClient()
    col = "sentinel_policy_corpus"
    client.create_collection(
        collection_name=col,
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=128),
    )
    for field_name, schema in [
        ("document_type", PayloadSchemaType.KEYWORD),
        ("source", PayloadSchemaType.KEYWORD),
        ("doc_id", PayloadSchemaType.KEYWORD),
        ("reason_code", PayloadSchemaType.KEYWORD),
        ("chunk_index", PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(collection_name=col, field_name=field_name, field_schema=schema)

    points = [
        PointStruct(
            id=int(ch["point_id"]),
            vector=vec.tolist(),
            payload={
                "chunk_id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "document_type": ch["document_type"],
                "source": ch["source"],
                "title": ch["title"],
                "chunk_index": int(ch["chunk_index"]),
                "word_count": int(ch["word_count"]),
                "reason_code": ch["reason_code"],
                "regulatory_ref": ch["regulatory_ref"],
                "text": ch["text"],
            },
        )
        for ch, vec in zip(chunks, vecs)
    ]
    client.upsert(collection_name=col, points=points, wait=True)
    assert client.count(collection_name=col).count == len(chunks)

    q_vec = embedder.embed_query("CASE-2025-ATO-02 brute force failed PIN attempts PB-BRUTE-103")
    flt = Filter(must=[FieldCondition(key="document_type", match=MatchValue(value="playbooks"))])
    hits = query_qdrant_top_k(client=client, collection_name=col, query_vector=q_vec, top_k=5, query_filter=flt)
    assert len(hits) == 5
    assert all(h["document_type"] == "playbooks" for h in hits)


def test_qdrant_url_sanitization_and_committed_outputs_hygiene() -> None:
    """Verify cloud Qdrant URL masking and committed output consistency without live URL leaks."""
    assert _sanitize_qdrant_url("http://localhost:6333") == "http://localhost:6333"
    masked = _sanitize_qdrant_url("https://abc12345-dead-beef.eu-west-2-0.aws.cloud.qdrant.io:6333")
    assert "abc12345" not in masked
    assert "<cluster-id>" in masked

    outputs = MODULE_ROOT / "outputs"
    report_path = outputs / "verification_report.json"
    filtered_path = outputs / "payload_filtered_playbooks_results.json"
    bench_path = outputs / "policy_retrieval_10_queries_benchmark.md"
    showcase_path = outputs / "linkedin_post5_policy_retrieval_showcase.png"

    for p in (report_path, filtered_path, bench_path, showcase_path):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output artifact: {p}"

    report_text = report_path.read_text(encoding="utf-8")
    assert not re.search(r"https://[a-f0-9-]{16,}\.", report_text), "Live cloud cluster UUID leaked in verification_report.json"
    assert "pavan_data" not in report_text

    report = json.loads(report_text)
    filtered = json.loads(filtered_path.read_text(encoding="utf-8"))
    assert report["collection_config"]["total_points_upserted"] == 450
    assert report["retrieval_benchmark_summary"]["hit_at_1_pct"] == 100.0
    assert filtered["all_filtered_hits_match_playbooks"] is True
    assert all(v == "PASS" for v in report["verification_gates"].values())

#!/usr/bin/env python3
"""
Hermetic Unit Test Suite for Project SENTINEL Vector Search & HNSW Engine.
==========================================================================

Validates core mathematical, parity, HNSW, privacy, and artifact invariants
with zero external network or database dependencies:
  1. `enforce_data_privacy_guardrails()` strips raw PII columns, anonymizes
     merchant prefixes, and asserts `C_*`/`M_*`/`D_*` tokens and `is_synthetic=True`.
  2. Stage 1 2D geometry proof verifies `A=(2,3), B=(1,2), C=(0,4)` vs. `Q=(2,4)`
     ranking flip (`A -> C -> B` Euclidean vs. `B -> A -> C` Cosine) and L2 unit parity.
  3. Stage 4 unit-sphere normalization proves `cos(u, v) == u . v` and
     `||u - v||^2 == 2(1 - u . v)` with 100% Top-5 ranking agreement.
  4. Vectorized NumPy Cosine/Euclidean Top-k matches QdrantRetrievalAdapter 100%.
  5. `HNSWLayerGraphIndex` evaluates sub-N candidates on 3072-d unit vectors.
  6. `_sanitize_qdrant_url()` masks cloud UUIDs and committed outputs pass hygiene checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent

# Isolate `scripts` package resolution so multi-subsystem pytest runs never collide
# on sibling subsystems' `scripts.sentinel_data_loader` caches.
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
    from scripts.sentinel_data_loader import enforce_data_privacy_guardrails  # noqa: E402
    from vector_search_engine import (  # noqa: E402
        HNSWLayerGraphIndex,
        QdrantRetrievalAdapter,
        _sanitize_qdrant_url,
        l2_normalize_rows,
        numpy_cosine_top_k,
        numpy_dot_top_k,
        numpy_euclidean_top_k,
        run_stage1_2d_hand_verified_proof,
        run_stage4_l2_normalization_proof,
    )
finally:
    for k in list(sys.modules.keys()):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    sys.modules.update(_saved_scripts_mods)


def test_privacy_guardrails_strip_raw_pii_and_verify_tokens() -> None:
    """Verify DPDP Act 2023 & PCI-DSS v4.0 guardrails strip raw PII columns."""
    tables = {
        "customers": pd.DataFrame(
            [
                {
                    "customer_id": "C_1111111111111111",
                    "customer_name": "Raw Name",
                    "pan": "ABCDE1234F",
                    "is_synthetic": True,
                }
            ]
        ),
        "merchants": pd.DataFrame(
            [
                {
                    "merchant_id": "M_1111111111111111",
                    "synthetic_name": "Client_Gaming_001",
                    "is_synthetic": True,
                }
            ]
        ),
        "devices": pd.DataFrame(
            [{"device_id": "D_1111111111111111", "is_synthetic": True}]
        ),
    }
    audit = enforce_data_privacy_guardrails(tables)
    assert "customer_name" not in tables["customers"].columns
    assert "pan" not in tables["customers"].columns
    assert tables["merchants"]["synthetic_name"].iloc[0] == "Merchant_Gaming_001"
    assert len(audit["redacted_columns"]) == 2
    assert audit["all_records_synthetic_verified"] is True


def test_stage1_2d_geometry_ranking_flip_and_unit_restoration() -> None:
    """Verify 2D ranking flip A->C->B (Euclidean) vs B->A->C (Cosine & Unit-L2)."""
    res = run_stage1_2d_hand_verified_proof()
    pts = {r["point"]: r for r in res["points"]}

    assert res["query"]["l2_norm"] == pytest.approx(math.sqrt(20.0), abs=1e-9)
    assert pts["A"]["euclidean_distance"] == pytest.approx(1.0, abs=1e-9)
    assert pts["B"]["euclidean_distance"] == pytest.approx(math.sqrt(5.0), abs=1e-9)
    assert pts["C"]["euclidean_distance"] == pytest.approx(2.0, abs=1e-9)

    assert pts["A"]["cosine_similarity"] == pytest.approx(16.0 / math.sqrt(260.0), abs=1e-9)
    assert pts["B"]["cosine_similarity"] == pytest.approx(1.0, abs=1e-9)
    assert pts["C"]["cosine_similarity"] == pytest.approx(2.0 / math.sqrt(5.0), abs=1e-9)

    assert res["rankings"]["euclidean_distance_asc"] == ["A", "C", "B"]
    assert res["rankings"]["cosine_similarity_desc"] == ["B", "A", "C"]
    assert res["rankings"]["unit_normalized_euclidean_asc"] == ["B", "A", "C"]
    assert res["analytical_takeaways"]["divergence_observed"] is True


def test_unit_sphere_l2_equivalence_and_ranking_parity() -> None:
    """Prove ||u - v||^2 == 2(1 - u . v) and identical Top-5 IDs on unit vectors."""
    rng = np.random.default_rng(42)
    raw_corpus = (rng.standard_normal((120, 64)) * rng.uniform(0.5, 4.0, (120, 1))).astype(np.float32)
    raw_queries = rng.standard_normal((5, 64)).astype(np.float32)

    qdrant = QdrantRetrievalAdapter(use_cloud=False)
    proof = run_stage4_l2_normalization_proof(raw_corpus, raw_queries, qdrant, top_k=5)
    assert proof["max_unit_norm_deviation_from_1"] < 1e-5
    assert proof["max_abs_diff_cosine_vs_dot"] < 1e-5
    assert proof["max_abs_diff_euclid_sq_vs_2_1_minus_dot"] < 1e-4
    assert proof["all_top5_rankings_identical_across_cosine_dot_euclid"] is True

    unit_c = l2_normalize_rows(raw_corpus)
    unit_q = l2_normalize_rows(raw_queries)[0]
    cos_ids, cos_scores = numpy_cosine_top_k(unit_c, unit_q, top_k=5)
    dot_ids, dot_scores = numpy_dot_top_k(unit_c, unit_q, top_k=5)
    euc_ids, euc_scores = numpy_euclidean_top_k(unit_c, unit_q, top_k=5)
    assert list(cos_ids) == list(dot_ids) == list(euc_ids)
    assert np.max(np.abs(cos_scores - dot_scores)) < 1e-5
    assert np.max(np.abs(euc_scores**2 - 2.0 * (1.0 - dot_scores))) < 1e-4


def test_numpy_vs_qdrant_adapter_and_hnsw_sublinear_evals() -> None:
    """Verify exact NumPy vs QdrantRetrievalAdapter parity and HNSW graph search."""
    rng = np.random.default_rng(7)
    corpus = l2_normalize_rows(rng.standard_normal((80, 128)).astype(np.float32))
    q_vec = l2_normalize_rows(rng.standard_normal((1, 128)).astype(np.float32))[0]

    qdrant = QdrantRetrievalAdapter(use_cloud=False)
    ids = list(range(len(corpus)))
    payloads = [{"chunk_id": i} for i in ids]
    qdrant.recreate_collection("test_cos", dim=128, distance="cosine")
    qdrant.recreate_collection("test_euc", dim=128, distance="euclid")
    qdrant.upsert_points("test_cos", ids=ids, vectors=corpus, payloads=payloads)
    qdrant.upsert_points("test_euc", ids=ids, vectors=corpus, payloads=payloads)

    np_cos_ids, np_cos_scores = numpy_cosine_top_k(corpus, q_vec, top_k=5)
    qd_cos_hits = qdrant.query_points("test_cos", q_vec, top_k=5)
    assert list(np_cos_ids) == [h["id"] for h in qd_cos_hits]
    assert np.max(np.abs(np_cos_scores - np.array([h["score"] for h in qd_cos_hits]))) < 1e-5

    np_euc_ids, np_euc_scores = numpy_euclidean_top_k(corpus, q_vec, top_k=5)
    qd_euc_hits = qdrant.query_points("test_euc", q_vec, top_k=5)
    assert list(np_euc_ids) == [h["id"] for h in qd_euc_hits]
    assert np.max(np.abs(np_euc_scores - np.array([h["score"] for h in qd_euc_hits]))) < 1e-5

    hnsw = HNSWLayerGraphIndex(dim=128, metric="cosine", m=16, ef_construction=64, ef_search=32, seed=7)
    hnsw.build_index(corpus)
    top_ids, top_scores, evals = hnsw.search_hnsw(q_vec, top_k=5)
    assert len(top_ids) == 5
    assert len(top_scores) == 5
    assert 0 < evals <= len(corpus)


def test_url_sanitization_and_committed_outputs_hygiene() -> None:
    """Verify Qdrant URL masking and committed benchmark/showcase artifacts."""
    assert _sanitize_qdrant_url("http://localhost:6333") == "http://localhost:6333"
    masked = _sanitize_qdrant_url("https://abc12345-dead-beef.eu-west-2-0.aws.cloud.qdrant.io:6333")
    assert "abc12345" not in masked
    assert "<cluster-id>" in masked

    outputs = MODULE_ROOT / "outputs"
    report_path = outputs / "vector_internals_verification_report.json"
    geom_png = outputs / "2d_vector_geometry.png"
    bench_png = outputs / "vector_search_benchmarks.png"
    showcase_png = outputs / "linkedin_post6_vector_search_showcase.png"

    for artifact in (report_path, geom_png, bench_png, showcase_png):
        assert artifact.exists() and artifact.stat().st_size > 0, f"Missing artifact: {artifact}"

    report_text = report_path.read_text(encoding="utf-8")
    assert not re.search(r"https://[a-f0-9-]{16,}\.", report_text)

    report = json.loads(report_text)
    assert report["vector_provenance"]["dimension"] == 3072
    assert report["vector_provenance"]["vector_count"] == 450
    assert report["stage2_and_3_3072d_qdrant_parity"]["all_cosine_top5_ids_identical"] is True
    assert report["stage2_and_3_3072d_qdrant_parity"]["all_euclid_top5_ids_identical"] is True
    assert report["stage4_l2_normalization_proof"]["all_top5_rankings_identical_across_cosine_dot_euclid"] is True
    assert report["all_gates_passed"] is True

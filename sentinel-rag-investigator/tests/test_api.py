#!/usr/bin/env python3
"""Automated test suite for SENTINEL Polyglot FastAPI RAG Investigator Assistant."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent

# Isolate `scripts` and `app` packages so monorepo pytest runs never collide
# with sibling subsystems' `scripts.sentinel_data_loader` module caches.
_saved_mods = {
    k: sys.modules.pop(k)
    for k in list(sys.modules.keys())
    if k == "scripts" or k.startswith("scripts.") or k == "app" or k.startswith("app.")
}
_added_sys_path = str(ROOT_DIR)
if _added_sys_path in sys.path:
    sys.path.remove(_added_sys_path)
sys.path.insert(0, _added_sys_path)

try:
    from app.main import ExplainResponse, app, get_orchestrator  # noqa: E402
    from scripts.sentinel_data_loader import enforce_data_privacy_guardrails  # noqa: E402
finally:
    for k in list(sys.modules.keys()):
        if k == "scripts" or k.startswith("scripts.") or k == "app" or k.startswith("app."):
            sys.modules.pop(k, None)
    sys.modules.update(_saved_mods)


def test_health_explain_and_metrics_lifecycle() -> None:
    """Validate /health, /explain (404, 422, fraud & genuine), and /metrics endpoints."""
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "healthy"
    assert h_json["indexed_policy_documents"] >= 200
    assert h_json["privacy_governance"]["all_records_synthetic_verified"] is True

    # Test 404 on unknown transaction and 422 on empty transaction_id
    assert client.post("/explain", json={"transaction_id": "TX_NONEXISTENT"}).status_code == 404
    assert client.post("/explain", json={"transaction_id": ""}).status_code == 422

    # Test /explain on 1 fraud and 1 genuine validation transaction
    orch = get_orchestrator()
    fraud_ids, genuine_ids = orch.select_10_validation_transactions()
    assert len(fraud_ids) == 5 and len(genuine_ids) == 5

    for tid, expected_label in [(fraud_ids[0], 1), (genuine_ids[0], 0)]:
        resp = client.post("/explain", json={"transaction_id": tid})
        assert resp.status_code == 200
        body = resp.json()
        parsed = ExplainResponse(**body)
        assert parsed.transaction_id == tid
        assert parsed.ground_truth_fraud_label == expected_label
        assert parsed.customer_id.startswith("C_")
        assert parsed.merchant_id.startswith("M_")
        assert parsed.device_id is None or parsed.device_id.startswith("D_")
        assert parsed.is_synthetic is True
        assert 0.0 <= parsed.fraud_probability <= 1.0
        assert parsed.risk_level in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert parsed.recommended_action in {"ALLOW", "REVIEW", "BLOCK"}
        assert len(parsed.cited_sources) == 5
        assert parsed.grounding_verification.all_passed is True
        assert parsed.grounding_verification.zero_pii_leakage is True

    m = client.get("/metrics")
    assert m.status_code == 200
    m_json = m.json()
    assert m_json["total_explain_requests"] >= 2
    assert m_json["grounding_pass_rate"] == 1.0
    assert m_json["schema_compliance_rate"] == 1.0
    assert m_json["sla_compliant"] is True


def test_enforce_data_privacy_guardrails_tables_and_runtime_payload() -> None:
    """Verify DPDP Act 2023 & PCI-DSS v4.0 guardrails for tables and runtime payloads."""
    tables = {
        "customers": pd.DataFrame(
            [
                {
                    "customer_id": "C_1111111111111111",
                    "customer_name": "Raw Customer",
                    "pan": "ABCDE1234F",
                    "is_synthetic": True,
                }
            ]
        ),
        "merchants": pd.DataFrame(
            [
                {
                    "merchant_id": "M_1111111111111111",
                    "synthetic_name": "Synthetic Merchant 000836",
                    "merchant_category": "gift_cards",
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
    assert tables["merchants"]["synthetic_name"].iloc[0] == "Merchant_Gift_Cards_000836"
    assert len(audit["redacted_columns"]) == 2
    assert audit["all_records_synthetic_verified"] is True

    # Runtime payload sanitization & PII leak blocking
    runtime_ok = {
        "customer_id": "C_1111111111111111",
        "merchant_id": "M_1111111111111111",
        "device_id": "D_1111111111111111",
        "is_synthetic": True,
        "email": "dropme@example.com",
        "risk_summary": "Authorization TX_1 by C_1111111111111111 spanning clean summary.",
    }
    res = enforce_data_privacy_guardrails(runtime_ok)
    assert "email" not in runtime_ok
    assert res["zero_pii_leakage"] is True
    assert "email" in res["redacted_fields"]

    with pytest.raises(AssertionError):
        enforce_data_privacy_guardrails(
            {
                "customer_id": "C_1111111111111111",
                "risk_summary": "Customer email is leak@example.com",
            }
        )


def test_committed_outputs_validation_and_benchmark_integrity() -> None:
    """Verify committed outputs/ artifacts match schema, counts, and zero-PII standards."""
    outputs_dir = ROOT_DIR / "outputs"
    val_data = json.loads((outputs_dir / "validation_10_explanations.json").read_text(encoding="utf-8"))
    bench_data = json.loads((outputs_dir / "hit_at_5_retrieval_benchmark.json").read_text(encoding="utf-8"))
    audit_data = json.loads((outputs_dir / "privacy_and_grounding_audit.json").read_text(encoding="utf-8"))

    assert val_data["num_fraud_transactions"] == 5
    assert val_data["num_genuine_transactions"] == 5
    assert len(val_data["explanations"]) == 10
    assert sum(1 for e in val_data["explanations"] if e["ground_truth_fraud_label"] == 1) == 5
    assert sum(1 for e in val_data["explanations"] if e["ground_truth_fraud_label"] == 0) == 5

    for exp in val_data["explanations"]:
        parsed = ExplainResponse(**exp)
        assert parsed.grounding_verification.all_passed is True
        assert parsed.grounding_verification.zero_pii_leakage is True
        assert "Synthetic Merchant" not in parsed.risk_summary

    assert bench_data["hit_at_1"] == 1.0
    assert bench_data["hit_at_3"] == 1.0
    assert bench_data["hit_at_5"] == 1.0
    assert all(audit_data["gates"].values())

#!/usr/bin/env python3
"""
Hermetic Unit Test Suite for Project SENTINEL Point-in-Time Feature Pipeline.
==============================================================================

Validates core invariants with zero external database dependencies:
  1. Strict point-in-time boundary (`0 < (t_current - t_prior) <= window`) and
     60-day label maturation gating (`label_available_at <= t_current`).
  2. Spherical Haversine distance (`R = 6371.0` km) accuracy and null-safety.
  3. IST (`UTC+05:30`) `hour_of_day` and `is_night` (`00:00`–`04:59`) mapping.
  4. `enforce_data_privacy_guardrails()` PII column stripping and `C_*`/`M_*`/`D_*`
     tokenization & `is_synthetic` enforcement.
  5. Deterministic `R01`–`R08` reason code derivation and boundary thresholds.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from feature_pipeline import compute_point_in_time_features  # noqa: E402
from scripts.sentinel_data_loader import (  # noqa: E402
    FORBIDDEN_PII_COLUMNS,
    HIGH_RISK_MCCS,
    assign_reason_codes,
    enforce_data_privacy_guardrails,
    haversine_km,
)


def _build_minimal_tables(
    tx_specs: List[Dict[str, Any]],
    customer_created_at: str = "2024-01-01T00:00:00+00:00",
    home_city: str = "Bengaluru",
) -> Dict[str, pd.DataFrame]:
    """Construct minimal schema-valid tables for isolated point-in-time testing."""
    cid = "C_1111111111111111"
    mid = "M_1111111111111111"
    merch_loc = json.dumps({"lat": 12.9716, "lon": 77.5946, "city": home_city})
    cust_loc = json.dumps({"lat": 12.9716, "lon": 77.5946, "city": home_city})

    customers_df = pd.DataFrame(
        [
            {
                "customer_id": cid,
                "created_at": customer_created_at,
                "customer_age": 32,
                "home_city": home_city,
                "region": "South",
                "is_synthetic": True,
            }
        ]
    )
    merchants_df = pd.DataFrame(
        [
            {
                "merchant_id": mid,
                "synthetic_name": "Merchant_Electronics_001",
                "merchant_category": "electronics",
                "merchant_location": merch_loc,
                "is_synthetic": True,
            }
        ]
    )

    device_ids = sorted({str(t.get("device_id")) for t in tx_specs if t.get("device_id")})
    if not device_ids:
        device_ids = ["D_1111111111111111"]
    devices_df = pd.DataFrame(
        [
            {"device_id": did, "device_kind": "mobile_android", "is_synthetic": True}
            for did in device_ids
        ]
    )

    tx_rows, outcome_rows, label_rows = [], [], []
    for spec in tx_specs:
        tid = spec["transaction_id"]
        amt = float(spec["transaction_amount"])
        tx_time = spec["transaction_time"]
        tx_rows.append(
            {
                "transaction_id": tid,
                "customer_id": cid,
                "merchant_id": mid,
                "device_id": spec.get("device_id", "D_1111111111111111"),
                "amount_paise": int(round(amt * 100)),
                "transaction_amount": amt,
                "payment_channel": "UPI",
                "merchant_category": spec.get("merchant_category", "electronics"),
                "transaction_time": tx_time,
                "customer_age": 32,
                "customer_location": spec.get("customer_location", cust_loc),
                "merchant_location": merch_loc,
                "account_age": 100,
                "previous_transactions": 0,
                "average_transaction_value": None,
                "failed_transactions": spec.get("failed_transactions", 0),
                "split": spec.get("split", "train"),
                "is_synthetic": True,
            }
        )
        outcome_rows.append(
            {
                "transaction_id": tid,
                "outcome_time": tx_time,
                "status": spec.get("status", "SUCCESS"),
                "failure_code": None if spec.get("status", "SUCCESS") == "SUCCESS" else "AUTH_DECLINED",
                "is_synthetic": True,
            }
        )
        label_rows.append(
            {
                "transaction_id": tid,
                "fraud_label": int(spec.get("fraud_label", 0)),
                "label_source": "auto_maturity",
                "label_available_at": spec.get("label_available_at", "2025-12-31T00:00:00+00:00"),
                "split": spec.get("split", "train"),
                "eligible_at_next_split_start": True,
                "is_synthetic": True,
            }
        )

    return {
        "customers": customers_df,
        "merchants": merchants_df,
        "devices": devices_df,
        "transactions": pd.DataFrame(tx_rows),
        "payment_outcomes": pd.DataFrame(outcome_rows),
        "labels": pd.DataFrame(label_rows),
    }


def test_point_in_time_zero_leakage_and_exact_windows() -> None:
    """Future, simultaneous, and unmatured events must never leak into earlier features."""
    # Deliberately place future transactions BEFORE earlier ones in DataFrame row order
    tables = _build_minimal_tables(
        [
            {
                "transaction_id": "TX_04_FUTURE",
                "transaction_time": "2025-05-10T12:00:00+00:00",
                "transaction_amount": 99000.0,
                "device_id": "D_9999999999999999",
                "fraud_label": 1,
                "label_available_at": "2025-05-10T12:00:00+00:00",
            },
            {
                "transaction_id": "TX_03_CURRENT",
                "transaction_time": "2025-05-10T11:30:00+00:00",
                "transaction_amount": 3000.0,
                "device_id": "D_1111111111111111",
                "fraud_label": 0,
                "label_available_at": "2025-07-09T11:30:00+00:00",
            },
            {
                "transaction_id": "TX_03_SAME_SECOND",
                "transaction_time": "2025-05-10T11:30:00+00:00",
                "transaction_amount": 4500.0,
                "device_id": "D_1111111111111111",
                "fraud_label": 0,
                "label_available_at": "2025-07-09T11:30:00+00:00",
            },
            {
                "transaction_id": "TX_02_EXACT_1H_BOUNDARY",
                "transaction_time": "2025-05-10T10:30:00+00:00",
                "transaction_amount": 2000.0,
                "device_id": "D_1111111111111111",
                "fraud_label": 1,
                # Unmatured until July 9, so invisible to TX_03 at May 10
                "label_available_at": "2025-07-09T10:30:00+00:00",
            },
            {
                "transaction_id": "TX_01_EARLIEST",
                "transaction_time": "2025-05-10T10:00:00+00:00",
                "transaction_amount": 1000.0,
                "device_id": "D_1111111111111111",
                "fraud_label": 1,
                # Matured before TX_03 (11:30) and after TX_02 (10:30)
                "label_available_at": "2025-05-10T11:00:00+00:00",
            },
        ]
    )

    recomputed, pit_summary = compute_point_in_time_features(tables)
    assert pit_summary["temporal_leakage_violations"] == 0

    by_id = recomputed.set_index("transaction_id")

    # TX_01: Cold-start (zero prior history, future TX_04/03/02 must not leak)
    r1 = by_id.loc["TX_01_EARLIEST"]
    assert r1["previous_transactions_recomputed"] == 0
    assert pd.isna(r1["average_transaction_value_recomputed"])
    assert pd.isna(r1["amount_to_average_ratio"])
    assert bool(r1["is_new_device"]) is True
    assert r1["transaction_count_last_1_hour"] == 0
    assert r1["txn_amount_last_24h_paise"] == 0
    assert r1["mcc_mature_sample_count"] == 0
    assert r1["mcc_target_encoded_rate_pit_bayesian"] == pytest.approx(0.006, abs=1e-6)

    # TX_02 (10:30): Sees ONLY TX_01 (10:00); TX_01 label matures at 11:00 so still unmatured
    r2 = by_id.loc["TX_02_EXACT_1H_BOUNDARY"]
    assert r2["previous_transactions_recomputed"] == 1
    assert r2["average_transaction_value_recomputed"] == pytest.approx(1000.0)
    assert r2["amount_to_average_ratio"] == pytest.approx(2.0)
    assert bool(r2["is_new_device"]) is False
    assert r2["transaction_count_last_1_hour"] == 1
    assert r2["txn_amount_last_24h_paise"] == 100000
    assert r2["mcc_mature_sample_count"] == 0

    # TX_03 (11:30): 1h window includes TX_02 (exact 3600s) and excludes TX_01 (5400s);
    # 90d & 24h windows include TX_01 + TX_02 only (mean 1500.0, future TX_04 excluded);
    # Mature labels include TX_01 (avail 11:00 <= 11:30) and exclude TX_02 (avail July 9)
    r3 = by_id.loc["TX_03_CURRENT"]
    assert r3["previous_transactions_recomputed"] == 2
    assert r3["average_transaction_value_recomputed"] == pytest.approx(1500.0)
    assert r3["amount_to_average_ratio"] == pytest.approx(2.0)
    assert r3["transaction_count_last_1_hour"] == 1
    assert r3["txn_amount_last_24h_paise"] == 300000
    assert r3["mcc_mature_sample_count"] == 1
    assert r3["mcc_target_encoded_rate_pit_bayesian"] == pytest.approx(1.6 / 101.0, abs=1e-6)

    # TX_03_SAME_SECOND (also 11:30:00): strict 0 < (t_cur - t_prior) must NOT include TX_03_CURRENT
    r3_same = by_id.loc["TX_03_SAME_SECOND"]
    assert r3_same["previous_transactions_recomputed"] == 2
    assert r3_same["transaction_count_last_1_hour"] == 1
    assert r3_same["txn_amount_last_24h_paise"] == 300000


def test_haversine_km_accuracy_and_null_handling() -> None:
    """Verify spherical Haversine distance (R = 6371.0 km) and null-safety."""
    assert haversine_km(None, 77.5946, 28.6139, 77.2090) is None
    assert haversine_km(12.9716, float("nan"), 28.6139, 77.2090) is None
    assert haversine_km(12.9716, 77.5946, 12.9716, 77.5946) == 0.0

    # Equator 1-degree longitude span with R = 6371.0 km
    expected_1deg = round(2.0 * 6371.0 * math.asin(math.sin(math.radians(1.0) / 2.0)), 2)
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == expected_1deg == 111.19

    # Bengaluru -> Delhi reference distance
    blr_del = haversine_km(12.9716, 77.5946, 28.6139, 77.2090)
    assert blr_del == pytest.approx(1739.8, abs=0.2)


def test_ist_timezone_hour_and_is_night_classification() -> None:
    """Verify UTC -> IST (UTC+05:30) hour_of_day and 00:00-04:59 IST is_night window."""
    cases = [
        ("TX_IST_0000", "2025-05-01T18:30:00+00:00", 0, True),   # 00:00:00 IST -> Night
        ("TX_IST_0459", "2025-05-01T23:29:59+00:00", 4, True),   # 04:59:59 IST -> Night
        ("TX_IST_0500", "2025-05-01T23:30:00+00:00", 5, False),  # 05:00:00 IST -> Day
        ("TX_IST_0530", "2025-05-02T00:00:00+00:00", 5, False),  # UTC midnight = 05:30 IST -> Day
        ("TX_IST_2359", "2025-05-02T18:29:59+00:00", 23, False), # 23:59:59 IST -> Day
    ]
    tables = _build_minimal_tables(
        [
            {"transaction_id": tid, "transaction_time": ts, "transaction_amount": 500.0}
            for tid, ts, _, _ in cases
        ]
    )

    recomputed, _ = compute_point_in_time_features(tables)
    by_id = recomputed.set_index("transaction_id")
    for tid, _, expected_hour, expected_night in cases:
        row = by_id.loc[tid]
        assert int(row["hour_of_day"]) == expected_hour
        assert bool(row["is_night"]) is expected_night


def test_enforce_data_privacy_guardrails() -> None:
    """Verify PII column stripping, merchant prefix scrubbing, and token assertions."""
    tables = _build_minimal_tables(
        [{"transaction_id": "TX_PRIV_001", "transaction_time": "2025-05-01T12:00:00+00:00", "transaction_amount": 500.0}]
    )
    # Inject all 12 forbidden PII columns + legacy merchant prefix
    for col in sorted(FORBIDDEN_PII_COLUMNS):
        tables["customers"][col] = "redacted_sample"
    tables["merchants"]["synthetic_name"] = "LegacyClient_Gaming_001"

    audit = enforce_data_privacy_guardrails(tables)
    for col in FORBIDDEN_PII_COLUMNS:
        assert col not in tables["customers"].columns
        assert f"customers.{col}" in audit["redacted_columns"]
    assert tables["merchants"]["synthetic_name"].iloc[0] == "Merchant_Gaming_001"
    assert audit["all_records_synthetic_verified"] is True

    # Untokenized IDs must raise AssertionError
    for tbl, col, bad_val in [
        ("customers", "customer_id", "RAW_CUST_1"),
        ("merchants", "merchant_id", "RAW_MERCH_1"),
        ("devices", "device_id", "RAW_DEV_1"),
    ]:
        bad_tables = {k: v.copy() for k, v in tables.items()}
        bad_tables[tbl][col] = bad_val
        with pytest.raises(AssertionError):
            enforce_data_privacy_guardrails(bad_tables)

    # Non-synthetic record must raise AssertionError
    non_synth = {k: v.copy() for k, v in tables.items()}
    non_synth["transactions"]["is_synthetic"] = False
    with pytest.raises(AssertionError):
        enforce_data_privacy_guardrails(non_synth)


def test_assign_reason_codes_r01_to_r08() -> None:
    """Verify deterministic R01-R08 rules, thresholds, null-safety, and MCC matching."""
    # Baseline safe transaction (right below thresholds)
    assert (
        assign_reason_codes(
            is_new_device=False,
            is_new_city=False,
            distance_km=500.0,
            is_night=False,
            has_recent_failures=False,
            amount_to_avg_ratio=4.9999,
            is_new_account=False,
            txn_count_last_1h=3,
            merchant_category="grocery",
        )
        == []
    )

    # Null-safety on missing telemetry
    assert (
        assign_reason_codes(
            is_new_device=None,
            is_new_city=None,
            distance_km=None,
            is_night=False,
            has_recent_failures=False,
            amount_to_avg_ratio=None,
            is_new_account=False,
            txn_count_last_1h=0,
            merchant_category="utilities",
        )
        == []
    )

    # All 8 codes firing simultaneously at exact boundary values
    all_codes = assign_reason_codes(
        is_new_device=True,
        is_new_city=False,
        distance_km=500.01,
        is_night=True,
        has_recent_failures=True,
        amount_to_avg_ratio=5.0,
        is_new_account=True,
        txn_count_last_1h=4,
        merchant_category="Gaming",
    )
    assert all_codes == [
        "R01_NEW_DEVICE",
        "R02_GEO_MISMATCH",
        "R03_ODD_HOUR",
        "R04_FAILED_ATTEMPTS",
        "R05_AMOUNT_SPIKE",
        "R06_NEW_ACCOUNT",
        "R07_VELOCITY",
        "R08_HIGH_RISK_MCC",
    ]

    for mcc in HIGH_RISK_MCCS:
        assert "R08_HIGH_RISK_MCC" in assign_reason_codes(
            False, False, 10.0, False, False, 1.0, False, 0, mcc.upper()
        )

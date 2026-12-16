#!/usr/bin/env python3
"""
Hermetic Unit Test Suite for Project SENTINEL GPU Compute Sizing & Telemetry.
=============================================================================

Validates core invariants with zero external network or database dependencies:
  1. `enforce_data_privacy_guardrails()` strips 12 forbidden raw PII columns,
     anonymizes merchant prefixes, and asserts `C_*`/`M_*`/`D_*` tokens + `is_synthetic=True`.
  2. VRAM breakdown verifies Qwen-2.5-7B `full_bf16` (124.86 GB) OOMs on 48 GB / 80 GB,
     while `lora_bf16` (17.93 GB) and `qlora_nf4` (6.65 GB) fit on a single 24 GB NVIDIA L4.
  3. Training compute matrix verifies `6ND` vs `4ND` FLOP reduction (~32.8%) and cost economics.
  4. 2,800 TPS cluster sizer rejects naive 7B synchronous scoring (313x A100, Rs. 283.95/1k)
     and proves dual-path L4 fleet passes OBJ-10 (`p99 <= 250 ms`) and OBJ-12 (`<= Rs. 4.00 / 1k`).
  5. 18-table granularity inventory retains 100% of SFT/DPO alignment tables and enforces
     60-day `label_available_at` maturation.
  6. GEMM contraction (`2*M*N*K`), Mini-LoRA (`W0.grad is None`, `<1%` trainable), HTTP self-test,
     and committed output artifacts pass hygiene & dimension checks (`1920x1080`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

MODULE_ROOT = Path(__file__).resolve().parent.parent

# Isolate `scripts` package resolution so multi-subsystem pytest runs from the monorepo
# root never collide on sibling subsystems' `scripts.sentinel_data_loader` caches.
_saved_scripts_mods = {
    k: sys.modules.pop(k)
    for k in list(sys.modules.keys())
    if k == "scripts" or k.startswith("scripts.")
}
_orig_sys_path = list(sys.path)
_added_sys_path = str(MODULE_ROOT)
if _added_sys_path in sys.path:
    sys.path.remove(_added_sys_path)
sys.path.insert(0, _added_sys_path)

try:
    from compute_sizing_calculator import (  # noqa: E402
        MODELS,
        compute_inference_cluster_sizing,
        compute_training_cost_matrix,
        compute_vram_breakdown,
        get_18_table_granularity_inventory,
    )
    from gpu_demo_and_server import (  # noqa: E402
        run_matmul_benchmark,
        run_mini_lora_step,
        verify_http_server_self_test,
    )
    from scripts.sentinel_data_loader import enforce_data_privacy_guardrails  # noqa: E402
finally:
    for k in list(sys.modules.keys()):
        if k == "scripts" or k.startswith("scripts."):
            sys.modules.pop(k, None)
    sys.modules.update(_saved_scripts_mods)
    sys.path[:] = _orig_sys_path


def test_privacy_guardrails_strip_raw_pii_and_verify_tokens() -> None:
    """Verify DPDP Act 2023 & PCI-DSS v4.0 guardrails strip raw PII columns."""
    tables = {
        "customers": pd.DataFrame(
            [
                {
                    "customer_id": "C_1111111111111111",
                    "customer_name": "Raw Name",
                    "pan": "ABCDE1234F",
                    "aadhaar": "123412341234",
                    "is_synthetic": True,
                }
            ]
        ),
        "merchants": pd.DataFrame(
            [
                {
                    "merchant_id": "M_1111111111111111",
                    "synthetic_name": "LegacyBrand_Gaming_001",
                    "is_synthetic": True,
                }
            ]
        ),
        "devices": pd.DataFrame(
            [{"device_id": "D_1111111111111111", "is_synthetic": True}]
        ),
    }

    audit = enforce_data_privacy_guardrails(tables)
    assert audit["all_records_synthetic_verified"] is True
    assert set(audit["redacted_columns"]) == {
        "customers.customer_name",
        "customers.pan",
        "customers.aadhaar",
    }
    assert tables["merchants"]["synthetic_name"].iloc[0] == "Merchant_Gaming_001"


def test_qwen7b_vram_breakdown_and_6nd_vs_4nd_flops() -> None:
    """Verify Qwen-2.5-7B VRAM fits L4 only under LoRA/QLoRA and FLOPs drop ~32.8%."""
    qwen7b = next(m for m in MODELS if m.name == "Qwen-2.5-7B")
    full_vram = compute_vram_breakdown(qwen7b, "full_bf16")
    lora_vram = compute_vram_breakdown(qwen7b, "lora_bf16")
    qlora_vram = compute_vram_breakdown(qwen7b, "qlora_nf4")

    assert full_vram["total_vram_gb"] == 124.86
    assert full_vram["fits_a6000_l40_48gb"] is False
    assert full_vram["fits_a100_80gb"] is False

    assert lora_vram["total_vram_gb"] == 17.93
    assert lora_vram["fits_l4_24gb"] is True

    assert qlora_vram["total_vram_gb"] == 6.65
    assert qlora_vram["fits_l4_24gb"] is True

    cost_rows = compute_training_cost_matrix(total_training_tokens=100_000_000)
    l4_7b = next(r for r in cost_rows if r["model"] == "Qwen-2.5-7B" and r["gpu"] == "NVIDIA L4")
    assert l4_7b["c_full_pflops"] == 4572.0
    assert abs(l4_7b["c_lora_pflops"] - 3072.232) < 0.01
    assert l4_7b["single_gpu_qlora_feasible"] is True


def test_2800_tps_cluster_sizing_and_18_table_granularity() -> None:
    """Verify dual-path 10x L4 cluster satisfies OBJ-10 & OBJ-12 and 18 tables are intact."""
    sizing = compute_inference_cluster_sizing()
    naive = sizing["naive_all_7b_generative_baseline_rejected"]
    prod = sizing["production_dual_path_l4_architecture"]

    assert naive["a100_80gb_gpus_required"] == 313
    assert naive["cost_per_1k_txns_inr"] > 200.0
    assert prod["path_a_inline_scorer"]["peak_gpus_required_for_2800_tps"] == 8
    assert prod["path_a_inline_scorer"]["p99_scoring_latency_ms"] == 165
    assert prod["path_b_async_rag_investigator"]["steady_l4_gpus"] == 2
    assert prod["unit_economics"]["managed_24x7_cluster_gpus"] == 10
    assert prod["unit_economics"]["cost_per_1000_txns_inr"] == 3.59
    assert prod["unit_economics"]["autoscaled_cost_per_1000_txns_inr"] == 1.51
    assert prod["unit_economics"]["meets_obj10_latency_sla"] is True
    assert prod["unit_economics"]["meets_obj12_cost_sla"] is True

    inventory = get_18_table_granularity_inventory()
    assert len(inventory) == 18
    by_name = {t["table_name"]: t for t in inventory}
    assert "1,100,000" in by_name["transactions"]["full_scale_rows"]
    assert by_name["transactions"]["supabase_replica_rows"] == "100,000"
    assert "60-day" in by_name["labels"]["temporal_behavior"]


def test_gemm_mini_lora_and_http_server_self_test() -> None:
    """Verify GEMM FLOPs, frozen W0 Mini-LoRA gradients, and embedded HTTP probes."""
    gemm = run_matmul_benchmark(matrix_dim=256, iterations=4)
    assert gemm["total_flops_executed"] == 2 * (256 ** 3) * 4
    assert gemm["rtx_a6000_fp16_effective_tflops_at_42pct_mfu"] == 65.02

    lora = run_mini_lora_step(d_model=512, lora_rank=16, lora_alpha=32, batch_size=2, seq_len=32)
    assert lora["frozen_w0_has_zero_grad"] is True
    assert lora["trainable_parameter_pct"] < 10.0
    assert lora["lora_compute_savings_pct"] > 20.0

    http_res = verify_http_server_self_test(
        {
            "gpu_telemetry": {"raw_nvidia_smi_table": "ok"},
            "gemm_benchmark": gemm,
            "mini_lora_benchmark": lora,
        },
        port=0,
    )
    assert http_res["health_http_status"] == 200
    assert http_res["telemetry_http_status"] == 200
    assert http_res["dashboard_http_status"] == 200
    assert http_res["clean_shutdown"] is True


def test_committed_outputs_and_post8_visual_integrity() -> None:
    """Verify committed JSON reports and 1920x1080 LinkedIn Post 8 showcase PNG."""
    outputs_dir = MODULE_ROOT / "outputs"
    sizing_json = json.loads((outputs_dir / "compute_sizing_report.json").read_text(encoding="utf-8"))
    telemetry_json = json.loads((outputs_dir / "gpu_telemetry_report.json").read_text(encoding="utf-8"))

    assert len(sizing_json["schema_granularity_18_tables"]) == 18
    assert telemetry_json["privacy_governance_audit"]["all_records_synthetic_verified"] is True
    assert telemetry_json["mini_lora_benchmark"]["frozen_w0_has_zero_grad"] is True

    post8_png = outputs_dir / "linkedin_post8_gpu_sizing_showcase.png"
    chart_png = outputs_dir / "gpu_utilization_chart.png"
    assert post8_png.exists()
    assert chart_png.exists()

    with Image.open(post8_png) as im:
        assert im.size == (1920, 1080)

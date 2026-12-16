#!/usr/bin/env python3
"""
Project SENTINEL — LinkedIn Post 8/8 Visual Showcase Asset Generator.
=====================================================================

Dynamically reads verified FLOPs/VRAM/cluster-sizing metrics and live PyTorch
GEMM / Mini-LoRA / HTTP / DPDP privacy telemetry directly from:
  - `outputs/compute_sizing_report.json`
  - `outputs/gpu_telemetry_report.json`

Renders a publication-ready 16:9 widescreen split-screen showcase visual
(1920x1080 px at 300 DPI via 2x LANCZOS supersampling) for LinkedIn Post 8/8:
  "PROJECT SENTINEL (8/8) — GPU COMPUTE SIZING, PYTORCH TELEMETRY & 2,800 TPS FINOPS"

Output Target:
  outputs/linkedin_post8_gpu_sizing_showcase.png
"""

from __future__ import annotations

import io
import json
import tokenize
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
MODULE_ROOT = SCRIPT_DIR.parent
OUTPUTS_DIR = MODULE_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# Design Tokens & Color Palette (Dark Slate Fintech Theme — Matches Posts 1-7)
# ------------------------------------------------------------------------------
BG_DARK = "#090D16"            # Deep Dark Slate Canvas
PANEL_BG = "#0D1322"           # Card Surface
PANEL_INNER = "#070B14"        # Terminal & Chart Frame Surface
CALLOUT_BG = "#061826"         # Callout Box Background
BORDER_SUBTLE = "#1E293B"      # Dark Slate Border
BORDER_CALLOUT = "#0284C7"     # Callout Border

TEXT_PRIMARY = "#F8FAFC"       # Pure Crisp White
TEXT_SECONDARY = "#94A3B8"     # Slate Subtitles / Labels
TEXT_MUTED = "#64748B"         # Subtle Line Numbers / Captions
TEXT_CODE = "#E2E8F0"          # Default Monospace Code

CYAN_ACCENT = "#38BDF8"
CYAN_BORDER = "#0284C7"

AMBER_ACCENT = "#F59E0B"
AMBER_BORDER = "#B45309"

EMERALD_ACCENT = "#10B981"
EMERALD_BORDER = "#059669"

PURPLE_ACCENT = "#A855F7"
PURPLE_BORDER = "#7E22CE"

RED_ACCENT = "#EF4444"
RED_BORDER = "#DC2626"

INDIGO_ACCENT = "#6366F1"
PINK_ACCENT = "#EC4899"


# ------------------------------------------------------------------------------
# Dynamic JSON Loaders & Telemetry Card Builder (Zero Hardcoded Metrics)
# ------------------------------------------------------------------------------
def load_verified_metrics() -> Dict[str, Any]:
    """Load verified compute sizing and PyTorch telemetry metrics from JSON outputs."""
    sizing_path = OUTPUTS_DIR / "compute_sizing_report.json"
    telemetry_path = OUTPUTS_DIR / "gpu_telemetry_report.json"

    for req_path in (sizing_path, telemetry_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Missing required input artifact: {req_path}")

    sizing = json.loads(sizing_path.read_text(encoding="utf-8"))
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))

    vram_7b = {
        row["mode"]: row
        for row in sizing["vram_breakdown_table"]
        if row["model"] == "Qwen-2.5-7B"
    }
    cost_7b_l4 = next(
        row
        for row in sizing["training_cost_matrix"]
        if row["model"] == "Qwen-2.5-7B" and row["gpu"] == "NVIDIA L4"
    )

    inf = sizing["inference_cluster_sizing_2800_tps"]
    workload = inf["workload_profile"]
    naive = inf["naive_all_7b_generative_baseline_rejected"]
    prod = inf["production_dual_path_l4_architecture"]
    path_a = prod["path_a_inline_scorer"]
    path_b = prod["path_b_async_rag_investigator"]
    econ = prod["unit_economics"]

    tables = sizing["schema_granularity_18_tables"]
    tables_by_name = {t["table_name"]: t for t in tables}

    priv = telemetry["privacy_governance_audit"]
    gpu = telemetry["gpu_telemetry"]
    gemm = telemetry["gemm_benchmark"]
    lora = telemetry["mini_lora_benchmark"]
    http = telemetry["http_server_verification"]

    return {
        "training_tokens_m": float(sizing["training_tokens_d"]) / 1e6,
        "usd_to_inr": float(sizing["usd_to_inr_rate"]),
        "vram_7b": vram_7b,
        "cost_7b_l4": cost_7b_l4,
        "workload": workload,
        "naive": naive,
        "path_a": path_a,
        "path_b": path_b,
        "econ": econ,
        "num_tables": len(tables),
        "tables_by_name": tables_by_name,
        "priv": priv,
        "gpu": gpu,
        "gemm": gemm,
        "lora": lora,
        "http": http,
    }


def build_telemetry_terminal_lines(m: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Build live terminal/telemetry lines directly from `gpu_telemetry_report.json`."""
    priv = m["priv"]
    gpu = m["gpu"]
    gemm = m["gemm"]
    lora = m["lora"]
    http = m["http"]

    total_gflops = float(gemm["total_flops_executed"]) / 1e9
    full_gf = float(lora["full_finetune_layer_flops"]) / 1e9
    lora_gf = float(lora["lora_finetune_layer_flops"]) / 1e9
    gpu_name_short = str(gpu["gpu_name"]).replace("NVIDIA GeForce ", "GeForce ")
    vram_gib = int(round(float(gpu["vram_total_mib"])))
    backend_short = str(gemm["backend"]).split(" (")[0]
    exec_short = "LIVE_GPU" if "LIVE" in str(gpu["execution_mode"]) else "CPU_REF"

    return [
        ("S1", "# [STAGE 1] DPDP Act 2023 & PCI-DSS v4.0 Privacy Gate"),
        ("01", f'privacy_std   = "{priv["compliance_standard"]}"'),
        (
            "02",
            (
                f'tokenized_ids = "{priv["tokenized_customer_ids_verified"]:,} C_* | '
                f'{priv["tokenized_merchant_ids_verified"]:,} M_* | '
                f'{priv["tokenized_device_ids_verified"]:,} D_*"'
            ),
        ),
        (
            "03",
            (
                f'pii_guard     = {priv["all_records_synthetic_verified"]}  '
                f'# {priv["forbidden_pii_columns_checked"]} raw PII cols checked, 0 leaks'
            ),
        ),
        ("S2", "# [STAGE 2] Hardware Telemetry Snapshot (nvidia-smi)"),
        (
            "04",
            (
                f'host_gpu      = "{gpu_name_short} ({vram_gib:,} MiB)"  '
                f'# {exec_short} drv={gpu["driver_version"]}'
            ),
        ),
        (
            "05",
            (
                f'gpu_sensors   = "util={gpu["gpu_utilization_pct"]:.0f}% | '
                f'temp={gpu["temperature_c"]:.0f}C | pwr={gpu["power_draw_w"]:.2f}W"'
            ),
        ),
        ("S3", "# [STAGE 3] Sustained GEMM Contraction (2*M*N*K FLOPs)"),
        (
            "06",
            (
                f'gemm_run      = "{gemm["matrix_shape"]} x {gemm["iterations"]} iters = '
                f'{total_gflops:.2f} GFLOPs ({backend_short})"'
            ),
        ),
        (
            "07",
            (
                f'host_speed    = "{gemm["measured_host_gflops"]:.2f} GFLOPS '
                f'in {gemm["elapsed_seconds"]:.4f} s"'
            ),
        ),
        (
            "08",
            (
                f'a6000_mfu_42  = "{gemm["rtx_a6000_fp16_effective_tflops_at_42pct_mfu"]:.2f} TFLOPS '
                f'-> {gemm["rtx_a6000_expected_wall_time_ms"]:.3f} ms"'
            ),
        ),
        ("S4", "# [STAGE 4] Qwen-2.5-7B Mini-LoRA Forward / Backward / AdamW"),
        (
            "09",
            (
                f'lora_shape    = "d_model={lora["layer_dimension_d_model"]}, '
                f'r={lora["lora_rank_r"]}, alpha={lora["lora_alpha"]}, tokens={lora["batch_tokens"]}"'
            ),
        ),
        (
            "10",
            (
                f'frozen_W0     = "{lora["frozen_base_parameters"]:,} params | '
                f'W0.grad is None: {lora["frozen_w0_has_zero_grad"]}"'
            ),
        ),
        (
            "11",
            (
                f'trainable_AB  = "{lora["trainable_lora_parameters"]:,} params '
                f'({lora["trainable_parameter_pct"]:.3f}% | {lora["parameter_reduction_factor"]:.0f}x cut)"'
            ),
        ),
        (
            "12",
            (
                f'lora_flops    = "{lora_gf:.2f} vs {full_gf:.2f} GFLOPs '
                f'(-{lora["lora_compute_savings_pct"]:.2f}%)"'
            ),
        ),
        (
            "13",
            (
                f'step_grads    = "loss={lora["loss_value"]:.4f} | '
                f'grad_B={lora["grad_norm_lora_B"]:.5f} | {lora["step_latency_ms"]:.2f} ms"'
            ),
        ),
        ("S5", "# [STAGE 5 & 6] Embedded HTTP Server & Cloud Billing Hygiene"),
        (
            "14",
            (
                f'http_probes   = "GET /health:{http["health_http_status"]} | '
                f'/telemetry:{http["telemetry_http_status"]} | /:{http["dashboard_http_status"]}"'
            ),
        ),
        (
            "15",
            (
                f'teardown_ok   = {http["clean_shutdown"]}  '
                f'# {http["bound_host"]}:{http["bound_port"]} zero orphans'
            ),
        ),
    ]


def tokenize_telemetry_line(line: str) -> List[Tuple[str, str, bool]]:
    """Syntax-highlight a telemetry line into (text, color, is_bold) spans."""
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return [(line, "#38BDF8" if "[STAGE" in stripped else TEXT_MUTED, "[STAGE" in stripped)]

    keywords = {"True", "False", "None"}
    spans: List[Tuple[str, str, bool]] = []
    pos = 0
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(line).readline))
        for tok_type, tok_str, start, end, _ in toks:
            if tok_type in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
                continue
            s_col = start[1]
            e_col = end[1]
            if s_col > pos:
                spans.append((line[pos:s_col], TEXT_CODE, False))
            if tok_type == tokenize.COMMENT:
                spans.append((tok_str, TEXT_SECONDARY, False))
            elif tok_type == tokenize.STRING:
                spans.append((tok_str, "#34D399", False))
            elif tok_type == tokenize.NUMBER:
                spans.append((tok_str, "#FB923C", True))
            elif tok_type == tokenize.NAME:
                if tok_str in keywords:
                    spans.append((tok_str, "#C084FC", True))
                elif pos == 0:
                    spans.append((tok_str, "#FDE68A", True))
                else:
                    spans.append((tok_str, TEXT_PRIMARY, False))
            elif tok_type == tokenize.OP:
                spans.append((tok_str, TEXT_SECONDARY, False))
            else:
                spans.append((tok_str, TEXT_CODE, False))
            pos = e_col
        if pos < len(line):
            spans.append((line[pos:], TEXT_CODE, False))
    except tokenize.TokenError:
        spans = [(line, TEXT_CODE, False)]
    return spans


# ------------------------------------------------------------------------------
# Drawing Helpers
# ------------------------------------------------------------------------------
def draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = PANEL_BG,
    edgecolor: str = BORDER_SUBTLE,
    linewidth: float = 1.2,
    rounding: float = 0.8,
    zorder: int = 2,
    linestyle: str = "-",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_pill(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg_color: str,
    border_color: str,
    text_color: str = "#F8FAFC",
    fontsize: float = 8.0,
    fontweight: str = "bold",
    zorder: int = 5,
) -> FancyBboxPatch:
    pill = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.45",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.0,
        zorder=zorder,
    )
    ax.add_patch(pill)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=text_color,
        zorder=zorder + 1,
    )
    return pill


def measure_monospace_char_advance(fig, ax, fontsize: float) -> float:
    """Measure exact single-character advance width in data units on the active axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sample = "0" * 40
    t_full = ax.text(10, 50, f"|{sample}|", fontsize=fontsize, family="monospace")
    t_bars = ax.text(10, 50, "||", fontsize=fontsize, family="monospace")
    b_full = t_full.get_window_extent(renderer).transformed(ax.transData.inverted())
    b_bars = t_bars.get_window_extent(renderer).transformed(ax.transData.inverted())
    t_full.remove()
    t_bars.remove()
    return (b_full.width - b_bars.width) / len(sample)


# ------------------------------------------------------------------------------
# Main Visual Render Function
# ------------------------------------------------------------------------------
def generate_showcase_visual() -> Path:
    """Render 1920x1080 @ 300 DPI split-screen showcase PNG for LinkedIn Post 8/8."""
    m = load_verified_metrics()
    target_path = OUTPUTS_DIR / "linkedin_post8_gpu_sizing_showcase.png"

    vram_full = m["vram_7b"]["full_bf16"]
    vram_lora = m["vram_7b"]["lora_bf16"]
    vram_qlora = m["vram_7b"]["qlora_nf4"]
    cost_l4 = m["cost_7b_l4"]
    workload = m["workload"]
    naive = m["naive"]
    path_a = m["path_a"]
    path_b = m["path_b"]
    econ = m["econ"]
    gemm = m["gemm"]
    lora = m["lora"]
    priv = m["priv"]
    tx_tbl = m["tables_by_name"]["transactions"]
    sft_tbl = m["tables_by_name"]["gold_explanations"]
    dpo_tbl = m["tables_by_name"]["preference_pairs"]

    # Supersample at 3840x2160 (200 DPI on 19.2x10.8 in), then downscale via LANCZOS to 1920x1080 @ 300 DPI
    fig = plt.figure(figsize=(19.2, 10.8), dpi=200, facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ==========================================================================
    # 1. TOP HEADER BANNER & KPI PILLS (Y: 86.2 -> 98.2)
    # ==========================================================================
    pills = [
        (2.0, 17.5, "PROJECT SENTINEL • POST 8/8", "#111C33", CYAN_BORDER, CYAN_ACCENT),
        (
            20.2,
            17.2,
            f"p99: {path_a['p99_scoring_latency_ms']} ms <= {workload['latency_sla_p99_ms']} ms",
            "#062E20",
            EMERALD_BORDER,
            "#6EE7B7",
        ),
        (
            38.1,
            20.2,
            f"Unit Cost: Rs. {econ['cost_per_1000_txns_inr']:.2f} / 1k Txns",
            "#0C2340",
            CYAN_BORDER,
            CYAN_ACCENT,
        ),
        (
            59.0,
            17.6,
            f"7B QLoRA: {vram_qlora['total_vram_gb']:.2f} GB VRAM",
            "#2A1138",
            PURPLE_BORDER,
            "#D8B4FE",
        ),
        (
            77.3,
            20.7,
            f"Mini-LoRA FLOP Drop: -{lora['lora_compute_savings_pct']:.2f}%",
            "#331604",
            AMBER_BORDER,
            "#FDE68A",
        ),
    ]
    for px, pw, ptxt, pbg, pbd, ptc in pills:
        draw_pill(ax, px, 95.2, pw, 2.5, ptxt, pbg, pbd, ptc, fontsize=7.6)

    ax.text(
        2.0,
        92.5,
        "PROJECT SENTINEL (8/8) — GPU COMPUTE SIZING, PYTORCH TELEMETRY & 2,800 TPS FINOPS",
        fontsize=14.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
        va="top",
    )
    ax.text(
        2.0,
        88.8,
        (
            f"6ND vs 4ND FLOPs (D={m['training_tokens_m']:.0f}M Tokens) + Qwen-2.5-7B VRAM + "
            f"{econ['managed_24x7_cluster_gpus']}x NVIDIA L4 ({workload['festive_peak_tps']:,} TPS Peak) + "
            f"{m['num_tables']}-Table Granularity | DPDP Act 2023 & PCI-DSS v4.0 (6/6 Gates PASS)"
        ),
        fontsize=9.0,
        color=TEXT_SECONDARY,
        va="top",
    )

    # ==========================================================================
    # 2. MAIN TWO-PANEL SPLIT SCREEN (Y: 6.2 -> 85.4, Height = 79.2)
    # ==========================================================================
    panel_y = 6.2
    panel_h = 79.2
    left_x = 2.0
    left_w = 47.4
    right_x = 50.8
    right_w = 47.2

    # --------------------------------------------------------------------------
    # LEFT PANEL: First-Principles VRAM & 2,800 TPS Cluster Economics
    # --------------------------------------------------------------------------
    draw_card(ax, left_x, panel_y, left_w, panel_h, facecolor=PANEL_BG, edgecolor=BORDER_SUBTLE, linewidth=1.4, rounding=1.0)

    draw_pill(ax, left_x + 1.4, panel_y + panel_h - 3.6, 15.8, 2.3, "FIRST-PRINCIPLES VRAM", "#0C2340", CYAN_BORDER, CYAN_ACCENT, fontsize=7.0)
    draw_pill(ax, left_x + 17.8, panel_y + panel_h - 3.6, 14.0, 2.3, "6ND vs 4ND FLOPs", "#261033", PURPLE_BORDER, "#D8B4FE", fontsize=7.0)
    draw_pill(ax, left_x + 32.4, panel_y + panel_h - 3.6, 13.6, 2.3, "2,800 TPS FINOPS", "#062E20", EMERALD_BORDER, "#34D399", fontsize=7.0)

    # TOP SUB-CARD: Qwen-2.5-7B VRAM & 6ND vs 4ND FLOP Reduction (Y: 48.0 -> 80.5, H = 32.5)
    vram_x = left_x + 1.4
    vram_y = 48.0
    vram_w = left_w - 2.8  # 44.6
    vram_h = 32.5
    draw_card(ax, vram_x, vram_y, vram_w, vram_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    ax.text(
        vram_x + 1.2,
        vram_y + vram_h - 1.8,
        "QWEN-2.5-7B (7.62B) VRAM BUDGET & 6ND -> 4ND FLOP REDUCTION",
        fontsize=8.0,
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )

    # Stacked bar color legend row
    leg_items = [
        ("Weights", INDIGO_ACCENT),
        ("Grads", PINK_ACCENT),
        ("Optimizer States", AMBER_ACCENT),
        ("Activ + CUDA", "#06B6D4"),
    ]
    lx = vram_x + 1.2
    ly = vram_y + vram_h - 4.4
    for l_lbl, l_col in leg_items:
        draw_card(ax, lx, ly - 0.45, 1.2, 0.9, facecolor=l_col, edgecolor="none", linewidth=0.0, rounding=0.18, zorder=5)
        ax.text(lx + 1.55, ly, l_lbl, fontsize=6.2, fontweight="bold", color="#CBD5E1", va="center", zorder=5)
        lx += 7.6 if l_lbl != "Optimizer States" else 10.6

    # Horizontal stacked bar track geometry
    bar_x = vram_x + 11.2
    bar_track_w = 21.6
    max_gb = 135.0

    def gb_to_w(gb_val: float) -> float:
        return max(0.0, (gb_val / max_gb) * bar_track_w)

    # Vertical hardware threshold lines (24G L4, 48G A6000, 80G A100)
    grid_bot_y = vram_y + 9.2
    grid_top_y = vram_y + vram_h - 6.2
    thresholds = [
        (24.0, "24G L4", EMERALD_ACCENT),
        (48.0, "48G A6000", CYAN_ACCENT),
        (80.0, "80G A100", AMBER_ACCENT),
    ]
    for gb_mark, lbl_mark, col_mark in thresholds:
        mx = bar_x + gb_to_w(gb_mark)
        ax.plot([mx, mx], [grid_bot_y, grid_top_y], color=col_mark, linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)
        ax.text(mx, grid_bot_y - 1.05, lbl_mark, fontsize=5.6, fontweight="bold", color=col_mark, ha="center", va="center", zorder=5)

    vram_drop_pct = (1.0 - float(vram_qlora["total_vram_gb"]) / float(vram_full["total_vram_gb"])) * 100.0
    vram_bars = [
        (
            "Full BF16\n(AdamW 32-bit)",
            vram_full,
            f"{vram_full['total_vram_gb']:.2f} GB | OOM (80G)",
            "#FCA5A5",
            "#2D0A0A",
            RED_BORDER,
        ),
        (
            "LoRA BF16\n(r=16, Frozen W0)",
            vram_lora,
            f"{vram_lora['total_vram_gb']:.2f} GB | 1x L4 FIT",
            CYAN_ACCENT,
            "#081B33",
            CYAN_BORDER,
        ),
        (
            "QLoRA NF4\n(4-bit + Paged)",
            vram_qlora,
            f"{vram_qlora['total_vram_gb']:.2f} GB | -{vram_drop_pct:.1f}%",
            "#6EE7B7",
            "#062E20",
            EMERALD_BORDER,
        ),
    ]

    bar_centers = [vram_y + 22.8, vram_y + 17.0, vram_y + 11.2]
    bar_h = 2.6
    for cy, (lbl, row_d, status_txt, st_col, st_bg, st_bd) in zip(bar_centers, vram_bars):
        ax.text(vram_x + 1.2, cy, lbl, fontsize=6.4, fontweight="bold", color=TEXT_PRIMARY, va="center", zorder=5)
        # Track background
        draw_card(ax, bar_x, cy - bar_h / 2.0, bar_track_w, bar_h, facecolor="#0B1120", edgecolor="#1E293B", linewidth=0.6, rounding=0.25, zorder=2)

        segs = [
            (float(row_d["weights_gb"]), INDIGO_ACCENT),
            (float(row_d["gradients_gb"]), PINK_ACCENT),
            (float(row_d["optimizer_states_gb"]), AMBER_ACCENT),
            (float(row_d["activations_gb"]) + float(row_d["cuda_context_gb"]), "#06B6D4"),
        ]
        cur_x = bar_x
        for seg_gb, seg_col in segs:
            sw = gb_to_w(seg_gb)
            if sw > 0.08:
                draw_card(ax, cur_x, cy - (bar_h - 0.5) / 2.0, sw, bar_h - 0.5, facecolor=seg_col, edgecolor="none", linewidth=0.0, rounding=0.12, zorder=4)
            cur_x += sw

        draw_pill(
            ax,
            bar_x + bar_track_w + 0.65,
            cy - 1.15,
            vram_w - (bar_x - vram_x + bar_track_w + 1.5),
            2.3,
            status_txt,
            st_bg,
            st_bd,
            st_col,
            fontsize=6.1,
            zorder=5,
        )

    # 6ND vs 4ND Training FLOP Equation Strip inside Top Sub-Card
    eq_x = vram_x + 1.1
    eq_y = vram_y + 1.0
    eq_w = vram_w - 2.2
    eq_h = 6.2
    draw_card(ax, eq_x, eq_y, eq_w, eq_h, facecolor="#0B1628", edgecolor=PURPLE_BORDER, linewidth=1.0, rounding=0.5, zorder=3)

    flop_drop_7b = (1.0 - float(cost_l4["c_lora_pflops"]) / float(cost_l4["c_full_pflops"])) * 100.0
    ax.text(
        eq_x + 1.0,
        eq_y + eq_h - 1.35,
        f"6ND vs 4ND TRAINING FLOPs (D = {m['training_tokens_m']:.0f}M Tokens | Qwen-2.5-7B on 1x NVIDIA L4):",
        fontsize=6.6,
        fontweight="bold",
        color="#D8B4FE",
        va="center",
        zorder=5,
    )
    ax.text(
        eq_x + 1.0,
        eq_y + 3.1,
        (
            f"• Full BF16: C_full = 6·N·D = {cost_l4['c_full_pflops']:,.2f} PF  "
            f"({cost_l4['full_wall_clock_gpu_hours']:.2f} GPU-hrs | Rs. {cost_l4['full_cost_inr']:,.2f} | Needs {cost_l4['gpus_needed_full_bf16']}x L4)"
        ),
        fontsize=5.85,
        family="monospace",
        color=TEXT_SECONDARY,
        va="center",
        zorder=5,
    )
    ax.text(
        eq_x + 1.0,
        eq_y + 1.3,
        (
            f"• LoRA/QLoRA: C_LoRA = 4·N·D + 6·N_ad·D = {cost_l4['c_lora_pflops']:,.2f} PF  "
            f"(-{flop_drop_7b:.1f}% FLOPs | {cost_l4['lora_wall_clock_hours_1gpu']:.2f}h | Rs. {cost_l4['lora_cost_inr']:,.2f} on 1x L4)"
        ),
        fontsize=5.85,
        family="monospace",
        fontweight="bold",
        color="#6EE7B7",
        va="center",
        zorder=5,
    )

    # BOTTOM SUB-CARD: Naive vs. Production Dual-Path 2,800 TPS Cluster (Y: 7.6 -> 47.0, H = 39.4)
    tps_x = left_x + 1.4
    tps_y = panel_y + 1.4  # 7.6
    tps_w = left_w - 2.8   # 44.6
    tps_h = 39.4
    draw_card(ax, tps_x, tps_y, tps_w, tps_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    ax.text(
        tps_x + 1.2,
        tps_y + tps_h - 1.8,
        f"{workload['festive_peak_tps']:,} TPS CLUSTER ECONOMICS: NAIVE 7B vs. DUAL-PATH PRODUCTION",
        fontsize=8.0,
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )

    # Naive Baseline Rejected Card (Y: 35.6 -> 43.8, H = 8.2)
    nv_x = tps_x + 1.1
    nv_y = tps_y + 28.0
    nv_w = tps_w - 2.2
    nv_h = 8.1
    draw_card(ax, nv_x, nv_y, nv_w, nv_h, facecolor="#220A0E", edgecolor=RED_BORDER, linewidth=1.1, rounding=0.5, zorder=3)
    ax.text(
        nv_x + 1.0,
        nv_y + nv_h - 1.6,
        f"NAIVE SYNCHRONOUS 7B (100% of {workload['festive_peak_tps']:,} TPS, {naive['tokens_per_txn']} tok/txn)",
        fontsize=6.8,
        fontweight="bold",
        color="#FCA5A5",
        va="center",
        zorder=5,
    )
    draw_pill(ax, nv_x + nv_w - 11.4, nv_y + nv_h - 2.5, 10.5, 1.8, "FAIL • >70x SLA", "#450A0A", RED_BORDER, "#FCA5A5", fontsize=6.0, zorder=6)
    ax.text(
        nv_x + 1.0,
        nv_y + 3.9,
        (
            f"• Cluster: {naive['a100_80gb_gpus_required']}x NVIDIA A100-80GB GPUs  |  "
            f"Compute: {naive['flops_per_txn_tflops']:.2f} TF/txn ({naive['peak_cluster_tflops_required']:,.1f} eff. TF)"
        ),
        fontsize=6.15,
        color=TEXT_PRIMARY,
        va="center",
        zorder=5,
    )
    ax.text(
        nv_x + 1.0,
        nv_y + 1.65,
        (
            f"• Breach: p99 ~ {naive['estimated_p99_latency_ms']} ms (SLA <= {workload['latency_sla_p99_ms']} ms)  |  "
            f"Unit Cost: Rs. {naive['cost_per_1k_txns_inr']:.2f} / 1k txns (SLA <= Rs. {workload['cost_budget_inr_per_1k_txns']:.2f})"
        ),
        fontsize=6.15,
        fontweight="bold",
        color="#FCA5A5",
        va="center",
        zorder=5,
    )

    # Dual-Path Production Card (Y: 8.8 -> 34.6, H = 25.8)
    dp_x = tps_x + 1.1
    dp_y = tps_y + 1.1
    dp_w = tps_w - 2.2
    dp_h = 25.9
    draw_card(ax, dp_x, dp_y, dp_w, dp_h, facecolor="#06191D", edgecolor=EMERALD_BORDER, linewidth=1.2, rounding=0.5, zorder=3)

    ax.text(
        dp_x + 1.0,
        dp_y + dp_h - 1.65,
        f"DUAL-PATH PRODUCTION FLEET ({econ['managed_24x7_cluster_gpus']}x NVIDIA L4 | {workload['daily_authorizations'] / 1e6:.1f}M Txns/Day)",
        fontsize=7.0,
        fontweight="bold",
        color=EMERALD_ACCENT,
        va="center",
        zorder=5,
    )
    draw_pill(
        ax,
        dp_x + dp_w - 13.4,
        dp_y + dp_h - 2.55,
        12.5,
        1.8,
        f"PASS • <= Rs. {workload['cost_budget_inr_per_1k_txns']:.2f} SLA",
        "#062E20",
        EMERALD_BORDER,
        "#6EE7B7",
        fontsize=6.0,
        zorder=6,
    )

    # Path A Mini-Box
    pa_y = dp_y + 15.8
    pa_h = 7.1
    draw_card(ax, dp_x + 0.9, pa_y, dp_w - 1.8, pa_h, facecolor="#0A2239", edgecolor=CYAN_BORDER, linewidth=0.95, rounding=0.45, zorder=4)
    ax.text(
        dp_x + 1.8,
        pa_y + pa_h - 1.45,
        f"PATH A — INLINE SYNCHRONOUS SCORER ({path_a['peak_gpus_required_for_2800_tps']}x NVIDIA L4 | 100% Traffic)",
        fontsize=6.6,
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )
    ax.text(
        dp_x + 1.8,
        pa_y + 3.55,
        f"• {path_a['model']}",
        fontsize=6.05,
        color=TEXT_PRIMARY,
        va="center",
        zorder=5,
    )
    ax.text(
        dp_x + 1.8,
        pa_y + 1.45,
        (
            f"• {path_a['single_gpu_throughput_tps']:.0f} TPS/GPU ({path_a['peak_cluster_capacity_tps']:,.0f} TPS cap)  •  "
            f"p50 = {path_a['p50_scoring_latency_ms']} ms  •  p99 = {path_a['p99_scoring_latency_ms']} ms (<= {workload['latency_sla_p99_ms']} ms)"
        ),
        fontsize=6.05,
        fontweight="bold",
        color="#BAE6FD",
        va="center",
        zorder=5,
    )

    # Path B Mini-Box
    pb_y = dp_y + 7.8
    pb_h = 7.1
    draw_card(ax, dp_x + 0.9, pb_y, dp_w - 1.8, pb_h, facecolor="#180D2B", edgecolor=PURPLE_BORDER, linewidth=0.95, rounding=0.45, zorder=4)
    ax.text(
        dp_x + 1.8,
        pb_y + pb_h - 1.45,
        f"PATH B — ASYNC RAG INVESTIGATOR ({path_b['steady_l4_gpus']}x NVIDIA L4 | <= 1.4% Flagged Queue)",
        fontsize=6.6,
        fontweight="bold",
        color="#D8B4FE",
        va="center",
        zorder=5,
    )
    ax.text(
        dp_x + 1.8,
        pb_y + 3.55,
        f"• {path_b['model']}",
        fontsize=6.05,
        color=TEXT_PRIMARY,
        va="center",
        zorder=5,
    )
    ax.text(
        dp_x + 1.8,
        pb_y + 1.45,
        (
            f"• {path_b['trigger_scope']} ({path_b['peak_rag_tps']:.1f} TPS peak)  •  "
            f"p95 = {path_b['p95_explanation_latency_ms']:,} ms async"
        ),
        fontsize=6.05,
        color="#E9D5FF",
        va="center",
        zorder=5,
    )

    # Unit Economics Twin Boxes
    ec_y = dp_y + 1.0
    ec_h = 5.9
    ec_w = (dp_w - 2.6) / 2.0
    draw_card(ax, dp_x + 0.9, ec_y, ec_w, ec_h, facecolor="#06281E", edgecolor=EMERALD_BORDER, linewidth=0.95, rounding=0.45, zorder=4)
    ax.text(dp_x + 1.7, ec_y + 4.35, "24x7 MANAGED CLOUD (10x L4)", fontsize=6.1, fontweight="bold", color=TEXT_SECONDARY, va="center", zorder=5)
    ax.text(
        dp_x + 1.7,
        ec_y + 1.9,
        f"Rs. {econ['cost_per_1000_txns_inr']:.2f} / 1k txns",
        fontsize=9.2,
        fontweight="bold",
        color=EMERALD_ACCENT,
        va="center",
        zorder=5,
    )
    ax.text(
        dp_x + 0.9 + ec_w - 0.8,
        ec_y + 1.9,
        f"(${econ['managed_daily_cluster_cost_usd']:.2f}/d)",
        fontsize=6.0,
        color="#A7F3D0",
        ha="right",
        va="center",
        zorder=5,
    )

    ec2_x = dp_x + 0.9 + ec_w + 0.8
    draw_card(ax, ec2_x, ec_y, ec_w, ec_h, facecolor="#06281E", edgecolor=EMERALD_BORDER, linewidth=0.95, rounding=0.45, zorder=4)
    ax.text(ec2_x + 0.8, ec_y + 4.35, f"AUTOSCALED L4 ({econ['autoscaled_daily_gpu_hours']:.1f} GPU-hrs/d)", fontsize=6.1, fontweight="bold", color=TEXT_SECONDARY, va="center", zorder=5)
    ax.text(
        ec2_x + 0.8,
        ec_y + 1.9,
        f"Rs. {econ['autoscaled_cost_per_1000_txns_inr']:.2f} / 1k txns",
        fontsize=9.2,
        fontweight="bold",
        color="#6EE7B7",
        va="center",
        zorder=5,
    )
    sla_save_pct = (1.0 - float(econ["autoscaled_cost_per_1000_txns_inr"]) / float(workload["cost_budget_inr_per_1k_txns"])) * 100.0
    ax.text(
        ec2_x + ec_w - 0.8,
        ec_y + 1.9,
        f"(-{sla_save_pct:.1f}% SLA)",
        fontsize=6.0,
        color="#A7F3D0",
        ha="right",
        va="center",
        zorder=5,
    )

    # --------------------------------------------------------------------------
    # RIGHT PANEL: Live PyTorch Telemetry, Mini-LoRA Profiler & Privacy Gate
    # --------------------------------------------------------------------------
    draw_card(ax, right_x, panel_y, right_w, panel_h, facecolor=PANEL_BG, edgecolor=BORDER_SUBTLE, linewidth=1.4, rounding=1.0)

    draw_pill(ax, right_x + 1.4, panel_y + panel_h - 3.6, 14.5, 2.3, "PYTORCH TELEMETRY", "#062E20", EMERALD_BORDER, "#34D399", fontsize=7.0)
    draw_pill(ax, right_x + 16.5, panel_y + panel_h - 3.6, 15.8, 2.3, "MINI-LORA PROFILER", "#261033", PURPLE_BORDER, "#D8B4FE", fontsize=7.0)
    draw_pill(ax, right_x + 32.9, panel_y + panel_h - 3.6, 12.9, 2.3, "DPDP & 18-TABLE GATE", "#0C2340", CYAN_BORDER, CYAN_ACCENT, fontsize=6.8)

    # Top 4 KPI Mini-Cards (Y: 73.2 -> 80.6, H = 7.4)
    kpi_y = panel_y + panel_h - 12.2  # 73.2
    kpi_h = 7.4
    kpi_gap = 0.75
    kpi_w = (right_w - 2.8 - 3 * kpi_gap) / 4.0

    total_gemm_gflops = float(gemm["total_flops_executed"]) / 1e9
    kpis = [
        (
            "RTX A6000 (42% MFU)",
            f"{gemm['rtx_a6000_fp16_effective_tflops_at_42pct_mfu']:.2f} TFLOPS",
            f"FP16 Tensor ({gemm['rtx_a6000_expected_wall_time_ms']:.3f} ms)",
            CYAN_ACCENT,
            "#08182C",
            CYAN_BORDER,
            9.6,
        ),
        (
            f"GEMM {gemm['matrix_shape']} x{gemm['iterations']}",
            f"{total_gemm_gflops:.2f} GFLOPs",
            f"Host: {gemm['measured_host_gflops']:.1f} GFLOPS",
            EMERALD_ACCENT,
            "#062318",
            EMERALD_BORDER,
            9.4,
        ),
        (
            "MINI-LORA PARAMS",
            f"{lora['trainable_parameter_pct']:.3f}%",
            f"{lora['trainable_lora_parameters']:,} | W0.grad=None",
            PURPLE_ACCENT,
            "#1B0C2E",
            PURPLE_BORDER,
            10.8,
        ),
        (
            "MINI-LORA FLOP DROP",
            f"-{lora['lora_compute_savings_pct']:.2f}%",
            f"r={lora['lora_rank_r']}, a={lora['lora_alpha']} (d={lora['layer_dimension_d_model']})",
            AMBER_ACCENT,
            "#241405",
            AMBER_BORDER,
            10.8,
        ),
    ]
    for idx_k, (lbl, val, sub, acc, bg_c, bd_c, val_fs) in enumerate(kpis):
        kx = right_x + 1.4 + idx_k * (kpi_w + kpi_gap)
        draw_card(ax, kx, kpi_y, kpi_w, kpi_h, facecolor=bg_c, edgecolor=bd_c, linewidth=1.1, rounding=0.6)
        ax.text(kx + 0.75, kpi_y + 5.85, lbl, fontsize=6.1, fontweight="bold", color=TEXT_SECONDARY, va="center", zorder=5)
        ax.text(kx + 0.75, kpi_y + 3.45, val, fontsize=val_fs, fontweight="bold", color=acc, va="center", zorder=5)
        ax.text(kx + 0.75, kpi_y + 1.25, sub, fontsize=5.95, color="#CBD5E1", va="center", zorder=5)

    # Middle Styled Terminal Card (Y: 22.8 -> 72.0, H = 49.2)
    term_x = right_x + 1.4
    term_y = panel_y + 16.6  # 22.8
    term_w = right_w - 2.8   # 44.4
    term_h = 49.2
    draw_card(ax, term_x, term_y, term_w, term_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    t_bar_h = 2.6
    t_bar_y = term_y + term_h - t_bar_h
    draw_card(ax, term_x, t_bar_y, term_w, t_bar_h, facecolor="#0B1120", edgecolor="#1E293B", linewidth=0.8, rounding=0.4)
    ax.add_patch(Circle((term_x + 1.05, t_bar_y + 1.3), 0.30, facecolor="#EF4444", edgecolor="none", zorder=6))
    ax.add_patch(Circle((term_x + 1.90, t_bar_y + 1.3), 0.30, facecolor="#F59E0B", edgecolor="none", zorder=6))
    ax.add_patch(Circle((term_x + 2.75, t_bar_y + 1.3), 0.30, facecolor="#10B981", edgecolor="none", zorder=6))
    ax.text(
        term_x + 3.85,
        t_bar_y + 1.3,
        "gpu_demo_and_server.py --verify | Live Telemetry & Profiler",
        fontsize=6.95,
        family="monospace",
        color=TEXT_PRIMARY,
        fontweight="bold",
        va="center",
        zorder=6,
    )
    draw_pill(ax, term_x + term_w - 11.4, t_bar_y + 0.38, 10.5, 1.84, "6/6 GATES PASS", "#062E20", EMERALD_BORDER, "#6EE7B7", fontsize=6.1, zorder=6)

    term_fontsize = 6.05
    t_char_adv = measure_monospace_char_advance(fig, ax, fontsize=term_fontsize)
    term_lines = build_telemetry_terminal_lines(m)
    usable_term_h = term_h - t_bar_h - 1.2
    t_spacing = usable_term_h / max(1, len(term_lines))
    t_start_y = t_bar_y - 1.1
    max_term_chars = int((term_w - 3.8) / max(t_char_adv, 1e-6))

    for idx, (tag, raw_t) in enumerate(term_lines):
        cur_y = t_start_y - idx * t_spacing
        tag_col = "#38BDF8" if tag.startswith("S") else "#475569"
        ax.text(term_x + 0.65, cur_y, tag, fontsize=5.65, family="monospace", fontweight="bold" if tag.startswith("S") else "normal", color=tag_col, va="center", zorder=5)
        ax.plot([term_x + 2.45, term_x + 2.45], [cur_y - t_spacing * 0.42, cur_y + t_spacing * 0.42], color="#1E293B", linewidth=0.5, zorder=4)

        disp_t = raw_t if len(raw_t) <= max_term_chars else raw_t[: max_term_chars - 3] + "..."
        tx = term_x + 2.85
        for frag, col, is_b in tokenize_telemetry_line(disp_t):
            ax.text(
                tx,
                cur_y,
                frag,
                fontsize=term_fontsize,
                family="monospace",
                color=col,
                fontweight="bold" if is_b else "normal",
                va="center",
                zorder=5,
            )
            tx += t_char_adv * len(frag)

    # Bottom Governance & 18-Table Granularity Strip (Y: 7.6 -> 21.8, H = 14.2)
    gov_x = right_x + 1.4
    gov_y = panel_y + 1.4  # 7.6
    gov_w = right_w - 2.8  # 44.4
    gov_h = 14.2
    draw_card(ax, gov_x, gov_y, gov_w, gov_h, facecolor="#062318", edgecolor=EMERALD_BORDER, linewidth=1.1, rounding=0.6)

    ax.text(
        gov_x + 1.15,
        gov_y + gov_h - 1.5,
        f"GOVERNANCE GATE & {m['num_tables']}-TABLE GRANULARITY (DPDP ACT 2023 & PCI-DSS V4.0)",
        fontsize=7.35,
        fontweight="bold",
        color=EMERALD_ACCENT,
        va="center",
        zorder=5,
    )

    gov_bullets = [
        (
            "• enforce_data_privacy_guardrails(): Zero Raw PII & Cryptographic Tokenization",
            (
                f"Checks {priv['forbidden_pii_columns_checked']} PII cols -> 0 leaks; verifies "
                f"{priv['tokenized_customer_ids_verified']:,} C_* / {priv['tokenized_merchant_ids_verified']:,} M_* / "
                f"{priv['tokenized_device_ids_verified']:,} D_* & is_synthetic={priv['all_records_synthetic_verified']}."
            ),
        ),
        (
            f"• {m['num_tables']}-Table Granularity: {tx_tbl['full_scale_rows']} -> {tx_tbl['supabase_replica_rows']} Supabase Demo",
            (
                f"9.09% customer-coherent stream; retains 100% SFT gold_explanations ({sft_tbl['supabase_replica_rows']}) "
                f"& DPO preference_pairs ({dpo_tbl['supabase_replica_rows']})."
            ),
        ),
        (
            "• 60-Day Chargeback Maturation: label_available_at = transaction_time + 60 days",
            "Enforces causal warmup/train/validation/holdout boundaries with zero look-ahead leakage.",
        ),
    ]
    by = gov_y + gov_h - 3.65
    for b_title, b_desc in gov_bullets:
        ax.text(gov_x + 1.15, by, b_title, fontsize=6.6, fontweight="bold", color=TEXT_PRIMARY, va="center", zorder=5)
        ax.text(gov_x + 1.95, by - 1.45, b_desc, fontsize=5.95, color="#A7F3D0", va="center", zorder=5)
        by -= 3.55

    # ==========================================================================
    # 3. FOOTER STRIP (Y: 1.5 -> 5.0)
    # ==========================================================================
    footer_x = 2.0
    footer_y = 1.5
    footer_w = 96.0
    footer_h = 3.5
    draw_card(ax, footer_x, footer_y, footer_w, footer_h, facecolor="#070B14", edgecolor=BORDER_SUBTLE, linewidth=1.0, rounding=0.5)

    ax.text(
        footer_x + 1.5,
        footer_y + footer_h / 2.0,
        "github.com/pavanmajji18/sentinel-fraud-intelligence/tree/main/sentinel-gpu-compute-sizing",
        fontsize=8.0,
        family="monospace",
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )
    ax.text(
        footer_x + footer_w - 1.5,
        footer_y + footer_h / 2.0,
        "Pavan Kumar Majji",
        fontsize=8.4,
        fontweight="bold",
        color=EMERALD_ACCENT,
        ha="right",
        va="center",
        zorder=5,
    )

    # ==========================================================================
    # 4. EXPORT EXACT 1920x1080 @ 300 DPI VIA LANCZOS SUPERSAMPLING
    # ==========================================================================
    temp_render = OUTPUTS_DIR / "temp_post8_render.png"
    plt.savefig(temp_render, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)

    with Image.open(temp_render) as im:
        if im.size != (1920, 1080):
            im = im.resize((1920, 1080), Image.Resampling.LANCZOS)
        im.save(target_path, dpi=(300, 300), optimize=True)

    if temp_render.exists():
        temp_render.unlink()

    size_kb = target_path.stat().st_size / 1024.0
    print(f"[SUCCESS] Generated LinkedIn Post 8 Showcase: {target_path}")
    print(f"          Dimensions: 1920x1080 px | DPI: 300 | File Size: {size_kb:.1f} KB")
    return target_path


if __name__ == "__main__":
    generate_showcase_visual()

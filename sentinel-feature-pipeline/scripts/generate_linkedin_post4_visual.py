#!/usr/bin/env python3
"""
Project SENTINEL — LinkedIn Post 4/8 Visual Showcase Asset Generator.
=====================================================================

Loads actual Tier 2 verified metrics from `outputs/pipeline_verification_report.json`
and `outputs/feature_parity_summary.csv` and renders a publication-grade 16:9
split-screen visual showcase (1600x900 px at 300 DPI) for LinkedIn Post 4/8:
  "Point-in-Time Feature Engineering & Leakage-Free Pipeline"

Panels:
  - Top Banner  : Title, architecture pills, DPDP Act 2023 & PCI-DSS v4.0 metadata.
  - Left Panel  : Dark IDE code card with syntax-highlighted point-in-time
                  zero-leakage invariant (`0 < (t_current - t_prior) <= window`) and
                  FE-01..FE-10 / R01..R08 stages from `feature_pipeline.py` + guarantees.
  - Right Panel : Real Tier 2 verified KPI grid (7,500 txns, 0 leakage violations,
                  6/6 SLA gates, 19.10x R05 lift, 11.52x R04 lift, 100% deterministic
                  parity) + Reason Code Risk Lift & Feature Parity horizontal bars.
  - Footer Strip: Repository navigation path + Zero-PII compliance statement.

Output Target:
  outputs/linkedin_post4_feature_pipeline_showcase.png
"""

from __future__ import annotations

import csv
import json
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
# Design Tokens & Color Palette (Dark Slate Fintech Theme)
# ------------------------------------------------------------------------------
BG_DARK = "#090D16"            # Deep Dark Slate Canvas
PANEL_BG = "#0D1322"           # Card Surface
PANEL_INNER = "#070B14"        # Code & Chart Frame Surface
CALLOUT_BG = "#061826"         # Callout Box Background
BORDER_SUBTLE = "#1E293B"      # Dark Slate Border
BORDER_CALLOUT = "#0284C7"     # Callout Border

TEXT_PRIMARY = "#F8FAFC"       # Crisp White
TEXT_SECONDARY = "#94A3B8"     # Slate Subtitles / Labels
TEXT_MUTED = "#64748B"         # Subtle Line Numbers / Captions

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


# ------------------------------------------------------------------------------
# Verified Tier 2 Metrics Loader
# ------------------------------------------------------------------------------
def load_verified_tier2_metrics() -> Dict[str, Any]:
    """Load real Tier 2 metrics from verification JSON and parity summary CSV."""
    report_path = OUTPUTS_DIR / "pipeline_verification_report.json"
    parity_csv_path = OUTPUTS_DIR / "feature_parity_summary.csv"

    if not report_path.exists():
        raise FileNotFoundError(f"Missing required verification report: {report_path}")
    if not parity_csv_path.exists():
        raise FileNotFoundError(f"Missing required parity summary CSV: {parity_csv_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    parity_map: Dict[str, Dict[str, Any]] = {}
    with open(parity_csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parity_map[row["feature_id"]] = row

    gates = report.get("gates", [])
    gates_passed = sum(1 for g in gates if g.get("passed") is True)
    gates_total = len(gates)

    pit = report["pit_summary"]
    privacy = report["privacy_audit"]
    rc_by_code = {r["reason_code"]: r for r in pit["reason_code_analytics"]}

    return {
        "total_txns": int(pit["total_transactions_scored"]),
        "leakage_violations": int(pit["temporal_leakage_violations"]),
        "baseline_fraud_rate_pct": float(pit["baseline_fraud_rate_pct"]),
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "customers_verified": int(privacy["tokenized_customer_ids_verified"]),
        "merchants_verified": int(privacy["tokenized_merchant_ids_verified"]),
        "devices_verified": int(privacy["tokenized_device_ids_verified"]),
        "pii_checked": int(privacy["forbidden_pii_columns_checked"]),
        "rc_by_code": rc_by_code,
        "parity_map": parity_map,
    }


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
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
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
        boxstyle="round,pad=0.0,rounding_size=0.5",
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
# Syntax-Styled Excerpt from feature_pipeline.py (Stages 3 & 4)
# ------------------------------------------------------------------------------
CODE_LINES: List[Tuple[str, List[Tuple[str, str, bool]]]] = [
    ("01", [("# Stage 3 & 4: FE-01..FE-10 & R01..R08 (Zero Leakage)", "#64748B", False)]),
    ("02", [
        ("tx_df.sort_values(", "#E2E8F0", False),
        ('by=["_dt_utc", "transaction_id"]', "#FDE68A", False),
        (", kind=", "#E2E8F0", False),
        ('"mergesort"', "#34D399", False),
        (")", "#E2E8F0", False),
    ]),
    ("03", [
        ("if ", "#C084FC", True),
        ("prior_all ", "#F8FAFC", False),
        ("and ", "#C084FC", True),
        ("prior_all[-", "#F8FAFC", False),
        ("1", "#FB923C", True),
        (']["dt"] > cur_time:', "#F8FAFC", False),
    ]),
    ("04", [("    leakage_violations += ", "#F87171", False), ("1", "#FB923C", True)]),
    ("05", [("# Strict PIT invariant: 0 < (t_current - t_prior) <= window", "#64748B", False)]),
    ("06", [
        ("prior_90d = [p ", "#F8FAFC", False),
        ("for ", "#C084FC", True),
        ("p ", "#F8FAFC", False),
        ("in ", "#C084FC", True),
        ("prior_all ", "#F8FAFC", False),
        ("if ", "#C084FC", True),
        ("0.0 < dt_sec(p) <= 90*86400]", "#38BDF8", False),
    ]),
    ("07", [
        ("prior_24h = [p ", "#F8FAFC", False),
        ("for ", "#C084FC", True),
        ("p ", "#F8FAFC", False),
        ("in ", "#C084FC", True),
        ("prior_all ", "#F8FAFC", False),
        ("if ", "#C084FC", True),
        ("0.0 < dt_sec(p) <= 86400]", "#38BDF8", False),
    ]),
    ("08", [
        ("prior_1h  = [p ", "#F8FAFC", False),
        ("for ", "#C084FC", True),
        ("p ", "#F8FAFC", False),
        ("in ", "#C084FC", True),
        ("prior_all ", "#F8FAFC", False),
        ("if ", "#C084FC", True),
        ("0.0 < dt_sec(p) <= 3600]", "#38BDF8", False),
    ]),
    ("09", [
        ("avg_90d = ", "#F8FAFC", False),
        ("round", "#38BDF8", True),
        ("(np.mean([p[", "#E2E8F0", False),
        ('"amount"', "#34D399", False),
        ("] ", "#E2E8F0", False),
        ("for ", "#C084FC", True),
        ("p ", "#E2E8F0", False),
        ("in ", "#C084FC", True),
        ("prior_90d]), ", "#E2E8F0", False),
        ("2", "#FB923C", True),
        (") ", "#E2E8F0", False),
        ("# FE-01", "#64748B", False),
    ]),
    ("10", [
        ("is_new_device = did ", "#F8FAFC", False),
        ("not in ", "#C084FC", True),
        ("{p[", "#E2E8F0", False),
        ('"device_id"', "#34D399", False),
        ("] ", "#E2E8F0", False),
        ("for ", "#C084FC", True),
        ("p ", "#E2E8F0", False),
        ("in ", "#C084FC", True),
        ("prior_90d} ", "#E2E8F0", False),
        ("# FE-02", "#64748B", False),
    ]),
    ("11", [
        ("dist_km = haversine_km(c_lat, c_lon, m_lat, m_lon) ", "#38BDF8", False),
        ("# FE-03a R=6371km", "#64748B", False),
    ]),
    ("12", [
        ("hour_ist = cur_time.astimezone(IST).hour ", "#F8FAFC", False),
        ("# FE-04 UTC+05:30", "#64748B", False),
    ]),
    ("13", [
        ("is_night = ", "#F8FAFC", False),
        ("0 <= hour_ist < 5 ", "#F59E0B", True),
        ("# R03_ODD_HOUR (00:00-04:59 IST)", "#64748B", False),
    ]),
    ("14", [
        ("paise_24h = ", "#F8FAFC", False),
        ("sum", "#38BDF8", True),
        ("(p[", "#E2E8F0", False),
        ('"amount_paise"', "#34D399", False),
        ("] ", "#E2E8F0", False),
        ("for ", "#C084FC", True),
        ("p ", "#E2E8F0", False),
        ("in ", "#C084FC", True),
        ("prior_24h) ", "#E2E8F0", False),
        ("# FE-07b", "#64748B", False),
    ]),
    ("15", [("# FE-08: 60-day chargeback maturation gate (label_available_at <= t)", "#64748B", False)]),
    ("16", [
        ("mature = [lbl ", "#F8FAFC", False),
        ("for ", "#C084FC", True),
        ("(tx_t, avail_t, lbl) ", "#E2E8F0", False),
        ("in ", "#C084FC", True),
        ("mcc_hist ", "#E2E8F0", False),
        ("if ", "#C084FC", True),
        ("avail_t <= cur_time]", "#10B981", True),
    ]),
    ("17", [
        ("reason_codes = assign_reason_codes(...) ", "#38BDF8", True),
        ("# R01..R08 deterministic", "#64748B", False),
    ]),
    ("18", [("# Commit current tx to history strictly AFTER feature evaluation", "#64748B", False)]),
    ("19", [
        ('cust_history[cid].append({"dt": cur_time, "amount_paise": amount_paise})', "#CBD5E1", False),
    ]),
]


# ------------------------------------------------------------------------------
# Main Visual Render Function
# ------------------------------------------------------------------------------
def generate_showcase_visual() -> Path:
    """Render 1600x900 @ 300 DPI split-screen showcase PNG for LinkedIn Post 4/8."""
    metrics = load_verified_tier2_metrics()
    rc_by_code = metrics["rc_by_code"]
    parity_map = metrics["parity_map"]

    target_path = OUTPUTS_DIR / "linkedin_post4_feature_pipeline_showcase.png"

    # Supersample at 3200x1800 then downscale to exact 1600x900 @ 300 DPI
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ==========================================================================
    # 1. TOP HEADER BANNER (Y: 86.8 -> 98.0)
    # ==========================================================================
    draw_pill(ax, 2.2, 95.0, 16.2, 2.5, "PROJECT SENTINEL • PART 4/8", "#111C33", CYAN_BORDER, CYAN_ACCENT, fontsize=7.6)
    draw_pill(ax, 19.1, 95.0, 19.2, 2.5, "POINT-IN-TIME FEATURE STORE", "#2A1138", PURPLE_BORDER, "#D8B4FE", fontsize=7.6)
    draw_pill(ax, 39.0, 95.0, 20.2, 2.5, "TIER-1 RBI PAYMENT AGGREGATOR", "#062E20", EMERALD_BORDER, "#6EE7B7", fontsize=7.6)
    draw_pill(ax, 59.9, 95.0, 18.4, 2.5, "IST (UTC+05:30) • 0 LEAKAGE", "#331604", AMBER_BORDER, "#FDE68A", fontsize=7.6)
    draw_pill(ax, 79.0, 95.0, 18.8, 2.5, "DPDP 2023 & PCI-DSS v4.0", "#2D0A0A", RED_BORDER, "#FCA5A5", fontsize=7.6)

    ax.text(
        2.2,
        92.4,
        "Project SENTINEL (Part 4/8) — Point-in-Time Feature Engineering & Leakage-Free Pipeline",
        fontsize=16.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        va="top",
    )
    ax.text(
        2.2,
        88.9,
        f"{metrics['total_txns']:,} Tier-2 PostgreSQL Transactions | FE-01..FE-10 & R01..R08 Derivation | 60-Day Label Maturation | {metrics['gates_passed']}/{metrics['gates_total']} Parity & Privacy Gates",
        fontsize=9.4,
        color=TEXT_SECONDARY,
        va="top",
    )

    # ==========================================================================
    # 2. MAIN TWO-PANEL SPLIT SCREEN (Y: 6.4 -> 85.8, Height = 79.4)
    # ==========================================================================
    panel_y = 6.4
    panel_h = 79.4
    panel_w = 47.0
    left_x = 2.2
    right_x = 50.8

    # --------------------------------------------------------------------------
    # LEFT PANEL: Zero-Leakage PIT Code Card + Invariant Guarantees
    # --------------------------------------------------------------------------
    draw_card(ax, left_x, panel_y, panel_w, panel_h, facecolor=PANEL_BG, edgecolor=BORDER_SUBTLE, linewidth=1.4, rounding=1.0)

    draw_pill(ax, left_x + 1.6, panel_y + panel_h - 3.7, 16.0, 2.3, "ZERO-LEAKAGE PIT ENGINE", "#0C2340", CYAN_BORDER, "#38BDF8", fontsize=7.2)
    draw_pill(ax, left_x + 18.2, panel_y + panel_h - 3.7, 17.6, 2.3, "0 < (t_cur - t_prior) <= W", "#381122", RED_BORDER, "#FCA5A5", fontsize=7.0)
    draw_pill(ax, left_x + 36.4, panel_y + panel_h - 3.7, 9.0, 2.3, "FE-01..10", "#0B2B1E", EMERALD_BORDER, "#34D399", fontsize=7.2)

    # IDE Window
    ide_x = left_x + 1.6
    ide_y = panel_y + 20.6
    ide_w = panel_w - 3.2
    ide_h = panel_h - 25.4  # 54.0 units
    draw_card(ax, ide_x, ide_y, ide_w, ide_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    title_bar_h = 2.8
    title_bar_y = ide_y + ide_h - title_bar_h
    draw_card(ax, ide_x, title_bar_y, ide_w, title_bar_h, facecolor="#0B1120", edgecolor="#1E293B", linewidth=0.8, rounding=0.4)

    ax.add_patch(Circle((ide_x + 1.2, title_bar_y + 1.4), 0.34, facecolor="#EF4444", edgecolor="none", zorder=6))
    ax.add_patch(Circle((ide_x + 2.2, title_bar_y + 1.4), 0.34, facecolor="#F59E0B", edgecolor="none", zorder=6))
    ax.add_patch(Circle((ide_x + 3.2, title_bar_y + 1.4), 0.34, facecolor="#10B981", edgecolor="none", zorder=6))

    ax.text(
        ide_x + 4.4,
        title_bar_y + 1.4,
        "feature_pipeline.py — Stage 3 & 4: PIT Invariant & R01..R08 Engine",
        fontsize=7.3,
        family="monospace",
        color="#94A3B8",
        va="center",
        zorder=6,
    )

    code_fontsize = 6.7
    char_advance = measure_monospace_char_advance(fig, ax, fontsize=code_fontsize)
    code_start_y = title_bar_y - 2.0
    line_spacing = 2.55

    for idx, (line_no, tokens) in enumerate(CODE_LINES):
        cur_y = code_start_y - idx * line_spacing
        ax.text(
            ide_x + 1.0,
            cur_y,
            line_no,
            fontsize=6.5,
            family="monospace",
            color="#475569",
            va="center",
            zorder=5,
        )
        ax.plot([ide_x + 2.6, ide_x + 2.6], [cur_y - 0.9, cur_y + 0.9], color="#1E293B", linewidth=0.6, zorder=4)

        token_x = ide_x + 3.2
        for text_frag, col, is_b in tokens:
            ax.text(
                token_x,
                cur_y,
                text_frag,
                fontsize=code_fontsize,
                family="monospace",
                color=col,
                fontweight="bold" if is_b else "normal",
                va="center",
                zorder=5,
            )
            token_x += char_advance * len(text_frag)

    # Callout Box Underneath IDE Window
    callout_x = left_x + 1.6
    callout_y = panel_y + 1.5
    callout_w = panel_w - 3.2
    callout_h = 17.8
    draw_card(ax, callout_x, callout_y, callout_w, callout_h, facecolor=CALLOUT_BG, edgecolor=BORDER_CALLOUT, linewidth=1.2, rounding=0.6)

    ax.text(
        callout_x + 1.3,
        callout_y + callout_h - 1.7,
        "WHY STRICT POINT-IN-TIME & IST ALIGNMENT MATTER IN PRODUCTION",
        fontsize=7.9,
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )

    guarantees = [
        (
            "• Strict Exclusion of t_current (0 < dt <= W)",
            "Inclusive t_prior <= t_current breaks FE-02 is_new_device (85.68% match) & inflates FE-07a (+1 on 100% rows).",
        ),
        (
            "• IST (UTC+05:30) & Spherical Haversine (R = 6371 km)",
            "UTC night window misflags 05:30-10:29 IST commuters (0% FE-04a); planar distance fails on 91.15% of pairs.",
        ),
        (
            "• 60-Day Label Maturation & Integer Paise Invariant",
            "Gating FE-08 by label_available_at <= t prevents future chargeback leaks; paise ints eliminate float drift.",
        ),
    ]

    gy = callout_y + callout_h - 4.0
    for g_title, g_desc in guarantees:
        ax.text(callout_x + 1.3, gy, g_title, fontsize=7.2, fontweight="bold", color=TEXT_PRIMARY, va="center", zorder=5)
        ax.text(callout_x + 2.3, gy - 1.7, g_desc, fontsize=6.4, color="#CBD5E1", va="center", zorder=5)
        gy -= 4.4

    # --------------------------------------------------------------------------
    # RIGHT PANEL: Tier 2 Verified KPIs, Reason Code Lift & Feature Parity
    # --------------------------------------------------------------------------
    draw_card(ax, right_x, panel_y, panel_w, panel_h, facecolor=PANEL_BG, edgecolor=BORDER_SUBTLE, linewidth=1.4, rounding=1.0)

    draw_pill(ax, right_x + 1.6, panel_y + panel_h - 3.7, 15.8, 2.3, "TIER 2 LIVE VERIFICATION", "#062E20", EMERALD_BORDER, "#34D399", fontsize=7.2)
    draw_pill(ax, right_x + 18.0, panel_y + panel_h - 3.7, 19.2, 2.3, "pipeline_verification_report.json", "#261033", PURPLE_BORDER, "#D8B4FE", fontsize=6.9)
    draw_pill(ax, right_x + 37.8, panel_y + panel_h - 3.7, 7.6, 2.3, f"{metrics['gates_passed']}/{metrics['gates_total']} PASS", "#0C2340", CYAN_BORDER, "#38BDF8", fontsize=7.2)

    # 2x3 KPI Grid (Y: 64.6 -> 81.2)
    r05 = rc_by_code["R05_AMOUNT_SPIKE"]
    r04 = rc_by_code["R04_FAILED_ATTEMPTS"]
    fe03a_pct = float(parity_map["FE-03a"]["effective_match_rate_pct"])

    kpi_cards = [
        # Row 1
        (0, 0, "TIER 2 SCORED TXNS", f"{metrics['total_txns']:,}", "4 stratified temporal splits", CYAN_ACCENT, "#08182C", CYAN_BORDER),
        (0, 1, "TEMPORAL LEAKAGE", f"{metrics['leakage_violations']}", "Strict t_prior < t_current", EMERALD_ACCENT, "#062318", EMERALD_BORDER),
        (0, 2, "DPDP & SLA GATES", f"{metrics['gates_passed']}/{metrics['gates_total']}", f"{metrics['pii_checked']} PII checks • 0 leaks", EMERALD_ACCENT, "#062318", EMERALD_BORDER),
        # Row 2
        (1, 0, "R05_AMOUNT_SPIKE LIFT", f"{r05['risk_lift_vs_baseline']:.1f}x", f"{r05['precision_pct']:.2f}% fraud precision", AMBER_ACCENT, "#241405", AMBER_BORDER),
        (1, 1, "R04_FAILED_ATTEMPTS", f"{r04['risk_lift_vs_baseline']:.2f}x", f"{r04['recall_of_total_fraud_pct']:.1f}% fraud recall", AMBER_ACCENT, "#241405", AMBER_BORDER),
        (1, 2, "DETERMINISTIC PARITY", f"{fe03a_pct:.0f}%", "FE-03a / FE-04 / FE-06 / FE-07a", PURPLE_ACCENT, "#1B0C2E", PURPLE_BORDER),
    ]

    kpi_w = 14.0
    kpi_h = 7.6
    kpi_gap_x = 0.9
    kpi_start_x = right_x + 1.6
    kpi_row1_y = panel_y + panel_h - 12.2  # 73.6
    kpi_row2_y = kpi_row1_y - 8.5          # 65.1

    for row_idx, col_idx, lbl, val, sub, accent, bg_c, bd_c in kpi_cards:
        kx = kpi_start_x + col_idx * (kpi_w + kpi_gap_x)
        ky = kpi_row1_y if row_idx == 0 else kpi_row2_y
        draw_card(ax, kx, ky, kpi_w, kpi_h, facecolor=bg_c, edgecolor=bd_c, linewidth=1.1, rounding=0.6)
        ax.text(kx + 1.0, ky + 6.0, lbl, fontsize=6.4, fontweight="bold", color=TEXT_SECONDARY, va="center", zorder=5)
        ax.text(kx + 1.0, ky + 3.4, val, fontsize=14.0, fontweight="bold", color=accent, va="center", zorder=5)
        ax.text(kx + 1.0, ky + 1.2, sub, fontsize=6.3, color="#CBD5E1", va="center", zorder=5)

    # --------------------------------------------------------------------------
    # MIDDLE CHART CARD: Reason Code Risk Lift vs. Baseline (Y: 37.0 -> 63.8)
    # --------------------------------------------------------------------------
    lift_x = right_x + 1.6
    lift_y = panel_y + 30.6  # 37.0
    lift_w = panel_w - 3.2   # 43.8
    lift_h = 26.8
    draw_card(ax, lift_x, lift_y, lift_w, lift_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    ax.text(
        lift_x + 1.3,
        lift_y + lift_h - 1.8,
        f"REASON CODE RISK LIFT VS. BASELINE ({metrics['baseline_fraud_rate_pct']:.2f}% BASE RATE)",
        fontsize=7.6,
        fontweight="bold",
        color=AMBER_ACCENT,
        va="center",
        zorder=5,
    )
    draw_pill(ax, lift_x + lift_w - 10.6, lift_y + lift_h - 2.8, 9.4, 2.0, "R01-R08 SIGNAL", "#241405", AMBER_BORDER, "#FDE68A", fontsize=6.4)

    lift_codes = [
        ("R05_AMOUNT_SPIKE", "#F59E0B"),
        ("R04_FAILED_ATTEMPTS", "#FB923C"),
        ("R03_ODD_HOUR", "#38BDF8"),
        ("R07_VELOCITY", "#22D3EE"),
        ("R08_HIGH_RISK_MCC", "#A855F7"),
        ("R02_GEO_MISMATCH", "#64748B"),
    ]
    max_lift = max(float(rc_by_code[c]["risk_lift_vs_baseline"]) for c, _ in lift_codes)
    bar_track_x = lift_x + 14.0
    bar_max_w = 17.5
    row_y = lift_y + lift_h - 5.4

    for code, bar_col in lift_codes:
        rc = rc_by_code[code]
        lift_val = float(rc["risk_lift_vs_baseline"])
        prec_val = float(rc["precision_pct"])
        fill_w = max(0.9, (lift_val / max_lift) * bar_max_w)

        ax.text(lift_x + 1.3, row_y, code, fontsize=6.7, family="monospace", fontweight="bold", color="#E2E8F0", va="center", zorder=5)
        draw_card(ax, bar_track_x, row_y - 0.85, bar_max_w, 1.7, facecolor="#111827", edgecolor="#1E293B", linewidth=0.7, rounding=0.35, zorder=3)
        draw_card(ax, bar_track_x, row_y - 0.85, fill_w, 1.7, facecolor=bar_col, edgecolor="none", linewidth=0.0, rounding=0.35, zorder=4)
        ax.text(
            bar_track_x + bar_max_w + 0.8,
            row_y,
            f"{lift_val:>5.2f}x  ({prec_val:.2f}% prec)",
            fontsize=6.6,
            fontweight="bold",
            color=bar_col if lift_val >= 3.0 else TEXT_SECONDARY,
            va="center",
            zorder=5,
        )
        row_y -= 3.15

    ax.text(
        lift_x + 1.3,
        lift_y + 1.4,
        "R04_FAILED_ATTEMPTS & R08_HIGH_RISK_MCC capture 100.0% of Tier 2 fraud hits; R05 provides 19.10x lift.",
        fontsize=6.3,
        color=TEXT_SECONDARY,
        va="center",
        zorder=5,
    )

    # --------------------------------------------------------------------------
    # BOTTOM CHART CARD: Tier 2 Feature Parity Highlights (Y: 7.9 -> 35.6)
    # --------------------------------------------------------------------------
    par_x = right_x + 1.6
    par_y = panel_y + 1.5  # 7.9
    par_w = panel_w - 3.2  # 43.8
    par_h = 27.8
    draw_card(ax, par_x, par_y, par_w, par_h, facecolor=PANEL_INNER, edgecolor="#1E293B", linewidth=1.2, rounding=0.6)

    ax.text(
        par_x + 1.3,
        par_y + par_h - 1.8,
        "TIER 2 PARITY BENCHMARK (feature_parity_summary.csv)",
        fontsize=7.6,
        fontweight="bold",
        color=EMERALD_ACCENT,
        va="center",
        zorder=5,
    )
    draw_pill(ax, par_x + par_w - 11.8, par_y + par_h - 2.8, 10.6, 2.0, "FORENSIC AUDIT", "#062E20", EMERALD_BORDER, "#6EE7B7", fontsize=6.4)

    parity_items = [
        ("FE-01 (Formula)", "FE-01 Ratio (Full Hist)", EMERALD_ACCENT),
        ("FE-03a", "FE-03a Haversine Dist", EMERALD_ACCENT),
        ("FE-04a", "FE-04a IST hour_of_day", EMERALD_ACCENT),
        ("FE-06a", "FE-06a Account Age", EMERALD_ACCENT),
        ("FE-07a", "FE-07a 1h Txn Velocity", EMERALD_ACCENT),
        ("FE-05a (Reconciled)", "FE-05a 24h Failures", CYAN_ACCENT),
        ("FE-07b", "FE-07b 24h Paise Spend", CYAN_ACCENT),
    ]

    p_track_x = par_x + 16.4
    p_max_w = 19.0
    py = par_y + par_h - 5.1

    for fid, label, p_col in parity_items:
        prow = parity_map[fid]
        eff_pct = float(prow["effective_match_rate_pct"])
        mismatches = int(prow["mismatched_rows"])
        fill_w = max(1.0, (eff_pct / 100.0) * p_max_w)

        ax.text(par_x + 1.3, py, label, fontsize=6.6, family="monospace", fontweight="bold", color="#E2E8F0", va="center", zorder=5)
        draw_card(ax, p_track_x, py - 0.78, p_max_w, 1.56, facecolor="#111827", edgecolor="#1E293B", linewidth=0.7, rounding=0.35, zorder=3)
        draw_card(ax, p_track_x, py - 0.78, fill_w, 1.56, facecolor=p_col, edgecolor="none", linewidth=0.0, rounding=0.35, zorder=4)
        note_str = f"{eff_pct:.2f}%" if mismatches == 0 else f"{eff_pct:.2f}% ({mismatches})"
        ax.text(
            p_track_x + p_max_w + 0.7,
            py,
            note_str,
            fontsize=6.5,
            fontweight="bold",
            color=p_col,
            va="center",
            zorder=5,
        )
        py -= 2.95

    ax.text(
        par_x + 1.3,
        par_y + 1.3,
        "Forensic Audit: 7 (FE-05a) & 9 (FE-07b) diffs stem strictly from 24h inter-split slice truncation.",
        fontsize=6.3,
        color=TEXT_SECONDARY,
        va="center",
        zorder=5,
    )

    # ==========================================================================
    # 3. FOOTER STRIP (Y: 1.5 -> 5.0)
    # ==========================================================================
    footer_x = 2.2
    footer_y = 1.5
    footer_w = 95.6
    footer_h = 3.5
    draw_card(ax, footer_x, footer_y, footer_w, footer_h, facecolor="#070B14", edgecolor=BORDER_SUBTLE, linewidth=1.0, rounding=0.5)

    ax.text(
        footer_x + 1.6,
        footer_y + footer_h / 2.0,
        "github.com/pavanmajji18/sentinel-fraud-intelligence/tree/main/sentinel-feature-pipeline",
        fontsize=8.0,
        family="monospace",
        fontweight="bold",
        color=CYAN_ACCENT,
        va="center",
        zorder=5,
    )
    ax.text(
        footer_x + footer_w - 1.6,
        footer_y + footer_h / 2.0,
        f"Zero-PII Tokenized ({metrics['customers_verified']:,} C_* | {metrics['merchants_verified']:,} M_* | {metrics['devices_verified']:,} D_*) | DPDP Act 2023 & PCI-DSS v4.0",
        fontsize=7.8,
        fontweight="bold",
        color=EMERALD_ACCENT,
        ha="right",
        va="center",
        zorder=5,
    )

    # ==========================================================================
    # 4. EXPORT EXACT 1600x900 @ 300 DPI VIA LANCZOS SUPERSAMPLING
    # ==========================================================================
    temp_render = OUTPUTS_DIR / "temp_post4_render.png"
    plt.savefig(temp_render, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)

    with Image.open(temp_render) as im:
        if im.size != (1600, 900):
            im = im.resize((1600, 900), Image.Resampling.LANCZOS)
        im.save(target_path, dpi=(300, 300), optimize=True)

    if temp_render.exists():
        temp_render.unlink()

    size_kb = target_path.stat().st_size / 1024.0
    print(f"[SUCCESS] Generated LinkedIn Post 4 Showcase: {target_path}")
    print(f"          Dimensions: 1600x900 px | DPI: 300 | File Size: {size_kb:.1f} KB")
    return target_path


if __name__ == "__main__":
    generate_showcase_visual()

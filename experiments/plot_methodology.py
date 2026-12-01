"""
Generate a clean, publication-ready IEEE Methodology Overview Figure
(`experiments/figures/fig0_methodology_overview.png` at 300 DPI).
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "experiments", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def _draw_phase_card(
    ax: plt.Axes,
    x: float,
    w: float,
    header_color: str,
    fill_color: str,
    phase_num: str,
    title: str,
    items: list[tuple[str, str]],
    badge_lines: tuple[str, str],
) -> None:
    y_body = 7.4
    h_body = 21.8
    y_head = y_body + h_body  # 29.2
    h_head = 5.6              # top = 34.8

    # 1. Body background fill (no border; outer border drawn cleanly on top)
    body_fill = FancyBboxPatch(
        (x, y_body),
        w,
        h_body + h_head,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        facecolor=fill_color,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(body_fill)

    # 2. Header banner fill
    head_box = FancyBboxPatch(
        (x, y_head),
        w,
        h_head,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        facecolor=header_color,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(head_box)
    # Square off bottom edge of header banner cleanly inside card
    ax.add_patch(
        plt.Rectangle(
            (x + 0.08, y_head),
            w - 0.16,
            1.4,
            facecolor=header_color,
            edgecolor="none",
            zorder=3,
        )
    )

    # 3. Seamless outer card border on top
    card_border = FancyBboxPatch(
        (x, y_body),
        w,
        h_body + h_head,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        facecolor="none",
        edgecolor=header_color,
        linewidth=1.35,
        zorder=6,
    )
    ax.add_patch(card_border)

    cx = x + w / 2.0
    ax.text(
        cx,
        y_head + h_head * 0.69,
        phase_num,
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#E8F1F8",
        zorder=4,
    )
    ax.text(
        cx,
        y_head + h_head * 0.30,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="white",
        zorder=4,
    )

    # Bullet sections well-spaced inside y_body..y_head (7.4..29.2)
    top_y = y_head - 2.3     # 26.9
    spacing = 6.3            # 26.9, 20.6, 14.3 -> subtext ends ~10.0 (>2.6 margin above 7.4)
    for idx, (heading, subtext) in enumerate(items):
        cy = top_y - idx * spacing
        ax.plot(
            x + 1.45,
            cy + 0.05,
            marker="s",
            markersize=4.5,
            color=header_color,
            zorder=4,
        )
        ax.text(
            x + 2.45,
            cy + 0.05,
            heading,
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#1A252F",
            zorder=4,
        )
        ax.text(
            x + 2.45,
            cy - 1.35,
            subtext,
            ha="left",
            va="top",
            fontsize=8.2,
            color="#4A5568",
            linespacing=1.35,
            zorder=4,
        )

    # Connector tick down to artifact badge
    ax.plot([cx, cx], [y_body, 5.2], color=header_color, linewidth=1.15, linestyle=":", zorder=2)

    # Bottom artifact / sample badge
    badge_box = FancyBboxPatch(
        (x + 0.4, 0.7),
        w - 0.8,
        4.4,
        boxstyle="round,pad=0.0,rounding_size=0.7",
        facecolor="white",
        edgecolor=header_color,
        linewidth=1.15,
        zorder=3,
    )
    ax.add_patch(badge_box)
    ax.text(
        cx,
        3.55,
        badge_lines[0],
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=header_color,
        zorder=4,
    )
    ax.text(
        cx,
        1.80,
        badge_lines[1],
        ha="center",
        va="center",
        fontsize=8.0,
        color="#333333",
        zorder=4,
    )


def plot_methodology_overview() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.2)
    ax.axis("off")

    ax.text(
        50.0,
        37.2,
        "End-to-End Empirical Methodology Pipeline",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
    )

    phases = [
        {
            "x": 2.0,
            "header_color": "#1B4F72",
            "fill_color": "#F4F8FB",
            "phase_num": "PHASE 1",
            "title": "Controlled Generation",
            "items": [
                ("DS-1000 Benchmark", "1,000 Data Science tasks\nacross 7 Python libraries"),
                ("Model & Prompt Ablation", "Qwen-27B vs. Qwen-9B\nStandard vs. Negative Prompt"),
                ("Functional Verification", "LLM-as-a-Judge filtering\n(Retain Score ≥ 4 only)"),
            ],
            "badge": ("4,000 Cells → N = 2,544", "LLM-Judge-Filtered Solutions"),
        },
        {
            "x": 26.8,
            "header_color": "#2E86C1",
            "fill_color": "#F5FAFE",
            "phase_num": "PHASE 2 (RQ1 & RQ2)",
            "title": "Static AST Baselining",
            "items": [
                ("5-Class ITD Taxonomy", "Collection Choker · Math Loop\nString · RAM Hog · DIY Wheel"),
                ("Structural Metrics", "Radon CC, SLOC, Halstead,\nand Maintainability Index"),
                ("4-Tool Comparison", "itd-scanner vs. dslinter,\npandas-vet, and perflint"),
            ],
            "badge": ("731 ITD Flagged (28.7%)", "97.1% Existing Linter Blind Spot"),
        },
        {
            "x": 51.6,
            "header_color": "#B03A2E",
            "fill_color": "#FDF6F6",
            "phase_num": "PHASE 3 (RQ3)",
            "title": "Dynamic Input Scaling",
            "items": [
                ("Architectural Pairing", "AI (with ITD) vs. Clean Ref.\non compute-heavy libraries"),
                ("AST Synthetic Scaler", "Schema-preserving scaling:\n10³ · 10⁵ · 10⁶ rows/elements"),
                ("Isolated HW Profiler", "time.perf_counter & tracemalloc\n(1 warmup + 5 reps, 30s cutoff)"),
            ],
            "badge": ("604 Pairs → 1,168 Runs", "350 Complete 1M-Scale Pairs"),
        },
        {
            "x": 76.4,
            "header_color": "#1E8449",
            "fill_color": "#F4FAF6",
            "phase_num": "PHASE 4 (RQ3 & RQ4)",
            "title": "Statistical Analysis",
            "items": [
                ("Hardware Tax Metrics", "Slowdown ratio, RAM ratio,\nand 30s SLA timeout rates"),
                ("Correlation Analysis", "Spearman ρ & Pearson r across\n350 matched execution pairs"),
                ("Multivariable OLS Model", "Log-latency regression with\nCC & SLOC controls (p < 0.01)"),
            ],
            "badge": ("44.48x Median Slowdown", "36.6% SLA Timeouts at 10⁶"),
        },
    ]

    card_w = 21.6
    for i, ph in enumerate(phases):
        _draw_phase_card(
            ax=ax,
            x=ph["x"],
            w=card_w,
            header_color=ph["header_color"],
            fill_color=ph["fill_color"],
            phase_num=ph["phase_num"],
            title=ph["title"],
            items=ph["items"],
            badge_lines=ph["badge"],
        )
        if i < len(phases) - 1:
            x_start = ph["x"] + card_w + 0.35
            x_end = phases[i + 1]["x"] - 0.35
            arrow = FancyArrowPatch(
                (x_start, 21.0),
                (x_end, 21.0),
                arrowstyle="-|>,head_length=6.5,head_width=4.2",
                color="#4A5568",
                linewidth=1.8,
                zorder=5,
            )
            ax.add_patch(arrow)

    out_png = os.path.join(FIGURES_DIR, "fig0_methodology_overview.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved clean IEEE methodology figure: {out_png}")


if __name__ == "__main__":
    plot_methodology_overview()

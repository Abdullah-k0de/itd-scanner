"""
Phase 4: Statistical Correlation & Empirical Analysis Pipeline (`analyze_phase4.py`).

Resolves RQ1 (Static Quantification & Linter Discrepancy) and RQ2 (Static-to-Dynamic
Hardware Correlation & Multivariable Regression) by merging Phase 2 static metrics
with Phase 3 dynamic hardware profiles.

Outputs:
- Merged Dataset: `datasets/phase4_merged_analysis.csv`
- Tables (`experiments/tables/`):
  - `table5_rq1_linter_discrepancy_matrix.csv`
  - `table6_phase3_scaling_summary.csv`
  - `table7_rq2_spearman_correlations.csv`
  - `table8_rq2_multivariable_regression.csv`
- IEEE Figures (`experiments/figures/`, 300 DPI `.png` + vector `.pdf`):
  - `fig6_latency_scaling_divergence.png` / `.pdf`
  - `fig7_slowdown_by_smell_and_library.png` / `.pdf`
  - `fig8_correlation_heatmap.png` / `.pdf`
  - `fig9_linter_discrepancy_heatmap.png` / `.pdf`
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


# Clean, minimalist IEEE publication styling matching Phase 2
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#E0E0E0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE2_CSV = os.path.join(BASE_DIR, "datasets", "phase2_final_metrics.csv")
PHASE3_CSV = os.path.join(BASE_DIR, "datasets", "phase3_dynamic_profiles.csv")
MERGED_OUT_CSV = os.path.join(BASE_DIR, "datasets", "phase4_merged_analysis.csv")
TABLES_DIR = os.path.join(BASE_DIR, "experiments", "tables")
FIGURES_DIR = os.path.join(BASE_DIR, "experiments", "figures")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Clean academic colorblind-safe palette (consistent with Phase 2)
COLOR_27B_CTRL = "#1B4F72"   # Deep Navy Blue
COLOR_9B_CTRL  = "#5499C7"   # Soft Steel Blue
COLOR_27B_NEG  = "#B03A2E"   # Deep Crimson Red
COLOR_9B_NEG   = "#EB984E"   # Warm Amber / Ochre
COLOR_HUMAN    = "#1E8449"   # Forest Green
COLOR_NEUTRAL  = "#7F8C8D"   # Slate Gray
COLOR_ACCENT   = "#2E86C1"   # Clean IEEE Blue


def save_fig(fig: plt.Figure, base_name: str) -> None:
    """Save figure as 300 DPI PNG for manuscript/presentation inclusion."""
    png_path = os.path.join(FIGURES_DIR, f"{base_name}.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {png_path}")


def _parse_bool_col(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper() == "TRUE"


def _has_non_pd901_code(codes_str: object) -> bool:
    if pd.isna(codes_str):
        return False
    tokens = [c.strip() for c in str(codes_str).replace(";", ",").split(",") if c.strip()]
    return any(not tok.startswith("PD901") for tok in tokens)


def _sig_stars(p_val: float) -> str:
    if pd.isna(p_val):
        return "na"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


# =============================================================================
# PHASE 4A: Dataset Synthesis & Feature Merging
# =============================================================================

def load_and_merge_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load Phase 2 (`N = 2,544`) and Phase 3 (`phase3_dynamic_profiles.csv`),
    deduplicate, filter valid dynamic runs, merge static & dynamic features,
    and build a stacked paired-execution DataFrame for correlation/regression.
    """
    print(f"Loading Phase 2 static dataset: {PHASE2_CSV}")
    p2 = pd.read_csv(PHASE2_CSV)
    bool_cols = [
        "gen_collection_choker", "gen_math_looper", "gen_string_masher",
        "gen_ram_hog", "gen_diy_wheel", "gen_has_itd",
        "ref_collection_choker", "ref_math_looper", "ref_string_masher",
        "ref_ram_hog", "ref_diy_wheel", "ref_has_itd", "itd_introduced",
        "gen_dslinter_flagged", "gen_perflint_flagged", "gen_pandas_vet_flagged",
    ]
    for col in bool_cols:
        if col in p2.columns:
            p2[col] = _parse_bool_col(p2[col])

    p2["itd_total"] = p2["gen_itd_count"].astype(float)
    p2["itd_density"] = p2["itd_total"] / np.maximum(p2["gen_sloc"].astype(float), 1.0)
    p2["gen_pandas_vet_non_cosmetic"] = p2["gen_pandas_vet_codes"].apply(_has_non_pd901_code)

    print(f"Loading Phase 3 dynamic dataset: {PHASE3_CSV}")
    p3_raw = pd.read_csv(PHASE3_CSV)
    p3_dedup = p3_raw.drop_duplicates(subset=["candidate_id", "tier"], keep="last").copy()
    print(f"Phase 3 rows: {len(p3_raw)} raw -> {len(p3_dedup)} deduplicated (candidate_id, tier)")

    valid = p3_dedup[
        (p3_dedup["ref_status"] == "SUCCESS")
        & (p3_dedup["gen_status"].isin(["SUCCESS", "TIMEOUT"]))
    ].copy()
    print(f"Valid dynamic comparisons (ref=SUCCESS & gen in {{SUCCESS, TIMEOUT}}): {len(valid)}")

    static_cols = [
        "problem_id",
        "model_config",
        "gen_collection_choker",
        "gen_math_looper",
        "gen_string_masher",
        "gen_ram_hog",
        "gen_diy_wheel",
        "gen_has_itd",
        "itd_total",
        "itd_density",
        "gen_halstead_volume",
        "ref_halstead_volume",
        "gen_maintainability_index",
        "ref_maintainability_index",
        "gen_dslinter_flagged",
        "gen_perflint_flagged",
        "gen_perflint_codes",
        "gen_pandas_vet_flagged",
        "gen_pandas_vet_codes",
        "gen_pandas_vet_non_cosmetic",
    ]
    merged = valid.merge(p2[static_cols], on=["problem_id", "model_config"], how="left")

    # Compute derived dynamic & log metrics
    # Fallback recomputation of delta_latency_ratio if missing while latencies exist
    missing_ratio = merged["delta_latency_ratio"].isna() & merged["gen_latency_ms"].notna() & merged["ref_latency_ms"].notna()
    if missing_ratio.any():
        merged.loc[missing_ratio, "delta_latency_ratio"] = (
            merged.loc[missing_ratio, "gen_latency_ms"]
            / np.maximum(merged.loc[missing_ratio, "ref_latency_ms"], 0.0001)
        )

    merged["log10_slowdown"] = np.log10(np.clip(merged["delta_latency_ratio"].astype(float), 0.0001, None))
    merged["log10_memory_ratio"] = np.log10(np.clip(merged["delta_memory_ratio"].astype(float), 0.0001, None))
    merged["is_timeout"] = (merged["gen_status"] == "TIMEOUT").astype(int)
    merged["is_slower_than_ref"] = ((merged["delta_latency_ratio"] > 1.0) | (merged["is_timeout"] == 1)).astype(int)
    merged["is_severe_degradation"] = ((merged["delta_latency_ratio"] >= 10.0) | (merged["is_timeout"] == 1)).astype(int)
    merged["prompt_regime"] = np.where(
        merged["model_config"].str.contains("Control"), "Standard Control", "Negative Control"
    )

    merged.to_csv(MERGED_OUT_CSV, index=False)
    print(f"Saved merged Phase 4 dataset ({len(merged)} rows) to: {MERGED_OUT_CSV}")

    # Build stacked execution observation dataset pairing LLM ITD (is_itd=1) vs. Human Ref (is_itd=0)
    gen_obs = pd.DataFrame({
        "candidate_id": merged["candidate_id"],
        "problem_id": merged["problem_id"],
        "library": merged["library"],
        "model_config": merged["model_config"],
        "tier": merged["tier"],
        "scale_n": merged["scale_n"],
        "is_itd": 1,
        "itd_total": merged["itd_total"].astype(float),
        "itd_density": merged["itd_density"].astype(float),
        "cc": merged["gen_cyclomatic_complexity"].astype(float),
        "sloc": merged["gen_sloc"].astype(float),
        "halstead_volume": merged["gen_halstead_volume"].astype(float),
        "collection_choker": merged["gen_collection_choker"].astype(int),
        "diy_wheel": merged["gen_diy_wheel"].astype(int),
        "math_looper": merged["gen_math_looper"].astype(int),
        "string_masher": merged["gen_string_masher"].astype(int),
        "ram_hog": merged["gen_ram_hog"].astype(int),
        "latency_ms": merged["gen_latency_ms"].astype(float),
        "log10_latency": np.log10(np.clip(merged["gen_latency_ms"].astype(float), 0.0001, None)),
        "log10_slowdown": merged["log10_slowdown"].astype(float),
        "peak_ram_mb": merged["gen_peak_ram_mb"].astype(float),
        "is_timeout": merged["is_timeout"].astype(int),
    })

    ref_obs = pd.DataFrame({
        "candidate_id": merged["candidate_id"],
        "problem_id": merged["problem_id"],
        "library": merged["library"],
        "model_config": "Human_Reference",
        "tier": merged["tier"],
        "scale_n": merged["scale_n"],
        "is_itd": 0,
        "itd_total": 0.0,
        "itd_density": 0.0,
        "cc": merged["ref_cyclomatic_complexity"].astype(float),
        "sloc": merged["ref_sloc"].astype(float),
        "halstead_volume": merged["ref_halstead_volume"].astype(float),
        "collection_choker": 0,
        "diy_wheel": 0,
        "math_looper": 0,
        "string_masher": 0,
        "ram_hog": 0,
        "latency_ms": merged["ref_latency_ms"].astype(float),
        "log10_latency": np.log10(np.clip(merged["ref_latency_ms"].astype(float), 0.0001, None)),
        "log10_slowdown": 0.0,
        "peak_ram_mb": merged["ref_peak_ram_mb"].astype(float),
        "is_timeout": 0,
    })

    stacked = pd.concat([gen_obs, ref_obs], ignore_index=True)
    return p2, merged, stacked


# =============================================================================
# PHASE 4B: RQ1 Resolution (Linter Discrepancy Matrix)
# =============================================================================

def generate_table5_rq1_discrepancy(p2: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build RQ1 Linter Discrepancy & Blind Spot Matrix comparing itd-scanner
    against dslinter, pandas-vet, and perflint across all N = 2,544 snippets.
    """
    categories = [
        ("Collection Choker", "gen_collection_choker"),
        ("DIY Wheel", "gen_diy_wheel"),
        ("Math Looper", "gen_math_looper"),
        ("String Masher", "gen_string_masher"),
        ("RAM Hog", "gen_ram_hog"),
        ("Any ITD Pattern (Overall)", "gen_has_itd"),
    ]

    rows = []
    heatmap_rows = []
    for label, col in categories:
        sub = p2[p2[col] == True]
        n = len(sub)
        if n == 0:
            continue

        ds_cnt = int(sub["gen_dslinter_flagged"].sum())
        pv_all_cnt = int(sub["gen_pandas_vet_flagged"].sum())
        pv_true_cnt = int(sub["gen_pandas_vet_non_cosmetic"].sum())
        pf_all_cnt = int(sub["gen_perflint_flagged"].sum())
        # perflint only has W8201/W8202/W8205 (Python loop-global/invariant rules, zero DS rules)
        pf_ds_cnt = 0

        ds_pct = (ds_cnt / n) * 100.0
        pv_all_pct = (pv_all_cnt / n) * 100.0
        pv_true_pct = (pv_true_cnt / n) * 100.0
        pf_all_pct = (pf_all_cnt / n) * 100.0
        pf_ds_pct = 0.0

        # Domain blind spot = missed by both domain linters (dslinter & non-cosmetic pandas-vet)
        caught_by_any_ds_linter = int((sub["gen_dslinter_flagged"] | sub["gen_pandas_vet_non_cosmetic"]).sum())
        blind_spot_pct = ((n - caught_by_any_ds_linter) / n) * 100.0

        rows.append({
            "ITD Category": label,
            "Verified Instances (itd-scanner)": n,
            "itd-scanner Coverage (%)": 100.0,
            "dslinter Flagged (Count)": ds_cnt,
            "dslinter Coverage (%)": round(ds_pct, 1),
            "pandas-vet Any Flag (%)": round(pv_all_pct, 1),
            "pandas-vet Non-PD901 Count": pv_true_cnt,
            "pandas-vet True API Coverage (%)": round(pv_true_pct, 1),
            "perflint Generic Loop Flag (%)": round(pf_all_pct, 1),
            "perflint DS Vectorization Rules (%)": round(pf_ds_pct, 1),
            "Existing DS Linter Blind Spot (%)": round(blind_spot_pct, 1),
        })

        if label != "Any ITD Pattern (Overall)":
            heatmap_rows.append({
                "Category": label,
                "itd-scanner\n(Ref. Baseline)": 100.0,
                "perflint\n(Generic Loop)": round(pf_all_pct, 1),
                "perflint\n(DS Vector Rules)": 0.0,
                "pandas-vet\n(All Flags)": round(pv_all_pct, 1),
                "pandas-vet\n(Excl. PD901)": round(pv_true_pct, 1),
                "dslinter\n(Py3.12 Crash)": round(ds_pct, 1),
            })

    t5 = pd.DataFrame(rows)
    out_path = os.path.join(TABLES_DIR, "table5_rq1_linter_discrepancy_matrix.csv")
    t5.to_csv(out_path, index=False)
    print(f"Saved Table 5 (RQ1 Linter Discrepancy): {out_path}")

    hm_df = pd.DataFrame(heatmap_rows).set_index("Category")
    return t5, hm_df


# =============================================================================
# PHASE 4C: RQ2 Resolution Tables (Scaling Summary, Correlations & Regression)
# =============================================================================

def _summarize_group(sub: pd.DataFrame, group_type: str, group_name: str) -> Dict[str, object]:
    succ = sub[sub["gen_status"] == "SUCCESS"]
    n_pairs = len(sub)
    timeout_rate = (sub["is_timeout"].mean() * 100.0) if n_pairs > 0 else np.nan
    slower_pct = (sub["is_slower_than_ref"].mean() * 100.0) if n_pairs > 0 else np.nan
    severe_pct = (sub["is_severe_degradation"].mean() * 100.0) if n_pairs > 0 else np.nan
    med_mem_ratio = succ["delta_memory_ratio"].median() if len(succ) > 0 else np.nan

    return {
        "Stratification": group_type,
        "Group": group_name,
        "Valid Pairs (N)": n_pairs,
        "Median AI Latency (ms)": round(float(sub["gen_latency_ms"].median()), 3) if n_pairs else np.nan,
        "Median Ref Latency (ms)": round(float(sub["ref_latency_ms"].median()), 3) if n_pairs else np.nan,
        "Median Slowdown Ratio (x)": round(float(sub["delta_latency_ratio"].median()), 2) if n_pairs else np.nan,
        "Mean Slowdown Ratio (x)": round(float(sub["delta_latency_ratio"].mean()), 1) if n_pairs else np.nan,
        "Slower Than Ref >1x (%)": round(float(slower_pct), 1),
        "Severe Slowdown >=10x (%)": round(float(severe_pct), 1),
        "SLA Timeout Rate >30s (%)": round(float(timeout_rate), 1),
        "Median Memory Ratio (x)": round(float(med_mem_ratio), 2) if pd.notna(med_mem_ratio) else np.nan,
    }


def generate_table6_scaling_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Summarize Phase 3 dynamic execution penalties by Tier, Smell, Library, and Config."""
    rows: List[Dict[str, object]] = []

    for t, label in [(1, "Tier 1 (N=1,000)"), (2, "Tier 2 (N=100,000)"), (3, "Tier 3 (N=1,000,000)")]:
        sub = merged[merged["tier"] == t]
        rows.append(_summarize_group(sub, "Scale Tier", label))

    # Tier 3 stratifications (peak production stress scale)
    t3 = merged[merged["tier"] == 3]
    for smell in ["String Masher", "Collection Choker", "Math Looper", "DIY Wheel"]:
        sub = t3[t3["primary_smell"] == smell]
        if len(sub) > 0:
            rows.append(_summarize_group(sub, "Primary Smell (Tier 3)", smell))

    for lib in ["Pytorch", "Pandas", "Numpy", "Scipy", "Sklearn"]:
        sub = t3[t3["library"] == lib]
        if len(sub) > 0:
            rows.append(_summarize_group(sub, "Library (Tier 3)", lib))

    for cfg in ["27B_Control", "9B_Control", "27B_Negative", "9B_Negative"]:
        sub = t3[t3["model_config"] == cfg]
        if len(sub) > 0:
            rows.append(_summarize_group(sub, "Model Config (Tier 3)", cfg))

    t6 = pd.DataFrame(rows)
    out_path = os.path.join(TABLES_DIR, "table6_phase3_scaling_summary.csv")
    t6.to_csv(out_path, index=False)
    print(f"Saved Table 6 (Phase 3 Scaling Summary): {out_path}")
    return t6


def generate_table7_correlations(stacked: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Spearman rank-order (rho) and Pearson (r on log10) correlations
    at Tier 2 and Tier 3 across paired execution observations (`stacked`).
    Also returns a clean Spearman correlation matrix at Tier 3 for Figure 8.
    """
    static_features = [
        ("itd_total", "ITD_Total (Count)"),
        ("itd_density", "ITD_Density (ITD/SLOC)"),
        ("collection_choker", "Collection Choker"),
        ("diy_wheel", "DIY Wheel"),
        ("math_looper", "Math Looper"),
        ("string_masher", "String Masher"),
        ("cc", "Cyclomatic Complexity (CC)"),
        ("sloc", "Source Lines of Code (SLOC)"),
        ("halstead_volume", "Halstead Volume"),
    ]
    dynamic_targets = [
        ("latency_ms", "Execution Latency (ms)"),
        ("log10_slowdown", "Log10 Slowdown Ratio"),
        ("is_timeout", "SLA Timeout (>30s)"),
        ("peak_ram_mb", "Peak Heap RAM (MB)"),
    ]

    rows = []
    for tier in [2, 3]:
        sub_tier = stacked[stacked["tier"] == tier]
        for s_col, s_name in static_features:
            for d_col, d_name in dynamic_targets:
                pair = sub_tier[[s_col, d_col]].dropna()
                if len(pair) < 10 or pair[s_col].std() == 0 or pair[d_col].std() == 0:
                    continue
                rho, sp_p = stats.spearmanr(pair[s_col], pair[d_col])
                # For Pearson, compare against log10_latency when target is raw latency_ms
                if d_col == "latency_ms":
                    log_pair = sub_tier[[s_col, "log10_latency"]].dropna()
                    pr, pr_p = stats.pearsonr(log_pair[s_col], log_pair["log10_latency"])
                    pearson_note = "log10(Latency)"
                else:
                    pr, pr_p = stats.pearsonr(pair[s_col], pair[d_col])
                    pearson_note = d_name

                rows.append({
                    "Scale Tier": f"Tier {tier} (N={100_000 if tier == 2 else 1_000_000:,})",
                    "Static Predictor": s_name,
                    "Dynamic Target": d_name,
                    "Obs (N)": len(pair),
                    "Spearman rho": round(float(rho), 4),
                    "Spearman p-value": f"{sp_p:.2e}",
                    "Sig": _sig_stars(float(sp_p)),
                    f"Pearson r ({pearson_note})": round(float(pr), 4) if d_col == "latency_ms" else round(float(pr), 4),
                    "Pearson p-value": f"{pr_p:.2e}",
                })

    # Clean up Pearson column header so all rows share the same schema
    clean_rows = []
    for r in rows:
        p_val_r = [v for k, v in r.items() if k.startswith("Pearson r (")][0]
        clean_rows.append({
            "Scale Tier": r["Scale Tier"],
            "Static Predictor": r["Static Predictor"],
            "Dynamic Target": r["Dynamic Target"],
            "Obs (N)": r["Obs (N)"],
            "Spearman rho": r["Spearman rho"],
            "Spearman p-value": r["Spearman p-value"],
            "Sig": r["Sig"],
            "Pearson r": p_val_r,
            "Pearson p-value": r["Pearson p-value"],
        })

    t7 = pd.DataFrame(clean_rows)
    out_path = os.path.join(TABLES_DIR, "table7_rq2_spearman_correlations.csv")
    t7.to_csv(out_path, index=False)
    print(f"Saved Table 7 (RQ2 Spearman & Pearson Correlations): {out_path}")

    # Build Spearman correlation matrix at Tier 3 for Figure 8
    t3_sub = stacked[stacked["tier"] == 3].copy()
    matrix_cols = [
        ("itd_total", "ITD Total"),
        ("itd_density", "ITD Density"),
        ("collection_choker", "Collection Choker"),
        ("diy_wheel", "DIY Wheel"),
        ("cc", "Cyclomatic\nComplexity"),
        ("sloc", "Lines of\nCode (SLOC)"),
        ("latency_ms", "Execution\nLatency (ms)"),
        ("log10_slowdown", "Slowdown\nRatio (Log)"),
        ("is_timeout", "SLA Timeout\n(>30s)"),
        ("peak_ram_mb", "Peak RAM\n(MB)"),
    ]
    mat_df = t3_sub[[c for c, _ in matrix_cols]].copy()
    mat_df.columns = [lbl for _, lbl in matrix_cols]
    corr_matrix = mat_df.corr(method="spearman")
    return t7, corr_matrix


def generate_table8_regression(stacked: pd.DataFrame) -> pd.DataFrame:
    """
    Fit multivariable OLS log-linear regression at Tier 3 (N = 10^6):
        log10(Delta_Latency) = beta_0 + beta_1*CC + beta_2*SLOC + sum(gamma_i * ITD_i) + eps
    Proves which ITD categories remain statistically significant (p < 0.01)
    after controlling for Cyclomatic Complexity and SLOC.
    """
    features = [
        ("cc", "Cyclomatic Complexity (CC)"),
        ("sloc", "Physical SLOC"),
        ("collection_choker", "ITD: Collection Choker"),
        ("diy_wheel", "ITD: DIY Wheel"),
        ("string_masher", "ITD: String Masher"),
        ("math_looper", "ITD: Math Looper"),
    ]

    reg_rows = []
    for tier, target_col, model_label in [
        (3, "log10_latency", "Tier 3 (N=1,000,000, 350 Pairs / 700 Obs) - Log10(Execution Latency ms)"),
        (3, "log10_slowdown", "Tier 3 (N=1,000,000, 350 Pairs / 700 Obs) - Log10(Slowdown Ratio)"),
        (2, "log10_latency", "Tier 2 (N=100,000, 391 Pairs / 782 Obs) - Log10(Execution Latency ms)"),
        (2, "log10_slowdown", "Tier 2 (N=100,000, 391 Pairs / 782 Obs) - Log10(Slowdown Ratio)"),
    ]:
        t_sub = stacked[stacked["tier"] == tier][[target_col] + [f for f, _ in features]].dropna()
        y = t_sub[target_col].values
        X = np.column_stack([np.ones(len(t_sub))] + [t_sub[f].values for f, _ in features])

        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        resid = y - y_hat
        n_obs, k_params = X.shape
        df_resid = n_obs - k_params
        s2 = float(np.sum(resid ** 2) / df_resid)
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        t_stats = beta / se
        p_vals = stats.t.sf(np.abs(t_stats), df_resid) * 2.0

        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - (float(np.sum(resid ** 2)) / ss_tot)
        adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / df_resid

        # Overall F-statistic for model fit
        f_stat = ((ss_tot - float(np.sum(resid ** 2))) / (k_params - 1)) / s2
        f_pval = float(stats.f.sf(f_stat, k_params - 1, df_resid))

        names = ["Intercept (Baseline Ref)"] + [lbl for _, lbl in features]
        for idx, (name, b, s_err, t_v, p_v) in enumerate(zip(names, beta, se, t_stats, p_vals)):
            reg_rows.append({
                "Model": model_label,
                "Obs (N)": n_obs,
                "Model R2": round(r2, 4),
                "Adjusted R2": round(adj_r2, 4),
                "Model F-stat (p-val)": f"{f_stat:.2f} ({f_pval:.2e})",
                "Predictor": name,
                "Coeff (beta)": round(float(b), 4),
                "Std Error": round(float(s_err), 4),
                "t-Statistic": round(float(t_v), 3),
                "p-Value": f"{p_v:.3e}",
                "Sig": _sig_stars(float(p_v)),
                "Latency Multiplier (10^beta)": f"{10.0 ** b:.2f}x" if idx > 0 else "-",
            })

    t8 = pd.DataFrame(reg_rows)
    out_path = os.path.join(TABLES_DIR, "table8_rq2_multivariable_regression.csv")
    t8.to_csv(out_path, index=False)
    print(f"Saved Table 8 (RQ2 Multivariable Regression): {out_path}")
    return t8


# =============================================================================
# PHASE 4D: CLEAN IEEE PUBLICATION FIGURES (fig6 - fig9)
# =============================================================================

def plot_figure6_latency_divergence(merged: pd.DataFrame) -> None:
    """
    Figure 6: Runtime Latency Divergence & Production Timeout Escalation Across Scales.
    Panel (a): Median latency (with IQR shading) across Tier 1 (10^3), Tier 2 (10^5), Tier 3 (10^6)
               for Human Reference vs. ITD-Burdened Standard Control vs. Negative Control.
    Panel (b): Production SLA Timeout Rate (>30s) escalating with input size N.
    """
    tiers = [1, 2, 3]
    x_pos = np.array([0, 1, 2])
    x_labels = ["Tier 1\n(1,000 rows)", "Tier 2\n(100,000 rows)", "Tier 3\n(1,000,000 rows)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # --- Panel (a): Median Execution Latency (Log10 Scale) ---
    ax1.grid(True, which="major", zorder=0)

    def _get_stats(sub_df: pd.DataFrame, col: str) -> Tuple[List[float], List[float], List[float]]:
        meds, q25s, q75s = [], [], []
        for t in tiers:
            vals = sub_df[sub_df["tier"] == t][col].dropna()
            meds.append(float(np.median(vals)))
            q25s.append(float(np.percentile(vals, 25)))
            q75s.append(float(np.percentile(vals, 75)))
        return meds, q25s, q75s

    ref_med, ref_q25, ref_q75 = _get_stats(merged, "ref_latency_ms")
    ctrl_sub = merged[merged["prompt_regime"] == "Standard Control"]
    neg_sub = merged[merged["prompt_regime"] == "Negative Control"]
    ctrl_med, ctrl_q25, ctrl_q75 = _get_stats(ctrl_sub, "gen_latency_ms")
    neg_med, neg_q25, neg_q75 = _get_stats(neg_sub, "gen_latency_ms")

    ax1.plot(x_pos, ref_med, marker="o", linewidth=2.3, markersize=7, color=COLOR_HUMAN,
             label="Idiomatic Human Reference", zorder=4)
    ax1.fill_between(x_pos, ref_q25, ref_q75, color=COLOR_HUMAN, alpha=0.14, zorder=2)

    ax1.plot(x_pos, ctrl_med, marker="s", linewidth=2.3, markersize=7, color=COLOR_27B_CTRL,
             label="AI Code w/ ITD (Standard Prompt)", zorder=4)
    ax1.fill_between(x_pos, ctrl_q25, ctrl_q75, color=COLOR_27B_CTRL, alpha=0.14, zorder=2)

    ax1.plot(x_pos, neg_med, marker="^", linewidth=2.3, markersize=7.5, color=COLOR_27B_NEG,
             label="AI Code w/ ITD (Negative Control)", zorder=4)
    ax1.fill_between(x_pos, neg_q25, neg_q75, color=COLOR_27B_NEG, alpha=0.14, zorder=2)

    # Hard 30s timeout threshold line (label anchored cleanly at far right below the line)
    ax1.axhline(30000.0, color="#555555", linestyle=":", linewidth=1.4, zorder=3)
    ax1.text(2.10, 24000.0, "30s Hard Timeout Ceiling (SLA Cutoff)", fontsize=8.5,
             color="#444444", fontweight="bold", ha="right", va="top")

    # Direct clean endpoint annotations at Tier 3 (avoiding overlap)
    ax1.annotate(f"{ref_med[-1]:.1f} ms", xy=(2, ref_med[-1]), xytext=(1.94, ref_med[-1] * 0.42),
                 fontsize=9, fontweight="bold", color=COLOR_HUMAN, ha="center")
    ax1.annotate(f"{ctrl_med[-1]:,.0f} ms", xy=(2, ctrl_med[-1]), xytext=(1.68, ctrl_med[-1] * 2.0),
                 fontsize=9, fontweight="bold", color=COLOR_27B_CTRL, ha="center")
    ax1.annotate(f"{neg_med[-1]:,.0f} ms", xy=(2, neg_med[-1]), xytext=(1.94, neg_med[-1] * 0.40),
                 fontsize=9, fontweight="bold", color=COLOR_27B_NEG, ha="center")

    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 950000)
    ax1.set_xlim(-0.15, 2.15)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, fontweight="bold")
    ax1.set_ylabel("Median Execution Latency (ms, log scale)", fontweight="bold")
    ax1.set_title("(a) Execution Latency Trajectory (Median & IQR)", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    sns.despine(ax=ax1)

    # --- Panel (b): Production SLA Timeout Rate (%) ---
    ax2.grid(axis="y", zorder=0)
    timeout_all = [merged[merged["tier"] == t]["is_timeout"].mean() * 100.0 for t in tiers]
    timeout_ctrl = [ctrl_sub[ctrl_sub["tier"] == t]["is_timeout"].mean() * 100.0 for t in tiers]
    timeout_neg = [neg_sub[neg_sub["tier"] == t]["is_timeout"].mean() * 100.0 for t in tiers]

    width = 0.25
    b1 = ax2.bar(x_pos - width, timeout_ctrl, width, label="Standard Prompt ITD",
                 color=COLOR_27B_CTRL, edgecolor="#111111", linewidth=0.8, zorder=3)
    b2 = ax2.bar(x_pos, timeout_all, width, label="All ITD Pairs Combined",
                 color=COLOR_NEUTRAL, edgecolor="#111111", linewidth=0.8, zorder=3)
    b3 = ax2.bar(x_pos + width, timeout_neg, width, label="Negative Control ITD",
                 color=COLOR_27B_NEG, edgecolor="#111111", linewidth=0.8, zorder=3)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1,
                 f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_ylim(0, 52)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, fontweight="bold")
    ax2.set_ylabel("Solutions Exceeding 30s Timeout (%)", fontweight="bold")
    ax2.set_title("(b) Production SLA Timeout Escalation Rate", fontweight="bold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    sns.despine(ax=ax2)

    plt.tight_layout(w_pad=2.5)
    save_fig(fig, "fig6_latency_scaling_divergence")


def plot_figure7_smell_and_library(merged: pd.DataFrame) -> None:
    """
    Figure 7: Production-Scale Hardware Slowdown (Tier 3: N = 10^6) by Smell & Library.
    Panel (a): Median Slowdown Ratio (Delta Latency) by Primary ITD Smell Category.
    Panel (b): Median Slowdown Ratio Across Data Science Libraries.
    """
    t3 = merged[merged["tier"] == 3].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # --- Panel (a): By Primary ITD Smell ---
    smell_order = ["String Masher", "Collection Choker", "Math Looper", "DIY Wheel"]
    smell_stats = []
    for s in smell_order:
        sub = t3[t3["primary_smell"] == s]
        smell_stats.append({
            "label": s,
            "med": float(sub["delta_latency_ratio"].median()),
            "to": float(sub["is_timeout"].mean() * 100.0),
            "n": len(sub),
        })
    # Sort ascending so largest appears at top of horizontal bar chart
    smell_stats = sorted(smell_stats, key=lambda d: d["med"])
    y_pos1 = np.arange(len(smell_stats))
    vals1 = [d["med"] for d in smell_stats]
    colors1 = [COLOR_27B_NEG if v >= 50 else (COLOR_27B_CTRL if v >= 20 else COLOR_9B_CTRL) for v in vals1]

    ax1.grid(axis="x", zorder=0)
    bars1 = ax1.barh(y_pos1, vals1, height=0.55, color=colors1, edgecolor="#111111", linewidth=0.8, zorder=3)
    ax1.axvline(1.0, color=COLOR_HUMAN, linestyle="--", linewidth=1.6, zorder=4, label="1.0x Parity (Human Ref)")

    for bar, d in zip(bars1, smell_stats):
        w = bar.get_width()
        ax1.text(w * 1.15, bar.get_y() + bar.get_height() / 2.0,
                 f"{w:.1f}x  ({d['to']:.0f}% timeout, n={d['n']})",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")

    ax1.set_xscale("log")
    ax1.set_xlim(0.4, 15000)
    ax1.set_yticks(y_pos1)
    ax1.set_yticklabels([d["label"] for d in smell_stats], fontweight="bold")
    ax1.set_xlabel("Median Slowdown Ratio vs. Reference (log scale)", fontweight="bold")
    ax1.set_title("(a) Slowdown Penalty by Primary ITD Smell (N=10⁶)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    sns.despine(ax=ax1)

    # --- Panel (b): By Data Science Library ---
    lib_map = {"Pytorch": "PyTorch", "Pandas": "Pandas", "Numpy": "NumPy", "Scipy": "SciPy", "Sklearn": "Scikit-Learn"}
    lib_stats = []
    for raw_lib, disp_lib in lib_map.items():
        sub = t3[t3["library"] == raw_lib]
        if len(sub) > 0:
            lib_stats.append({
                "label": disp_lib,
                "med": float(sub["delta_latency_ratio"].median()),
                "to": float(sub["is_timeout"].mean() * 100.0),
                "n": len(sub),
            })
    lib_stats = sorted(lib_stats, key=lambda d: d["med"])
    y_pos2 = np.arange(len(lib_stats))
    vals2 = [d["med"] for d in lib_stats]
    colors2 = [COLOR_27B_NEG if v >= 50 else (COLOR_27B_CTRL if v >= 20 else COLOR_9B_CTRL) for v in vals2]

    ax2.grid(axis="x", zorder=0)
    bars2 = ax2.barh(y_pos2, vals2, height=0.55, color=colors2, edgecolor="#111111", linewidth=0.8, zorder=3)
    ax2.axvline(1.0, color=COLOR_HUMAN, linestyle="--", linewidth=1.6, zorder=4, label="1.0x Parity (Human Ref)")

    for bar, d in zip(bars2, lib_stats):
        w = bar.get_width()
        ax2.text(w * 1.18, bar.get_y() + bar.get_height() / 2.0,
                 f"{w:,.1f}x  ({d['to']:.0f}% timeout)",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")

    ax2.set_xscale("log")
    ax2.set_xlim(0.4, 150000)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels([d["label"] for d in lib_stats], fontweight="bold")
    ax2.set_xlabel("Median Slowdown Ratio vs. Reference (log scale)", fontweight="bold")
    ax2.set_title("(b) Slowdown Penalty by Target Library (N=10⁶)", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    sns.despine(ax=ax2)

    plt.tight_layout(w_pad=2.8)
    save_fig(fig, "fig7_slowdown_by_smell_and_library")


def plot_figure8_correlation_heatmap(corr_matrix: pd.DataFrame) -> None:
    """
    Figure 8: Static-to-Dynamic Spearman Rank-Order Correlation Matrix (Tier 3: N = 10^6).
    Clean lower-triangle annotated IEEE correlation heatmap.
    """
    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    cmap = sns.diverging_palette(230, 15, s=80, l=45, as_cmap=True)
    cmap.set_bad("#EFEFEF")
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=cmap,
        vmin=-0.5,
        vmax=1.0,
        center=0.0,
        square=True,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.5, "weight": "bold"},
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.78, "label": "Spearman Correlation Coefficient (ρ)"},
        ax=ax,
    )

    # Mark undefined NaN cell (Peak RAM vs SLA Timeout: timed-out runs cannot report RAM)
    rows_n, cols_n = corr_matrix.shape
    for r in range(rows_n):
        for c in range(r):
            if pd.isna(corr_matrix.iloc[r, c]):
                ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor="#EAECEE", edgecolor="#FFFFFF", lw=0.6))
                ax.text(c + 0.5, r + 0.5, "N/A*", ha="center", va="center",
                        fontsize=8.0, fontweight="bold", color="#555555")

    ax.text(0.0, -0.17, "*N/A: Timed-out executions (>30s) terminate prior to peak RAM reporting.",
            transform=ax.transAxes, fontsize=8.3, color="#555555", style="italic")

    ax.set_title("Static Code Metrics vs. Dynamic Hardware Penalties (Spearman ρ, N=10⁶)",
                 fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontweight="bold")
    plt.yticks(rotation=0, fontweight="bold")

    save_fig(fig, "fig8_correlation_heatmap")


def plot_figure9_linter_discrepancy_heatmap(hm_df: pd.DataFrame) -> None:
    """
    Figure 9: RQ1 Baseline Linter Discrepancy & Blind Spot Heatmap (% Detected).
    Visualizes exact overlap of baseline linters with verified ITD categories.
    """
    fig, ax = plt.subplots(figsize=(10.8, 4.5))

    sns.heatmap(
        hm_df,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 9.8, "weight": "bold"},
        linewidths=0.8,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Co-Flag / Detection Overlap Rate (%)"},
        ax=ax,
    )

    # Append % symbol to cell annotations for clarity
    for text in ax.texts:
        text.set_text(f"{text.get_text()}%")

    ax.set_title("RQ2 Tool Overlap vs. Domain Coverage on Debt-Burdened Files (N=731 / 2,544)",
                 fontweight="bold", pad=12)
    ax.set_ylabel("")
    ax.set_xlabel("")
    plt.xticks(rotation=0, fontweight="bold")
    plt.yticks(rotation=0, fontweight="bold")

    save_fig(fig, "fig9_linter_discrepancy_heatmap")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main() -> None:
    print("=" * 84)
    print("PHASE 4: STATISTICAL CORRELATION & EMPIRICAL ANALYSIS")
    print("=" * 84)

    p2, merged, stacked = load_and_merge_datasets()

    t5, hm_df = generate_table5_rq1_discrepancy(p2)
    t6 = generate_table6_scaling_summary(merged)
    t7, corr_matrix = generate_table7_correlations(stacked)
    t8 = generate_table8_regression(stacked)

    print("\n--- Generating IEEE Publication Figures (fig6 - fig9) ---")
    plot_figure6_latency_divergence(merged)
    plot_figure7_smell_and_library(merged)
    plot_figure8_correlation_heatmap(corr_matrix)
    plot_figure9_linter_discrepancy_heatmap(hm_df)

    print("\n" + "=" * 84)
    print("KEY SUMMARY OUTPUTS")
    print("=" * 84)
    print("\n[Table 5] RQ1 Linter Discrepancy Matrix:")
    print(t5.to_string(index=False))

    print("\n[Table 6] Phase 3 Scaling Summary:")
    print(t6.to_string(index=False))

    print("\n[Table 7] Top Tier 3 Spearman Correlations with Execution Latency & Slowdown:")
    print(t7[t7["Scale Tier"].str.startswith("Tier 3")].to_string(index=False))

    print("\n[Table 8] Multivariable Log-Linear Regression at Tier 3 (N=1,000,000):")
    print(t8[t8["Model"].str.startswith("Tier 3")].to_string(index=False))
    print("\nPhase 4 statistical pipeline finished successfully.")


if __name__ == "__main__":
    main()

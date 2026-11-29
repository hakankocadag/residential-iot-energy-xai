"""Phase 1 - Script 02: Exploratory Data Analysis & Publication-Quality Visuals.

Generates three 300-DPI diagnostic figures in outputs/figures/:
1. 01_target_skew_vs_log.png: Raw vs. log1p(Appliances) histograms + KDE and Q-Q plots.
2. 02_temporal_patterns.png: Hourly load curve and Day-of-Week profile with 95% CIs.
3. 03_correlation_heatmap.png: Full Pearson correlation matrix across continuous variables.

Also records numerical EDA insights to outputs/summaries/eda_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_PATH = PROJECT_ROOT / "outputs" / "summaries" / "eda_summary.json"

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def configure_plot_style() -> None:
    """Configure consistent publication-grade Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 14.5,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
        }
    )


def plot_dist_panel(
    ax: plt.Axes,
    series: pd.Series,
    title: str,
    xlabel: str,
    color: str,
    bins: int,
) -> dict[str, float]:
    """Plot histogram + KDE with Mean/Median lines and summary stat callout."""
    mean_val = float(series.mean())
    median_val = float(series.median())
    std_val = float(series.std())
    skew_val = float(series.skew())
    kurt_val = float(series.kurt())

    sns.histplot(
        series,
        bins=bins,
        stat="density",
        color=color,
        alpha=0.38,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )
    sns.kdeplot(series, color=color, linewidth=2.2, ax=ax)

    ax.axvline(mean_val, color="#D62728", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#1F77B4", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")

    stats_text = (
        f"Mean   = {mean_val:.2f}\n"
        f"Median = {median_val:.2f}\n"
        f"Std    = {std_val:.2f}\n"
        f"Skew   = {skew_val:.3f}\n"
        f"Kurt   = {kurt_val:.3f}"
    )
    ax.text(
        0.97,
        0.95,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FAFAFA", "edgecolor": "#BDBDBD", "alpha": 0.95},
    )
    ax.set_title(title, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(loc="center right", frameon=True)

    return {
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
    }


def plot_qq_panel(
    ax: plt.Axes,
    series: pd.Series,
    title: str,
    ylabel: str,
    point_color: str,
) -> float:
    """Plot Normal Q-Q probability plot and return R^2 goodness-of-fit."""
    (osm, osr), (slope, intercept, r_val) = stats.probplot(series.to_numpy(), dist="norm", plot=None)
    r_squared = float(r_val ** 2)

    ax.scatter(osm, osr, s=10, alpha=0.45, color=point_color, edgecolors="none", label="Sample Quantiles")
    fit_line = slope * osm + intercept
    ax.plot(osm, fit_line, color="#D62728", linewidth=2.0, linestyle="--", label=f"Normal Fit ($R^2 = {r_squared:.4f}$)")

    ax.set_title(title, pad=10)
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", frameon=True)
    return r_squared


def generate_target_distribution_figure(df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """Create 01_target_skew_vs_log.png comparing raw and log1p(Appliances)."""
    raw_target = df["Appliances"]
    log_target = pd.Series(np.log1p(raw_target), name="log1p_Appliances")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    raw_stats = plot_dist_panel(
        axes[0, 0],
        raw_target,
        "(A) Raw Target Distribution: Appliances (Wh)",
        "Appliances Energy Consumption (Wh)",
        color="#2B5B84",
        bins=60,
    )
    log_stats = plot_dist_panel(
        axes[0, 1],
        log_target,
        "(B) Log-Transformed Distribution: np.log1p(Appliances)",
        "log(1 + Appliances [Wh])",
        color="#2A9D8F",
        bins=45,
    )
    raw_r2 = plot_qq_panel(
        axes[1, 0],
        raw_target,
        "(C) Normal Q-Q Plot: Raw Appliances (Wh)",
        "Ordered Raw Values (Wh)",
        point_color="#2B5B84",
    )
    log_r2 = plot_qq_panel(
        axes[1, 1],
        log_target,
        "(D) Normal Q-Q Plot: np.log1p(Appliances)",
        "Ordered log(1 + Appliances)",
        point_color="#2A9D8F",
    )

    fig.suptitle(
        "Target Distribution Diagnostics: Severe Right Skew vs. Log1p Variance Stabilization",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")

    return {
        "raw": {**raw_stats, "qq_r2": raw_r2},
        "log1p": {**log_stats, "qq_r2": log_r2},
    }


def generate_temporal_patterns_figure(df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """Create 02_temporal_patterns.png showing hourly and day-of-week load curves."""
    temp_df = df[["date", "Appliances"]].copy()
    temp_df["hour"] = temp_df["date"].dt.hour
    temp_df["day_name"] = pd.Categorical(
        temp_df["date"].dt.day_name(),
        categories=DAY_ORDER,
        ordered=True,
    )
    temp_df["is_weekend"] = temp_df["day_name"].isin(["Saturday", "Sunday"])
    overall_mean = float(temp_df["Appliances"].mean())

    hourly = (
        temp_df.groupby("hour")["Appliances"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )
    hourly["sem"] = hourly["std"] / np.sqrt(hourly["count"])
    hourly["ci95"] = 1.96 * hourly["sem"]

    daily = (
        temp_df.groupby("day_name", observed=False)["Appliances"]
        .agg(["count", "mean", "std", "median"])
        .reindex(DAY_ORDER)
        .reset_index()
    )
    daily["sem"] = daily["std"] / np.sqrt(daily["count"])
    daily["ci95"] = 1.96 * daily["sem"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Panel A: Hourly consumption profile with 95% CI
    ax1.plot(
        hourly["hour"],
        hourly["mean"],
        color="#1B4F72",
        marker="o",
        linewidth=2.3,
        markersize=5.5,
        label="Hourly Mean (Wh)",
    )
    ax1.fill_between(
        hourly["hour"],
        hourly["mean"] - hourly["ci95"],
        hourly["mean"] + hourly["ci95"],
        color="#5DADE2",
        alpha=0.28,
        label="95% Confidence Interval",
    )
    ax1.axhline(overall_mean, color="#7F8C8D", linestyle="--", linewidth=1.3, label=f"Overall Mean ({overall_mean:.1f} Wh)")

    peak_idx = int(hourly["mean"].idxmax())
    trough_idx = int(hourly["mean"].idxmin())
    peak_hr, peak_val = int(hourly.loc[peak_idx, "hour"]), float(hourly.loc[peak_idx, "mean"])
    trough_hr, trough_val = int(hourly.loc[trough_idx, "hour"]), float(hourly.loc[trough_idx, "mean"])

    ax1.annotate(
        f"Peak: {peak_hr:02d}:00\n({peak_val:.1f} Wh)",
        xy=(peak_hr, peak_val),
        xytext=(peak_hr - 4.2, peak_val + 8),
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.3},
        fontsize=9,
        fontweight="bold",
        color="#C0392B",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF5F5", "edgecolor": "#C0392B"},
    )
    ax1.annotate(
        f"Trough: {trough_hr:02d}:00\n({trough_val:.1f} Wh)",
        xy=(trough_hr, trough_val),
        xytext=(trough_hr + 0.8, trough_val - 19),
        arrowprops={"arrowstyle": "->", "color": "#1F618D", "lw": 1.3},
        fontsize=9,
        fontweight="bold",
        color="#1F618D",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EBF5FB", "edgecolor": "#1F618D"},
    )

    ax1.set_xticks(range(0, 24, 2))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=35, ha="right")
    ax1.set_title("(A) Diurnal Load Profile: Mean Consumption by Hour of Day", pad=10)
    ax1.set_xlabel("Hour of Day (00:00 – 23:00)")
    ax1.set_ylabel("Mean Appliances Consumption (Wh)")
    ax1.set_ylim(20, hourly["mean"].max() + 35)
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Day-of-week profile highlighting midweek vs weekend
    bar_colors = [
        "#E67E22" if day in {"Saturday", "Sunday"} else "#2E86C1"
        for day in daily["day_name"]
    ]
    x_pos = np.arange(len(daily))
    bars = ax2.bar(
        x_pos,
        daily["mean"],
        yerr=daily["ci95"],
        capsize=4.5,
        color=bar_colors,
        edgecolor="#2C3E50",
        linewidth=0.7,
        alpha=0.88,
        error_kw={"elinewidth": 1.4, "ecolor": "#2C3E50"},
    )
    ax2.axhline(overall_mean, color="#7F8C8D", linestyle="--", linewidth=1.3, label=f"Overall Mean ({overall_mean:.1f} Wh)")

    for bar, mean_val, ci_val in zip(bars, daily["mean"], daily["ci95"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_val + ci_val + 1.8,
            f"{mean_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#2C3E50",
        )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2E86C1", edgecolor="#2C3E50", label="Midweek (Mon–Fri)"),
        Patch(facecolor="#E67E22", edgecolor="#2C3E50", label="Weekend (Sat–Sun)"),
        plt.Line2D([0], [0], color="#7F8C8D", linestyle="--", linewidth=1.3, label=f"Overall Mean ({overall_mean:.1f} Wh)"),
    ]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(daily["day_name"], rotation=25, ha="right")
    ax2.set_title("(B) Weekly Behavioral Profile: Midweek vs. Weekend Consumption", pad=10)
    ax2.set_xlabel("Day of Week (Monday to Sunday)")
    ax2.set_ylabel("Mean Appliances Consumption (Wh)")
    ax2.set_ylim(0, daily["mean"].max() + 40)
    ax2.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=True)

    fig.suptitle(
        "Temporal Consumption Dynamics: Diurnal Peaks and Weekday–Weekend Regimes",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")

    midweek_stats = temp_df[~temp_df["is_weekend"]]["Appliances"]
    weekend_stats = temp_df[temp_df["is_weekend"]]["Appliances"]

    return {
        "overall_mean_wh": overall_mean,
        "hourly_peak": {"hour": peak_hr, "mean_wh": peak_val},
        "hourly_trough": {"hour": trough_hr, "mean_wh": trough_val},
        "hourly_table": hourly[["hour", "count", "mean", "std", "median", "ci95"]].to_dict(orient="records"),
        "daily_table": [
            {
                "day_name": str(row["day_name"]),
                "count": int(row["count"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "median": float(row["median"]),
                "ci95": float(row["ci95"]),
            }
            for _, row in daily.iterrows()
        ],
        "midweek_vs_weekend": {
            "midweek_mean": float(midweek_stats.mean()),
            "midweek_median": float(midweek_stats.median()),
            "midweek_std": float(midweek_stats.std()),
            "weekend_mean": float(weekend_stats.mean()),
            "weekend_median": float(weekend_stats.median()),
            "weekend_std": float(weekend_stats.std()),
        },
    }


def generate_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    """Create 03_correlation_heatmap.png across all continuous variables."""
    numeric_cols = [col for col in df.columns if col != "date"]
    corr_matrix = df[numeric_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(20, 16))
    sns.heatmap(
        corr_matrix,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        linecolor="#EAECEE",
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient (r)"},
        ax=ax,
    )
    ax.set_title(
        "Full Pearson Correlation Matrix: Target, Indoor Sensors, Weather & Random Noise (rv1, rv2)",
        pad=14,
        fontsize=15,
        fontweight="bold",
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")

    target_corr = corr_matrix["Appliances"].drop("Appliances").sort_values(ascending=False)

    # Extract highest off-diagonal sensor pairs
    temp_cols = [f"T{i}" for i in range(1, 10)]
    rh_cols = [f"RH_{i}" for i in range(1, 10)]

    def top_pairs(cols: list[str], top_k: int = 5) -> list[dict[str, Any]]:
        sub = corr_matrix.loc[cols, cols]
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "pearson_r": float(sub.iloc[i, j]),
                    }
                )
        pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
        return pairs[:top_k]

    all_pairs = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            f_a, f_b = numeric_cols[i], numeric_cols[j]
            if f_a == "Appliances" or f_b == "Appliances":
                continue
            all_pairs.append(
                {
                    "feature_a": f_a,
                    "feature_b": f_b,
                    "pearson_r": float(corr_matrix.loc[f_a, f_b]),
                }
            )
    all_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    return {
        "num_continuous_vars": len(numeric_cols),
        "target_top_positive_correlations": [
            {"feature": k, "pearson_r": float(v)} for k, v in target_corr.head(8).items()
        ],
        "target_top_negative_correlations": [
            {"feature": k, "pearson_r": float(v)} for k, v in target_corr.tail(6).items()
        ],
        "top_indoor_temperature_pairs": top_pairs(temp_cols, top_k=5),
        "top_indoor_humidity_pairs": top_pairs(rh_cols, top_k=5),
        "top_overall_feature_pairs": all_pairs[:10],
        "noise_variable_validation": {
            "rv1_vs_rv2": float(corr_matrix.loc["rv1", "rv2"]),
            "rv1_vs_Appliances": float(corr_matrix.loc["rv1", "Appliances"]),
            "rv2_vs_Appliances": float(corr_matrix.loc["rv2", "Appliances"]),
        },
    }


def main() -> None:
    """Execute EDA plotting and save numerical summaries."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    configure_plot_style()
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    dist_summary = generate_target_distribution_figure(
        df, FIGURES_DIR / "01_target_skew_vs_log.png"
    )
    temporal_summary = generate_temporal_patterns_figure(
        df, FIGURES_DIR / "02_temporal_patterns.png"
    )
    corr_summary = generate_correlation_heatmap(
        df, FIGURES_DIR / "03_correlation_heatmap.png"
    )

    eda_summary = {
        "distribution_diagnostics": dist_summary,
        "temporal_diagnostics": temporal_summary,
        "correlation_diagnostics": corr_summary,
    }
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    print(f"[INFO] Saved EDA summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()

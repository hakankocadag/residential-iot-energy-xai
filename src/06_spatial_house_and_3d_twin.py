"""Phase 4 - Script 06: 2D Spatial SHAP Floor-Plan Heatmap & Interactive 3D Digital Twin.

Produces:
  1. Written Report Deliverable:
     - outputs/figures/09_2d_floorplan_shap_heatmap.png (300 DPI)
       High-resolution architectural 2-floor schematic (Floor 1 Ground + Floor 2 Upper
       & North Exterior, modeled after Figs. 5-6 of Candanedo et al., 2017) colored by
       TreeSHAP attribution (LinearSHAP shares shown alongside), contrasting the
       TreeSHAP Top-3 Kept Nodes (66.7% hardware cost saved; retained R^2 read from
       the Exp4 Pareto sweep) against the 6 Pruned Nodes.
  2. Live Presentation Deliverable:
     - presentation/interactive_3d_house_digital_twin.html
       Self-contained, offline-capable interactive 6-view presentation deck and 3D
       architectural Digital Twin of the 280 m^2 Belgian passive house.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARIES_DIR = PROJECT_ROOT / "outputs" / "summaries"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"

LITERATURE_JSON = SUMMARIES_DIR / "literature_experiment_summary.json"
TOURNAMENT_JSON = SUMMARIES_DIR / "pipeline_tournament_summary.json"

FLOORPLAN_PNG = FIGURES_DIR / "09_2d_floorplan_shap_heatmap.png"
DIGITAL_TWIN_HTML = PRESENTATION_DIR / "interactive_3d_house_digital_twin.html"

ROOM_METADATA: dict[int, dict[str, Any]] = {
    1: {
        "code": "T1 / RH_1",
        "name": "Kitchen",
        "floor": 1,
        "appliances": "Fridge, Induction cooktop, Hood, Microwave, Oven, Dishwasher, Coffee machine",
        "rect": (6.0, 12.0, 39.0, 31.0),  # (x, y, w, h) inside Floor 1 local [0..100, 0..100]
    },
    2: {
        "code": "T2 / RH_2",
        "name": "Living Room",
        "floor": 1,
        "appliances": "TV 138 cm, Hard drive enclosure, DVD player, Cable box, Laptop, Ink-jet printer, Blinds",
        "rect": (50.0, 48.0, 44.0, 40.0),
    },
    3: {
        "code": "T3 / RH_3",
        "name": "Laundry Room",
        "floor": 1,
        "appliances": "Small Fridge, Upright freezer, Wine cellar (160 bottles), Washer, Dryer, Router, NAS",
        "rect": (6.0, 48.0, 39.0, 40.0),
    },
    4: {
        "code": "T4 / RH_4",
        "name": "Office Room",
        "floor": 1,
        "appliances": "2 Desktop computers, 3 Monitors, 1 Router, 1 Laptop, Copier-printer, Electric blinds",
        "rect": (50.0, 12.0, 44.0, 31.0),
    },
    5: {
        "code": "T5 / RH_5",
        "name": "Bathroom 1",
        "floor": 2,
        "appliances": "2 Electric toothbrushes, Hair dryer, Upstairs HRV exhaust humidity node",
        "rect": (26.0, 12.0, 32.0, 31.0),
    },
    6: {
        "code": "T6 / RH_6",
        "name": "North Exterior",
        "floor": 2,  # drawn beside the upper floor; the node itself is outdoors
        "exterior": True,
        "appliances": "Exterior north-facade weather node (collinear with airport T_out, r = 0.975)",
        "rect": (3.0, 36.0, 19.0, 44.0),
    },
    7: {
        "code": "T7 / RH_7",
        "name": "Ironing Room",
        "floor": 2,
        "appliances": "Electric iron, Alarm clock, Radio, Electric blind",
        "rect": (62.0, 48.0, 33.0, 40.0),
    },
    8: {
        "code": "T8 / RH_8",
        "name": "Teenager Room 2",
        "floor": 2,
        "appliances": "Desktop computer, Monitor, Alarm clock, Electric blind (high evening occupancy)",
        "rect": (62.0, 12.0, 33.0, 31.0),
    },
    9: {
        "code": "T9 / RH_9",
        "name": "Parents' Room",
        "floor": 2,
        "appliances": "Alarm clock, Radio, Electric blind, 2 Lamps (low standby load, collinear w/ T7/T8)",
        "rect": (26.0, 48.0, 32.0, 40.0),
    },
}


ZONE_RATIONALE: dict[int, str] = {
    3: "Houses high-draw washer, tumble dryer, upright freezer, small fridge, 160-bottle wine cellar & NAS.",
    2: "Primary family occupancy hub (138 cm TV, DVR/DVD, laptop, blinds) + central HRV thermal coupling.",
    8: "Upper-floor evening PC/monitor activity; correlates with the other bedrooms ({proxy}).",
}


def _tree_top3_ids(zones_list: list[dict[str, Any]]) -> list[int]:
    """Zone IDs ranked 1..3 by TreeSHAP share."""
    ranked = sorted(zones_list, key=lambda z: int(z["Rank_TreeSHAP"]))
    return [int(z["Zone_ID"]) for z in ranked[:3]]


def _linear_top3_ids(zones_list: list[dict[str, Any]]) -> list[int]:
    """Zone IDs ranked 1..3 by LinearSHAP share."""
    ranked = sorted(zones_list, key=lambda z: -float(z["LinearSHAP_Share_pct"]))
    return [int(z["Zone_ID"]) for z in ranked[:3]]


def _t8_proxy_text() -> str:
    """Pearson r of T8 with the other upstairs bedrooms, computed from the dataset."""
    df = pd.read_csv(DATA_PATH, usecols=["T7", "T8", "T9"])
    r87 = float(df["T8"].corr(df["T7"]))
    r89 = float(df["T8"].corr(df["T9"]))
    return f"r = {r87:.2f} with T7, {r89:.2f} with T9"


def _zone_rationale(z_id: int, proxy_text: str) -> str:
    """Physical rationale text for a kept zone."""
    if z_id in ZONE_RATIONALE:
        return ZONE_RATIONALE[z_id].format(proxy=proxy_text)
    return ROOM_METADATA[z_id]["appliances"]


def generate_2d_floorplan_shap_heatmap(lit_data: dict[str, Any], out_path: Path) -> None:
    """Render figures/09_2d_floorplan_shap_heatmap.png at 300 DPI."""
    exp4 = lit_data["experiment_4_shap_sensor_placement"]
    zones_list = exp4["zone_ranking"]
    pareto_list = exp4["pareto_sweep"]
    top3_info = exp4["top3_env_summary"]

    zone_by_id = {int(z["Zone_ID"]): z for z in zones_list}
    top3_order = _tree_top3_ids(zones_list)
    top3_ids = set(top3_order)
    top3_label = " + ".join(f"T{z}" for z in top3_order)
    proxy_text = _t8_proxy_text()
    vif_df = pd.read_csv(TABLES_DIR / "vif_table.csv")
    indoor_t = [f"T{i}" for i in ROOM_METADATA if not ROOM_METADATA[i].get("exterior")]
    indoor_vif = vif_df[vif_df["Feature"].isin(indoor_t)].sort_values("VIF_Centered", ascending=False).iloc[0]
    indoor_vif_max = float(indoor_vif["VIF_Centered"])
    indoor_vif_feat = str(indoor_vif["Feature"])

    def kept_on_floor(floor_num: int) -> str:
        parts = []
        for rank, z_id in enumerate(top3_order, start=1):
            if ROOM_METADATA[z_id]["floor"] == floor_num:
                share = float(zone_by_id[z_id]["TreeSHAP_Share_pct"])
                parts.append(f"#{rank} {ROOM_METADATA[z_id]['name']} (T{z_id}/RH_{z_id}: {share:.1f}%)")
        return ", ".join(parts) if parts else "no kept nodes"

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(18, 11.2))
    fig.patch.set_facecolor("#F8FAFC")

    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.48, 0.85],
        width_ratios=[1.0, 1.0],
        hspace=0.24,
        wspace=0.16,
    )

    cmap = plt.get_cmap("YlOrRd")
    norm = mcolors.Normalize(vmin=5.0, vmax=20.0)

    def draw_floor_panel(ax: plt.Axes, floor_num: int, title: str, subtitle: str) -> None:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        ax.set_facecolor("#F8FAFC")

        # Outer structural shell
        shell = mpatches.FancyBboxPatch(
            (1.5, 4.0),
            97.0,
            92.0,
            boxstyle="round,pad=0,rounding_size=2.0",
            facecolor="#FFFFFF",
            edgecolor="#334155",
            linewidth=2.2,
            zorder=1,
        )
        ax.add_patch(shell)

        # Header ribbon inside panel
        hdr = mpatches.FancyBboxPatch(
            (1.5, 89.0),
            97.0,
            7.0,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor="#0F172A",
            edgecolor="#0F172A",
            zorder=2,
        )
        ax.add_patch(hdr)
        ax.text(3.5, 93.3, title, fontsize=10.2, fontweight="bold", color="#FFFFFF", va="center", zorder=3)
        ax.text(3.5, 90.5, subtitle, fontsize=7.8, color="#CBD5E1", va="center", zorder=3)
        ax.text(96.5, 93.3, "N ↑ (+10° SW)", fontsize=7.8, fontweight="bold", color="#FBBF24", ha="right", va="center", zorder=3)

        short_names = {
            1: "Kitchen",
            2: "Living Room",
            3: "Laundry Room",
            4: "Office Room",
            5: "Bathroom 1",
            6: "North Ext.",
            7: "Ironing Rm",
            8: "Teen Room 2",
            9: "Parents' Rm",
        }

        for z_id, meta in ROOM_METADATA.items():
            if meta["floor"] != floor_num:
                continue
            z_stat = zone_by_id[z_id]
            rank = int(z_stat["Rank_TreeSHAP"])
            t_share = float(z_stat["TreeSHAP_Share_pct"])
            l_share = float(z_stat["LinearSHAP_Share_pct"])
            t_val = float(z_stat["TreeSHAP_T"])
            rh_val = float(z_stat["TreeSHAP_RH"])
            is_kept = z_id in top3_ids

            rx, ry, rw, rh = meta["rect"]
            cx = rx + rw / 2.0
            fill_rgba = cmap(norm(t_share))
            border_col = "#059669" if is_kept else "#94A3B8"
            border_lw = 3.0 if is_kept else 1.5
            border_ls = "-" if is_kept else "--"

            room_box = mpatches.FancyBboxPatch(
                (rx, ry),
                rw,
                rh,
                boxstyle="round,pad=0,rounding_size=1.5",
                facecolor=fill_rgba,
                edgecolor=border_col,
                linewidth=border_lw,
                linestyle=border_ls,
                alpha=0.92 if is_kept else 0.68,
                zorder=3,
            )
            ax.add_patch(room_box)

            # Room title centered at top of room
            ax.text(
                cx,
                ry + rh - 3.0,
                short_names[z_id],
                fontsize=9.3 if rw > 22 else 8.2,
                fontweight="bold",
                color="#0F172A",
                ha="center",
                va="center",
                zorder=5,
            )

            # Status pill badge centered right below room title
            badge_w = min(rw - 2.4, 20.0)
            badge_x = cx - badge_w / 2.0
            badge_y = ry + rh - 8.2
            badge_col = "#059669" if is_kept else "#64748B"
            badge_txt = f"★ KEEP #{rank}" if is_kept else f"PRUNE #{rank}"
            badge = mpatches.FancyBboxPatch(
                (badge_x, badge_y),
                badge_w,
                3.6,
                boxstyle="round,pad=0,rounding_size=0.8",
                facecolor=badge_col,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                zorder=5,
            )
            ax.add_patch(badge)
            ax.text(
                cx,
                badge_y + 1.8,
                badge_txt,
                fontsize=7.0 if rw > 22 else 6.4,
                fontweight="bold",
                color="#FFFFFF",
                ha="center",
                va="center",
                zorder=6,
            )

            # Central sensor node circle
            cy = ry + rh * 0.49
            node_circle = mpatches.Circle(
                (cx, cy),
                radius=4.1 if rw > 22 else 3.5,
                facecolor="#0F172A" if is_kept else "#475569",
                edgecolor="#FBBF24" if is_kept else "#E2E8F0",
                linewidth=2.2 if is_kept else 1.2,
                zorder=6,
            )
            ax.add_patch(node_circle)
            ax.text(
                cx,
                cy + 0.6,
                f"T{z_id}",
                fontsize=8.6,
                fontweight="bold",
                color="#FBBF24" if is_kept else "#FFFFFF",
                ha="center",
                va="center",
                zorder=7,
            )
            ax.text(
                cx,
                cy - 1.6,
                f"RH_{z_id}",
                fontsize=6.4,
                color="#E2E8F0",
                ha="center",
                va="center",
                zorder=7,
            )

            # SHAP attribution metrics block at bottom of room
            if rw > 24:
                metrics_str = (
                    f"TreeSHAP: {t_share:.1f}% (T={t_val:.1f}, RH={rh_val:.1f})\n"
                    f"LinearSHAP: {l_share:.1f}%"
                )
                f_sz = 7.0
            else:
                metrics_str = f"SHAP: {t_share:.1f}%\nT={t_val:.1f}|RH={rh_val:.1f}"
                f_sz = 6.2

            ax.text(
                cx,
                ry + 4.8,
                metrics_str,
                fontsize=f_sz,
                fontweight="bold" if is_kept else "normal",
                color="#0F172A",
                ha="center",
                va="center",
                linespacing=1.25,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#FFFFFF",
                    "edgecolor": border_col,
                    "alpha": 0.92,
                },
                zorder=6,
            )

        # Draw Central ZigBee Coordinator 'C' on Floor 1
        if floor_num == 1:
            coord_circle = mpatches.Circle(
                (47.5, 45.5),
                radius=3.8,
                facecolor="#1D4ED8",
                edgecolor="#FFFFFF",
                linewidth=2.0,
                zorder=8,
            )
            ax.add_patch(coord_circle)
            ax.text(47.5, 46.1, "C", fontsize=10.0, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=9)
            ax.text(47.5, 43.8, "Coord.", fontsize=5.8, color="#DBEAFE", ha="center", va="center", zorder=9)
            for target_id in (3, 2):
                mr = ROOM_METADATA[target_id]["rect"]
                tx, ty = mr[0] + mr[2] / 2, mr[1] + mr[3] * 0.49
                ax.plot([47.5, tx], [45.5, ty], color="#059669", linestyle=":", linewidth=1.8, zorder=4)

        ax.text(
            50.0,
            6.5,
            "Green Solid Border = Optimal Top-3 Kept Node (66.7% Saved)  |  Gray Dashed = Pruned Node",
            fontsize=7.6,
            fontweight="bold",
            color="#334155",
            ha="center",
            va="center",
            zorder=5,
        )

    # Top Left: Floor 1
    ax_f1 = fig.add_subplot(gs[0, 0])
    draw_floor_panel(
        ax_f1,
        floor_num=1,
        title="FLOOR 1 · GROUND LEVEL (4 ZigBee Nodes + Coordinator C)",
        subtitle=f"Kept: {kept_on_floor(1)}",
    )

    # Top Right: Floor 2
    ax_f2 = fig.add_subplot(gs[0, 1])
    draw_floor_panel(
        ax_f2,
        floor_num=2,
        title="FLOOR 2 · UPPER LEVEL + NORTH EXTERIOR (5 ZigBee Nodes)",
        subtitle=f"Kept: {kept_on_floor(2)}",
    )

    # Bottom Left: Pareto Table & Physical Equipment Rationale
    ax_tbl = fig.add_subplot(gs[1, 0])
    ax_tbl.set_xlim(0, 100)
    ax_tbl.set_ylim(0, 100)
    ax_tbl.axis("off")

    tbl_card = mpatches.FancyBboxPatch(
        (1.5, 3.0),
        97.0,
        94.0,
        boxstyle="round,pad=0,rounding_size=2.0",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=1.5,
    )
    ax_tbl.add_patch(tbl_card)
    ax_tbl.text(
        4.0,
        90.5,
        f"SOLVING SECTION 3.6: WHY TOP-3 ZONES CAPTURE {top3_info['env_r2_retained_pct']:.1f}% OF FULL-HOUSE R²",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        va="center",
    )

    summary_lines = [
        (
            f"{rank}. #{rank} {ROOM_METADATA[z_id]['name']} (T{z_id}/RH_{z_id} — "
            f"{float(zone_by_id[z_id]['TreeSHAP_Share_pct']):.1f}% TreeSHAP | "
            f"{float(zone_by_id[z_id]['LinearSHAP_Share_pct']):.1f}% LinearSHAP):",
            "   " + _zone_rationale(z_id, proxy_text),
            "#059669",
        )
        for rank, z_id in enumerate(top3_order, start=1)
    ] + [
        (
            "4. Why 6 Nodes Can Be Pruned (66.7% IoT Hardware Cost Reduction):",
            f"   HRV couples indoor temperatures (max indoor VIF {indoor_vif_max:.1f}, {indoor_vif_feat}). "
            f"Keeping only {top3_label.replace(' ', '')} retains\n"
            f"   {top3_info['env_r2_retained_pct']:.1f}% of R² ({top3_info['env_test_r2']:.4f} vs {pareto_list[-1]['env_test_r2']:.4f}) and "
            f"{top3_info['env_rmse_retained_pct']:.1f}% of RMSE efficiency ({top3_info['env_test_rmse']:.2f} vs {pareto_list[-1]['env_test_rmse']:.2f} Wh).",
            "#1E3A8A",
        ),
    ]
    y_cursor = 77.0
    for head_txt, sub_txt, col in summary_lines:
        ax_tbl.text(4.0, y_cursor, head_txt, fontsize=8.8, fontweight="bold", color=col, va="center")
        ax_tbl.text(4.0, y_cursor - 7.0, sub_txt, fontsize=8.0, color="#334155", va="center", linespacing=1.28)
        y_cursor -= 20.0

    # Bottom Right: Cumulative Pareto Bar & Line Chart (k = 1..9)
    ax_par = fig.add_subplot(gs[1, 1])
    ax_par.set_facecolor("#FFFFFF")
    ks = [int(p["k"]) for p in pareto_list]
    r2_ret = [float(p["env_r2_retained_pct"]) for p in pareto_list]
    rmse_ret = [float(p["env_rmse_retained_pct"]) for p in pareto_list]
    hw_save = [float(p["hardware_saved_pct"]) for p in pareto_list]

    ax_par2 = ax_par.twinx()
    bar_colors = ["#059669" if k == 3 else "#CBD5E1" for k in ks]
    ax_par2.bar(ks, hw_save, width=0.52, color=bar_colors, alpha=0.45, edgecolor="#475569", label="Hardware Cost Saved (%)")

    ax_par.plot(ks, rmse_ret, marker="o", linewidth=2.4, color="#1D4ED8", label="RMSE Efficiency Retained (%)")
    ax_par.plot(ks, r2_ret, marker="s", linewidth=2.4, color="#059669", label="Test $R^2$ Retained (%)")
    ax_par.axvline(3, color="#D97706", linestyle="--", linewidth=2.0)

    ax_par.annotate(
        f"Optimal k = 3 ({top3_label})\n• 66.7% Hardware Saved\n• {top3_info['env_r2_retained_pct']:.1f}% R² Retained\n• {top3_info['env_rmse_retained_pct']:.1f}% RMSE Efficiency",
        xy=(3, top3_info["env_r2_retained_pct"]),
        xytext=(4.1, 78.0),
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.8},
        fontsize=8.4,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFFBEB", "edgecolor": "#D97706"},
    )

    ax_par.set_xticks(ks)
    ax_par.set_xticklabels([f"k={k}\n(-{int(round(s))}%)" for k, s in zip(ks, hw_save)], fontsize=8.0)
    ax_par.set_ylim(72, 103)
    ax_par2.set_ylim(0, 105)
    ax_par2.grid(False)
    ax_par.set_xlabel("Active ZigBee Sensor Budget k (and % Hardware Saved)", fontsize=9.0, fontweight="bold")
    ax_par.set_ylabel("Accuracy Retained vs. 9-Node House (%)", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_par2.set_ylabel("Hardware Cost Saved (%)", fontsize=9.0, fontweight="bold", color="#059669")
    ax_par.set_title("Pareto Frontier: Accuracy Retention vs. Sensor Pruning (k = 1..9)", fontsize=10.5, fontweight="bold")

    h1, l1 = ax_par.get_legend_handles_labels()
    h2, l2 = ax_par2.get_legend_handles_labels()
    ax_par.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0, frameon=True)

    # Shared colorbar at top right
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.45, 0.012, 0.42])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Room TreeSHAP Share (%)", fontsize=9.0, fontweight="bold")

    fig.suptitle(
        "2D Two-Floor Spatial SHAP Sensor Heatmap & Optimal IoT Pruning Blueprint (280 m² Low-Energy House, Belgium)",
        y=0.985,
        fontsize=14.2,
        fontweight="bold",
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 0.91, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved 2D Floor-Plan SHAP Heatmap to {out_path}")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV output table into a list of string dictionaries."""
    import csv

    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _find_lit_row(
    rows: list[dict[str, str]],
    experiment: str,
    model: str,
    split: str,
    feature_set: str | None = None,
) -> dict[str, str]:
    """Return the single literature-results row matching the given keys (fail loudly otherwise)."""
    hits = [
        r
        for r in rows
        if r["Experiment"] == experiment
        and r["Model"] == model
        and r["Split"] == split
        and (feature_set is None or r["Feature_Set"] == feature_set)
    ]
    if len(hits) != 1:
        raise KeyError(f"Expected 1 row for {experiment}/{model}/{split}/{feature_set}, found {len(hits)}")
    return hits[0]


def generate_interactive_3d_digital_twin_html(
    lit_data: dict[str, Any],
    tourn_data: dict[str, Any],
    out_path: Path,
) -> None:
    """Create presentation/interactive_3d_house_digital_twin.html (6-view presentation deck)."""
    import csv

    exp4 = lit_data["experiment_4_shap_sensor_placement"]
    zones_list = exp4["zone_ranking"]
    pareto_list = exp4["pareto_sweep"]
    local_exp = exp4["local_explanations"]
    pw = tourn_data["composite_selection_winners"]["overall_peak_accuracy_winner"]
    mw = tourn_data["composite_selection_winners"]["best_baseload_mae_winner"]

    with (SUMMARIES_DIR / "eda_summary.json").open("r", encoding="utf-8") as f:
        eda_data = json.load(f)
    with (SUMMARIES_DIR / "outliers_vif_summary.json").open("r", encoding="utf-8") as f:
        vif_data = json.load(f)

    pipelines_24 = []
    with (TABLES_DIR / "focused_24_pipeline_leaderboard.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pipelines_24.append(
                {
                    "rank": int(row["Rank"]),
                    "code": row["Pipeline_Code"],
                    "id": row["Pipeline_ID"],
                    "matrix_row": row["Matrix_Row"],
                    "cell_tag": row["Cell_Tag"],
                    "feature_space": row["Feature_Space"],
                    "scaler": row["Scaler"],
                    "target": row["Target_Transform"],
                    "model": row["Model"],
                    "family": row["Model_Family"],
                    "dim": int(row["Feature_Dim"]),
                    "active": int(row["Active_Features"]),
                    "rmse": round(float(row["Test_RMSE"]), 2),
                    "mae": round(float(row["Test_MAE"]), 2),
                    "mape": round(float(row["Test_MAPE_pct"]), 2),
                    "r2": round(float(row["Test_R2"]), 4),
                    "adj_r2": round(float(row["Test_Adjusted_R2"]), 4),
                    "log_r2": round(float(row["Test_Log1p_R2"]), 4),
                    "train_r2": round(float(row["Train_R2"]), 4),
                    "gap": round(float(row["Overfitting_Gap"]), 4),
                    "qq_r2": round(float(row["Resid_QQ_R2"]), 4),
                    "rv_zero": row["rv1_rv2_Zeroed"] == "True",
                    "xai": row["Interpretability_Preserved"] == "True",
                    "time_s": round(float(row["Execution_Time_Sec"]), 3),
                }
            )

    kfold_cv_list = []
    with (TABLES_DIR / "kfold_cv_results.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kfold_cv_list.append(
                {
                    "code": row["Pipeline_Code"],
                    "feature_space": row["Feature_Space"],
                    "scaler": row["Scaler"],
                    "target": row["Target_Transform"],
                    "model": row["Model"],
                    "rmse_mean": round(float(row["CV5_RMSE_Mean"]), 2),
                    "rmse_sd": round(float(row["CV5_RMSE_SD"]), 2),
                    "mae_mean": round(float(row["CV5_MAE_Mean"]), 2),
                    "mae_sd": round(float(row["CV5_MAE_SD"]), 2),
                    "r2_mean": round(float(row["CV5_R2_Mean"]), 4),
                    "r2_sd": round(float(row["CV5_R2_SD"]), 4),
                }
            )

    zone_by_id = {int(z["Zone_ID"]): z for z in zones_list}

    rooms_payload = []
    coords_3d = {
        3: {"x": -2.2, "z": -1.7, "w": 3.8, "d": 3.0, "h": 1.35},
        2: {"x": 2.1, "z": -1.7, "w": 4.2, "d": 3.0, "h": 1.35},
        1: {"x": -2.2, "z": 1.7, "w": 3.8, "d": 3.0, "h": 1.35},
        4: {"x": 2.1, "z": 1.7, "w": 4.2, "d": 3.0, "h": 1.35},
        6: {"x": -4.6, "z": 0.0, "w": 1.1, "d": 4.6, "h": 1.35},
        9: {"x": -1.4, "z": -1.7, "w": 3.2, "d": 3.0, "h": 1.35},
        7: {"x": 2.3, "z": -1.7, "w": 3.4, "d": 3.0, "h": 1.35},
        5: {"x": -1.4, "z": 1.7, "w": 3.2, "d": 3.0, "h": 1.35},
        8: {"x": 2.3, "z": 1.7, "w": 3.4, "d": 3.0, "h": 1.35},
    }

    for z_id, meta in ROOM_METADATA.items():
        z_stat = zone_by_id[z_id]
        c3 = coords_3d[z_id]
        rooms_payload.append(
            {
                "id": z_id,
                "code": meta["code"],
                "name": meta["name"],
                "floor": meta["floor"],
                "exterior": bool(meta.get("exterior", False)),
                "appliances": meta["appliances"],
                "rank": int(z_stat["Rank_TreeSHAP"]),
                "tree_shap_total": round(float(z_stat["TreeSHAP_Total"]), 3),
                "tree_shap_share": round(float(z_stat["TreeSHAP_Share_pct"]), 2),
                "tree_shap_t": round(float(z_stat["TreeSHAP_T"]), 2),
                "tree_shap_rh": round(float(z_stat["TreeSHAP_RH"]), 2),
                "linear_shap_share": round(float(z_stat["LinearSHAP_Share_pct"]), 2),
                "x": c3["x"],
                "z": c3["z"],
                "w": c3["w"],
                "d": c3["d"],
                "h": c3["h"],
            }
        )

    phase1_payload = {
        "dist": eda_data["distribution_diagnostics"],
        "hourly": [
            {
                "hour": int(h["hour"]),
                "mean": round(float(h["mean"]), 2),
                "median": round(float(h["median"]), 1),
                "ci95": round(float(h["ci95"]), 2),
                "surges": int(
                    vif_data["target_surge_detection"]["statistical_benchmarks"]["iqr_outliers"][
                        "hourly_distribution"
                    ].get(f"{int(h['hour']):02d}", 0)
                ),
            }
            for h in eda_data["temporal_diagnostics"]["hourly_table"]
        ],
        "vif_top10": [
            {
                "feature": v["Feature"],
                "vif_c": round(float(v["VIF_Centered"]), 2),
                "vif_u": round(float(v["VIF_Uncentered"]), 1),
            }
            for v in vif_data["multicollinearity_vif"]["top_10_highest_vif_centered"]
        ],
        "corr_pairs": [
            {
                "pair": f"{p['feature_a']} — {p['feature_b']}",
                "r": round(float(p["pearson_r"]), 4),
            }
            for p in eda_data["correlation_diagnostics"]["top_overall_feature_pairs"][:8]
        ],
    }

    # ------------------------------------------------------------------
    # Phase 3 (RQ1-RQ3) payload: every number is read from the committed
    # output tables so the deck cannot drift from the CSV/JSON results.
    # ------------------------------------------------------------------
    lit_rows = _read_csv_rows(TABLES_DIR / "literature_experiment_results.csv")
    board_rows = {r["Pipeline_Code"]: r for r in _read_csv_rows(TABLES_DIR / "focused_24_pipeline_leaderboard.csv")}

    def lit(experiment: str, model: str, split: str, feature_set: str | None = None) -> dict[str, str]:
        return _find_lit_row(lit_rows, experiment, model, split, feature_set)

    def fnum(row: dict[str, str], col: str, nd: int) -> float:
        return round(float(row[col]), nd)

    exp1_models = lit_data["experiment_1_linear_fix"]["models"]
    ols_paper = exp1_models["OLS_Paper_Raw"]
    lasso_exp1 = exp1_models.get("LassoCV_Engineered_Log1p", {})

    rq1_models = [
        {
            "name": "2017 Paper OLS (Raw Wh)",
            "code": "Exp1 OLS_Paper_Raw",
            "target": "Raw_Wh",
            "active": int(ols_paper["active_features"]),
            "total": int(ols_paper["total_features"]),
            "wh_r2": round(float(ols_paper["wh_direct_test"]["R2"]), 4),
            "log_r2": None,
            "rmse": round(float(ols_paper["wh_direct_test"]["RMSE"]), 2),
            "mae": round(float(ols_paper["wh_direct_test"]["MAE"]), 2),
            "qq_r2": round(float(ols_paper["residual_normality"]["qq_r2"]), 4),
            "rv1": round(float(ols_paper["coef_rv1"]), 4),
            "rv2": round(float(ols_paper["coef_rv2"]), 4),
        }
    ]
    rq1_names = {
        "P09": "Engineered OLS (Raw Wh)",
        "P10": "Engineered LassoCV (Raw Wh)",
        "P13": "Engineered OLS (Log1p Wh)",
        "P14": "Engineered LassoCV (Log1p Wh)",
    }
    for code, name in rq1_names.items():
        r = board_rows[code]
        is_log = r["Target_Transform"] == "Log1p_Wh"
        rq1_models.append(
            {
                "name": name,
                "code": code,
                "target": r["Target_Transform"],
                "active": int(r["Active_Features"]),
                "total": int(r["Feature_Dim"]),
                "wh_r2": fnum(r, "Test_R2", 4),
                # Log1p-scale R^2 is only meaningful for models fitted on the Log1p target.
                "log_r2": fnum(r, "Test_Log1p_R2", 4) if is_log else None,
                "rmse": fnum(r, "Test_RMSE", 2),
                "mae": fnum(r, "Test_MAE", 2),
                "qq_r2": fnum(r, "Resid_QQ_R2", 4),
                "rv1": round(abs(float(r["Coef_rv1"])), 4),
                "rv2": round(abs(float(r["Coef_rv2"])), 4),
            }
        )
    paper_ols = lit("Paper_Baseline", "Paper_LM_OLS", "Random_75_25_Paper")
    rq1_meta = {
        "paper_ols_r2": fnum(paper_ols, "Test_R2", 2),
        "paper_ols_mae": fnum(paper_ols, "Test_MAE", 2),
        "p13_mae": fnum(board_rows["P13"], "Test_MAE", 2),
        "p14_mae": fnum(board_rows["P14"], "Test_MAE", 2),
        "exp1_lasso_rv1": round(float(lasso_exp1.get("coef_rv1", float("nan"))), 4),
    }

    leak = lit_data["experiment_2_overfitting_and_leakage"]
    ac = leak["autocorrelations"]
    ac_labels = [
        ("Press_mm_hg", "Press_mm_hg (Airport Hourly Interp.)"),
        ("T_out", "T_out (Airport Hourly Interp.)"),
        ("T1", "T1 (Kitchen ZigBee Node)"),
        ("T2", "T2 (Living Room ZigBee Node)"),
        ("RH_out", "RH_out (Airport Hourly Interp.)"),
        ("Appliances", "Appliances (Target Wh)"),
    ]
    split_specs = [
        (
            "Unregularized GBM, paper-style (XGBoost, 1,500 trees, d=5)",
            ("Exp2_Overfit_Leakage", "GBM_Unregularized_PaperStyle", None),
        ),
        ("Regularized XGBoost (Raw Wh)", ("Exp2_Overfit_Leakage", "XGBoost_Regularized_Raw", None)),
        ("Regularized LightGBM (Log1p fit, Wh metrics)", ("Exp2_Overfit_Leakage", "LightGBM_Regularized_Log1p", None)),
        (
            "LassoCV (Log1p fit, Wh metrics, Exp3 S1)",
            ("Exp3_Ablation", "LassoCV_Log1p_Wh", "Subset1_Full_With_Lights"),
        ),
    ]
    split_comparison = []
    for label, (exp_name, model_name, fset) in split_specs:
        rr = lit(exp_name, model_name, "Random_75_25", fset)
        rc = lit(exp_name, model_name, "Chronological_75_25", fset)
        split_comparison.append(
            {
                "model": label,
                "rand_train_r2": fnum(rr, "Train_R2", 4),
                "rand_test_r2": fnum(rr, "Test_R2", 4),
                "rand_rmse": fnum(rr, "Test_RMSE", 2),
                "chrono_test_r2": fnum(rc, "Test_R2", 4),
                "chrono_rmse": fnum(rc, "Test_RMSE", 2),
            }
        )
    paper_gbm_full = lit("Paper_Baseline", "Paper_GBM_Full", "Random_75_25_Paper")

    ablation_specs = [
        ("S1 · Full Feature Set (With lights)", "9 ZigBee Rooms + Airport Weather + Time + lights",
         "Subset1_Full_With_Lights", "Paper_GBM_Full"),
        ("S2 · No 'lights' Sub-Meter", "9 ZigBee Rooms + Airport Weather + Time (No lights)",
         "Subset2_No_Lights", "Paper_GBM_NoLights"),
        ("S3 · Indoor ZigBee WSN + Time Only", "9 ZigBee Rooms + Cyclical Time (No Weather, No lights)",
         "Subset3_WSN_Time_Only", "Paper_GBM_WSN_Only"),
        ("S4 · Airport Weather + Time Only", "Chievres Weather + Cyclical Time (No Indoor WSN)",
         "Subset4_Weather_Time_Only", "Paper_GBM_Weather_Time_Only"),
    ]
    rq3_ablation = []
    for subset_label, features_label, fset, paper_model in ablation_specs:
        xg = lit("Exp3_Ablation", "XGBoost_Regularized", "Random_75_25", fset)
        xg_c = lit("Exp3_Ablation", "XGBoost_Regularized", "Chronological_75_25", fset)
        pg = lit("Paper_Baseline", paper_model, "Random_75_25_Paper")
        la_log = lit("Exp3_Ablation", "LassoCV_Log1p", "Random_75_25", fset)
        la_wh = lit("Exp3_Ablation", "LassoCV_Log1p_Wh", "Random_75_25", fset)
        rq3_ablation.append(
            {
                "subset": subset_label,
                "features": features_label,
                "xgb_r2": fnum(xg, "Test_R2", 4),
                "xgb_rmse": fnum(xg, "Test_RMSE", 2),
                "xgb_mae": fnum(xg, "Test_MAE", 2),
                "xgb_chrono_r2": fnum(xg_c, "Test_R2", 4),
                "paper_gbm_r2": fnum(pg, "Test_R2", 2),
                "paper_gbm_rmse": fnum(pg, "Test_RMSE", 2),
                "lasso_log_r2": fnum(la_log, "Test_R2", 4),
                "lasso_wh_r2": fnum(la_wh, "Test_R2", 4),
                "lasso_mae": fnum(la_wh, "Test_MAE", 2),
            }
        )

    phase3_payload = {
        "rq1_models": rq1_models,
        "rq1_meta": rq1_meta,
        "rq2_leakage": {
            "autocorr": [
                {
                    "feature": label,
                    "lag1": round(float(ac[key]["lag1_10min"]), 5),
                    "lag6": round(float(ac[key]["lag6_1hr"]), 5),
                }
                for key, label in ac_labels
            ],
            "neighbor_pct": round(float(leak["random_split_neighbor_leakage"]["pct_with_10min_neighbor_in_train"]), 2),
            "date_lookup_r2_random": round(float(leak["date_lookup_from_weather_nsm"]["press_weather_nsm_random_test_r2"]), 4),
            "date_lookup_r2_chrono": round(float(leak["date_lookup_from_weather_nsm"]["press_weather_nsm_chrono_test_r2"]), 2),
            "paper_gbm_trees": 10900,
            "paper_gbm_train_r2": fnum(paper_gbm_full, "Train_R2", 2),
            "paper_gbm_test_r2": fnum(paper_gbm_full, "Test_R2", 2),
            "split_comparison": split_comparison,
        },
        "rq3_ablation": rq3_ablation,
    }

    # ---- values interpolated into the static HTML text below ----
    with (SUMMARIES_DIR / "audit_summary.json").open("r", encoding="utf-8") as f:
        audit_data = json.load(f)
    file_mb = float(audit_data["file_size_bytes"]) / 1e6
    tgt_stats = audit_data["target_statistics"]["Appliances_raw_Wh"]
    tgt_min, tgt_max = float(tgt_stats["min"]), float(tgt_stats["max"])
    top3_info = exp4["top3_env_summary"]
    tree_top3 = _tree_top3_ids(zones_list)
    lin_top3 = _linear_top3_ids(zones_list)
    tree_top3_txt = ", ".join(f"T{z}" for z in tree_top3)
    lin_top3_txt = ", ".join(f"T{z}" for z in lin_top3)
    proxy_text = _t8_proxy_text()
    if tree_top3 == lin_top3:
        shap_agree_txt = f"TreeSHAP &amp; LinearSHAP Top-3 agree ({tree_top3_txt})"
    else:
        n_same = sum(a == b for a, b in zip(tree_top3, lin_top3))
        shap_agree_txt = (
            f"TreeSHAP Top-3 ({tree_top3_txt}); LinearSHAP Top-3 ({lin_top3_txt}) "
            f"matches on {n_same} of 3 ranks"
        )
    chrono_lasso_wh = lit("Exp3_Ablation", "LassoCV_Log1p_Wh", "Chronological_75_25", "Subset2_No_Lights")
    chrono_lasso_log = lit("Exp3_Ablation", "LassoCV_Log1p", "Chronological_75_25", "Subset2_No_Lights")
    chrono_lgbm = lit("Exp2_Overfit_Leakage", "LightGBM_Regularized_Log1p", "Chronological_75_25")
    # Headline numbers for the static scorecard, summary and selector text
    kcv = {r["code"]: r for r in kfold_cv_list}
    p12_row, p16_row = board_rows["P12"], board_rows["P16"]
    p12_rmse = float(p12_row["Test_RMSE"])
    p12_r2 = float(p12_row["Test_R2"])
    p16_mae = float(p16_row["Test_MAE"])
    peak_adj_r2 = max(p["adj_r2"] for p in pipelines_24)
    pca9_adj_r2_drop = float(
        tourn_data["composite_selection_winners"]["negative_interactions"]["pca9_penalty_on_xgboost"]["adj_r2_drop"]
    )
    paper_gbm_rmse = float(paper_gbm_full["Test_RMSE"])
    paper_gbm_mae = float(paper_gbm_full["Test_MAE"])
    rmse_vs_paper = p12_rmse - paper_gbm_rmse
    mae_vs_paper = p16_mae - paper_gbm_mae
    mae_vs_paper_pct = 100.0 * mae_vs_paper / paper_gbm_mae
    lookup = leak["date_lookup_from_weather_nsm"]
    lookup_r2_rand = float(lookup["press_weather_nsm_random_test_r2"])
    lookup_r2_chrono = float(lookup["press_weather_nsm_chrono_test_r2"])
    level_txt ={1: "Level 01 (Ground)", 2: "Level 02 (Upper)"}
    lin_rank = {
        int(q["Zone_ID"]): i
        for i, q in enumerate(sorted(zones_list, key=lambda q: -float(q["LinearSHAP_Share_pct"])), start=1)
    }
    deploy_cards = []
    for rank, z_id in enumerate(tree_top3, start=1):
        z = zone_by_id[z_id]
        meta = ROOM_METADATA[z_id]
        deploy_cards.append(
            f"""
          <div style="padding:16px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:11px; color:#0f766e; font-weight:700;">NODE #{rank} · {float(z["TreeSHAP_Share_pct"]):.2f}% TreeSHAP</div>
            <div style="font-size:15px; font-weight:600; margin-top:4px;">{meta["code"]} · {meta["name"]}</div>
            <div class="mono" style="font-size:11px; color:var(--ink-secondary); margin-top:2px;">{"Exterior" if meta.get("exterior") else level_txt[meta["floor"]]} · LinearSHAP {float(z["LinearSHAP_Share_pct"]):.2f}% (rank #{lin_rank[z_id]})</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:8px;">
              {_zone_rationale(z_id, proxy_text).replace("&", "&amp;")}
            </div>
          </div>"""
        )
    deploy_cards_html = "\n".join(deploy_cards)

    payload_json = json.dumps(
        {
            "phase1": phase1_payload,
            "pipelines": pipelines_24,
            "kfold_cv": kfold_cv_list,
            "phase3": phase3_payload,
            "rooms": rooms_payload,
            "pareto": pareto_list,
            "local_explanations": local_exp,
            "peak_winner": pw,
            "mae_winner": mw,
        }
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Residential IoT Energy Research — Interactive Presentation Deck</title>
<style>
  :root {{
    --bg: #f6f6f4;
    --surface: #ffffff;
    --surface-muted: #f1f1ee;
    --border: #e6e6e2;
    --border-strong: #d4d4ce;
    --ink: #111110;
    --ink-secondary: #575753;
    --ink-muted: #8c8c85;
    --accent: #0d9488;
    --accent-dark: #0f766e;
    --accent-soft: rgba(13, 148, 136, 0.08);
    --mono: 'JetBrains Mono', 'SF Mono', 'Consolas', monospace;
    --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    height: 100vh;
    width: 100vw;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}

  /* Headerless Full-Height Presentation Grid */
  main {{
    display: grid;
    grid-template-columns: 310px 1fr 350px;
    height: 100vh;
    width: 100vw;
    overflow: hidden;
  }}

  .panel {{
    background: var(--surface);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow-y: auto;
    padding: 20px 18px;
    gap: 18px;
  }}
  .panel.left {{ border-right: 1px solid var(--border); }}
  .panel.right {{ border-left: 1px solid var(--border); }}

  /* 6-View Deck Switcher at Top of Left Sidebar */
  .deck-nav {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
    padding: 4px;
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .deck-tab {{
    appearance: none;
    border: none;
    background: transparent;
    color: var(--ink-secondary);
    font-family: var(--sans);
    font-size: 11.5px;
    font-weight: 500;
    padding: 7px 8px;
    border-radius: 5px;
    cursor: pointer;
    text-align: left;
    display: flex;
    align-items: center;
    gap: 6px;
    transition: all 0.12s ease;
  }}
  .deck-tab:hover {{ color: var(--ink); }}
  .deck-tab.active {{
    background: var(--surface);
    color: var(--ink);
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
  }}
  .deck-num {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--ink-muted);
  }}
  .deck-tab.active .deck-num {{ color: var(--accent-dark); font-weight: 700; }}

  .section {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .section + .section {{
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }}
  .section-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .section-title {{
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-muted);
  }}
  .section-meta {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-secondary);
  }}

  /* Analysis Layer Buttons */
  .layer-list {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .layer-btn {{
    appearance: none;
    width: 100%;
    text-align: left;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 11px;
    cursor: pointer;
    transition: all 0.12s ease;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .layer-btn:hover {{
    border-color: var(--border-strong);
    background: var(--surface-muted);
  }}
  .layer-btn.active {{
    background: var(--ink);
    border-color: var(--ink);
    color: var(--surface);
  }}
  .layer-name {{ font-size: 12px; font-weight: 500; }}
  .layer-sub {{
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--ink-muted);
  }}
  .layer-btn.active .layer-sub {{ color: rgba(255, 255, 255, 0.7); }}

  /* Minimal Sliders */
  .slider-block {{ display: flex; flex-direction: column; gap: 6px; }}
  .slider-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12px;
    color: var(--ink-secondary);
  }}
  .slider-row strong {{
    font-family: var(--mono);
    font-weight: 600;
    color: var(--ink);
  }}
  input[type=range] {{
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    outline: none;
    cursor: pointer;
  }}
  input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--ink);
    border: 2px solid var(--surface);
    box-shadow: 0 1px 3px rgba(0,0,0,0.25);
    cursor: pointer;
  }}

  /* KPI 2x2 Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
  }}
  .kpi-box {{
    padding: 10px 11px;
    border-radius: 7px;
    background: var(--surface-muted);
    border: 1px solid var(--border);
  }}
  .kpi-label {{
    font-size: 10px;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-family: var(--mono);
    font-size: 17px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.03em;
    margin-top: 2px;
  }}
  .kpi-val.teal {{ color: var(--accent-dark); }}

  .curve-card {{
    padding: 10px 11px 7px 11px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
  }}
  .curve-head {{
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    color: var(--ink-muted);
    margin-bottom: 5px;
  }}

  /* Center Stage */
  .stage {{
    position: relative;
    background: radial-gradient(circle at 50% 45%, #ffffff 0%, #f2f2ee 100%);
    height: 100vh;
    width: 100%;
    overflow: hidden;
    user-select: none;
    display: flex;
    flex-direction: column;
  }}
  #twinCanvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  #twinCanvas:active {{ cursor: grabbing; }}

  .board-stage {{
    width: 100%;
    height: 100%;
    padding: 28px 32px;
    overflow-y: auto;
    display: none;
    flex-direction: column;
    justify-content: center;
    gap: 20px;
  }}

  .stage-caption {{
    position: absolute;
    bottom: 18px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 7px 16px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--ink-secondary);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    pointer-events: none;
    white-space: nowrap;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
  }}

  /* Right Panel Specifications */
  .spec-card {{ display: flex; flex-direction: column; gap: 12px; }}
  .zone-header {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
  }}
  .zone-title {{
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .zone-sub {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-muted);
    margin-top: 2px;
  }}
  .state-badge {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 4px;
    letter-spacing: 0.03em;
  }}
  .state-badge.keep {{ background: var(--ink); color: var(--surface); }}
  .state-badge.prune {{
    background: var(--surface-muted);
    color: var(--ink-muted);
    border: 1px solid var(--border);
  }}

  .attr-bars {{
    display: flex;
    flex-direction: column;
    gap: 9px;
    padding: 11px;
    border-radius: 7px;
    background: var(--surface-muted);
    border: 1px solid var(--border);
  }}
  .attr-row {{ display: flex; flex-direction: column; gap: 4px; }}
  .attr-lbl {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--ink-secondary);
  }}
  .attr-track {{
    width: 100%;
    height: 5px;
    background: var(--border);
    border-radius: 3px;
    overflow: hidden;
  }}
  .attr-fill {{
    height: 100%;
    background: var(--accent-dark);
    border-radius: 3px;
    transition: width 0.2s ease;
  }}

  .appliance-chips {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .chip {{
    font-size: 11px;
    color: var(--ink-secondary);
    background: var(--surface-muted);
    border: 1px solid var(--border);
    padding: 2.5px 7px;
    border-radius: 4px;
  }}

  .rank-list {{ display: flex; flex-direction: column; gap: 3px; }}
  .rank-item {{
    display: grid;
    grid-template-columns: 24px 1fr 52px 50px;
    align-items: center;
    gap: 8px;
    padding: 7px 9px;
    border-radius: 6px;
    cursor: pointer;
    border: 1px solid transparent;
    transition: all 0.1s ease;
  }}
  .rank-item:hover {{ background: var(--surface-muted); }}
  .rank-item.selected {{
    background: var(--accent-soft);
    border-color: rgba(13, 148, 136, 0.28);
  }}
  .mini-bar {{
    width: 100%;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    overflow: hidden;
  }}
  .mini-fill {{ height: 100%; border-radius: 2px; }}

  /* View 2: 6x4 Pipeline Matrix Board */
  .matrix-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02);
  }}
  .matrix-grid {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px;
  }}
  .matrix-grid th {{
    font-size: 11px;
    font-weight: 600;
    color: var(--ink-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 6px 8px;
    text-align: center;
  }}
  .matrix-grid th.row-hdr {{
    text-align: left;
    width: 185px;
    font-family: var(--mono);
    font-size: 11px;
    text-transform: none;
    color: var(--ink);
  }}
  .p-cell {{
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px 11px;
    cursor: pointer;
    transition: all 0.12s ease;
    position: relative;
    background: var(--surface);
  }}
  .p-cell:hover {{
    border-color: var(--ink);
    transform: translateY(-1px);
  }}
  .p-cell.selected {{
    outline: 2px solid var(--ink);
    outline-offset: -1px;
  }}
  .p-cell.spotlight {{
    box-shadow: 0 0 0 2px var(--accent-dark);
  }}
  .p-code {{
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .p-val {{
    font-family: var(--mono);
    font-size: 16px;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin-top: 3px;
  }}
  .p-sub {{
    font-family: var(--mono);
    font-size: 10px;
    opacity: 0.75;
    margin-top: 2px;
  }}

  /* View 1 & View 3 Visual Cards */
  .chart-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .chart-title {{
    font-size: 15px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  .chart-sub {{
    font-size: 12px;
    color: var(--ink-secondary);
    margin-top: 2px;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 185px 1fr 90px;
    align-items: center;
    gap: 12px;
    padding: 6px 8px;
    border-radius: 6px;
    cursor: pointer;
  }}
  .bar-row:hover {{ background: var(--surface-muted); }}
  .bar-row.selected {{ background: var(--accent-soft); }}
</style>
</head>
<body>

<main>
  <!-- LEFT SIDEBAR: 6-VIEW DECK SWITCHER + DYNAMIC CONTROLS -->
  <aside class="panel left">
    <div class="section">
      <div class="section-head">
        <span class="section-title">Presentation Flow</span>
      </div>
      <div class="deck-nav">
        <button class="deck-tab active" id="tab-p0" onclick="switchView('p0')">
          <span class="deck-num">01</span><span>Overview</span>
        </button>
        <button class="deck-tab" id="tab-p1" onclick="switchView('p1')">
          <span class="deck-num">02</span><span>Data &amp; Physics</span>
        </button>
        <button class="deck-tab" id="tab-p2" onclick="switchView('p2')">
          <span class="deck-num">03</span><span>24-Pipelines</span>
        </button>
        <button class="deck-tab" id="tab-p3" onclick="switchView('p3')">
          <span class="deck-num">04</span><span>Critique RQ1–3</span>
        </button>
        <button class="deck-tab" id="tab-p4" onclick="switchView('p4')">
          <span class="deck-num">05</span><span>3D House RQ4</span>
        </button>
        <button class="deck-tab" id="tab-p5" onclick="switchView('p5')">
          <span class="deck-num">06</span><span>Final Results</span>
        </button>
      </div>
    </div>

    <div id="left-dynamic-controls" style="display:flex; flex-direction:column; gap:18px;"></div>
  </aside>

  <!-- CENTER STAGE: 3D CANVAS OR INTERACTIVE RESEARCH BOARD -->
  <section class="stage">
    <!-- View 5 (p4): 3D Architectural Canvas -->
    <div id="stage-3d" style="width:100%; height:100%; position:relative; display:none;">
      <canvas id="twinCanvas"></canvas>
      <div class="stage-caption">
        <span><i class="dot" style="background:#0d9488;"></i>Active Sensor Node</span>
        <span><i class="dot" style="background:#d4d4ce;"></i>Pruned Node</span>
        <span><i class="dot" style="background:#111110;"></i>Coordinator Hub C</span>
      </div>
    </div>

    <!-- Views 01, 02, 03, 04, 06: Interactive Presentation Boards -->
    <div id="stage-board" class="board-stage"></div>
  </section>

  <!-- RIGHT SIDEBAR: DYNAMIC SPECIFICATION & LEADERBOARD -->
  <aside class="panel right" id="right-dynamic-panel"></aside>
</main>

<script>
const DATA = {payload_json};

const VIEW_ORDER = ['p0', 'p1', 'p2', 'p3', 'p4', 'p5'];
let currentView = 'p0';

// View 0 (Overview) state
let p0Layer = 'problem';

// View 1 (Data & Physics) state
let p1Layer = 'diurnal';
let selectedHour = 18;
let selectedVifIdx = 0;

// View 2 (24-Pipelines) state
let p2Metric = 'adj_r2';
let p2Rule = 'rule1';
let selectedPipelineCode = 'P12';

// View 3 (Critique RQ1-3) state
let p3Layer = 'rq1';
let selectedRqIdx = 0;

// View 4 (3D House RQ4) state
let activeK = 3;
let scenario = 'optimal3';
const floorExplode = 1.75;
let selectedRoomId = 3;

// View 5 (Final Results) state
let p5Layer = 'scorecard';

// 3D Camera state
let yaw = -0.66;
let pitch = 0.54;
let zoom = 48.0;
let isDragging = false;
let lastX = 0, lastY = 0;

const canvas = document.getElementById('twinCanvas');
const ctx = canvas.getContext('2d');

function resizeCanvas() {{
  if (currentView !== 'p4') return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener('resize', resizeCanvas);

window.addEventListener('keydown', (e) => {{
  if (e.key === '1') switchView('p0');
  else if (e.key === '2') switchView('p1');
  else if (e.key === '3') switchView('p2');
  else if (e.key === '4') switchView('p3');
  else if (e.key === '5') switchView('p4');
  else if (e.key === '6') switchView('p5');
  else if (e.key === 'ArrowRight') {{
    const idx = VIEW_ORDER.indexOf(currentView);
    if (idx < VIEW_ORDER.length - 1) switchView(VIEW_ORDER[idx + 1]);
  }} else if (e.key === 'ArrowLeft') {{
    const idx = VIEW_ORDER.indexOf(currentView);
    if (idx > 0) switchView(VIEW_ORDER[idx - 1]);
  }}
}});

canvas.addEventListener('mousedown', (e) => {{
  isDragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
}});
window.addEventListener('mouseup', () => {{ isDragging = false; }});
window.addEventListener('mousemove', (e) => {{
  if (!isDragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  yaw += dx * 0.0075;
  pitch = Math.max(0.12, Math.min(1.38, pitch + dy * 0.0065));
  lastX = e.clientX;
  lastY = e.clientY;
}});
canvas.addEventListener('wheel', (e) => {{
  e.preventDefault();
  zoom = Math.max(30.0, Math.min(72.0, zoom - e.deltaY * 0.03));
}}, {{ passive: false }});

function switchView(v) {{
  currentView = v;
  VIEW_ORDER.forEach((id) => {{
    document.getElementById('tab-' + id).classList.toggle('active', id === v);
  }});
  const s3d = document.getElementById('stage-3d');
  const sBoard = document.getElementById('stage-board');
  if (v === 'p4') {{
    s3d.style.display = 'block';
    sBoard.style.display = 'none';
    resizeCanvas();
    renderView4();
  }} else {{
    s3d.style.display = 'none';
    sBoard.style.display = 'flex';
    if (v === 'p0') renderView0();
    else if (v === 'p1') renderView1();
    else if (v === 'p2') renderView2();
    else if (v === 'p3') renderView3();
    else if (v === 'p5') renderView5();
  }}
}}

/* ==========================================================================
   VIEW 0 (SLIDE 01): PROJECT OVERVIEW — AIM, 2024–2026 LITERATURE & RQs
   ========================================================================== */
function renderView0() {{
  const left = document.getElementById('left-dynamic-controls');
  const board = document.getElementById('stage-board');
  const right = document.getElementById('right-dynamic-panel');

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Overview Layer</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p0Layer === 'problem' ? 'active' : ''}}" onclick="setP0Layer('problem')">
          <span class="layer-name">Project Aim &amp; Novelty</span>
          <span class="layer-sub">280 m² WSN</span>
        </button>
        <button class="layer-btn ${{p0Layer === 'lit' ? 'active' : ''}}" onclick="setP0Layer('lit')">
          <span class="layer-name">Literature Review (2024–2026)</span>
          <span class="layer-sub">6 Studies</span>
        </button>
        <button class="layer-btn ${{p0Layer === 'rqs' ? 'active' : ''}}" onclick="setP0Layer('rqs')">
          <span class="layer-name">Research Questions &amp; Gaps</span>
          <span class="layer-sub">RQ1 – RQ4</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Study Scope</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Telemetry Rows</div>
          <div class="kpi-val">19,735</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Predictors (Raw→Eng)</div>
          <div class="kpi-val">27 → 64</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Models &amp; Grid</div>
          <div class="kpi-val teal">4 Alg · 24P</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Validation</div>
          <div class="kpi-val">5-Fold + 75/25</div>
        </div>
      </div>
    </div>
  `;

  if (p0Layer === 'problem') {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="mono" style="font-size:11px; color:var(--accent-dark); font-weight:600; text-transform:uppercase; letter-spacing:0.06em;">
              Abstract &amp; Introduction
            </div>
            <div class="chart-title" style="font-size:18.5px; margin-top:4px;">
              A Modular Machine Learning &amp; Explainable AI Framework for Residential Appliance Energy Prediction and Optimal IoT Sensor Placement
            </div>
            <div class="chart-sub" style="margin-top:4px;">
              UCI Appliances Energy Prediction Dataset (#374) · Candanedo, Feldheim &amp; Deramaix (2017), <em>Energy and Buildings</em>.
            </div>
          </div>
          <span class="state-badge keep">REGRESSION · Wh</span>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:6px;">
          <div style="padding:15px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10.5px; color:var(--ink-muted); text-transform:uppercase; font-weight:600;">Project Aim &amp; Physical Dataset</div>
            <div style="font-weight:600; font-size:13.5px; margin-top:4px;">280 m² Two-Floor Passive House (Stambruges, Belgium)</div>
            <div style="font-size:12px; color:var(--ink-secondary); margin-top:6px; line-height:1.5;">
              Predict 10-minute whole-house <code>Appliances</code> demand (Wh) across <strong>19,735 instances × 29 columns (27 predictors)</strong> ({file_mb:.2f} MB; zero missing values; Jan–May 2016) from a 9-room ZigBee WSN (<code>T1–T9</code>, <code>RH_1–RH_9</code>) and Chievres Airport meteorology, while minimizing hardware sensor count.
            </div>
          </div>

          <div style="padding:15px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; text-transform:uppercase; font-weight:700;">Methodological Novelty</div>
            <div style="font-weight:600; font-size:13.5px; margin-top:4px;">Physics Engineering + 5-Fold Validated 24-Pipeline Grid + XAI Pruning</div>
            <div style="font-size:12px; color:var(--ink-secondary); margin-top:6px; line-height:1.5;">
              <strong>1. Thermodynamic &amp; Fourier Features (64 predictors):</strong> Envelope ΔT, humidity gradients, T×RH interaction indices &amp; diurnal harmonics.<br/>
              <strong>2. Dual-Metric Wh Tournament:</strong> 4 model families (<code>OLS</code>, <code>LassoCV</code>, <code>RF</code>, <code>XGBoost</code>) validated via <strong>5-fold CV</strong>, 75/25 holdout, and chronological split.<br/>
              <strong>3. Cross-Family SHAP Pruning:</strong> Solves Candanedo Section 3.6 by cutting 66.7% of room nodes (<code>k = 3</code>).
            </div>
          </div>
        </div>
      </div>
    `;
  }} else if (p0Layer === 'lit') {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Recent Literature Review (2024–2026) &amp; Identified Research Gap</div>
            <div class="chart-sub">Prioritizing peer-reviewed residential energy &amp; XAI studies published in 2024, 2025, and 2026.</div>
          </div>
          <span class="state-badge keep">2024 – 2026 WINDOW</span>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:4px;">
          <div style="padding:12px 14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10px; color:#0f766e; font-weight:700;">BOOSTED TREES &amp; DEEP LEARNING (2025)</div>
            <div style="font-size:11.5px; color:var(--ink); margin-top:4px; line-height:1.45;">
              <strong>Baqer &amp; Rashidi-Khazaee (2025, <em>IEEE Access</em>):</strong> Bayesian-optimized XGBoost for residential building energy-use prediction, using tree-depth limits and L1/L2 leaf regularization to curb overfitting.<br/>
              <strong style="display:inline-block; margin-top:4px;">Minassian et al. (2025, <em>Energy &amp; Buildings</em>):</strong> Deep temporal models require dense multi-zone IoT telemetry and high edge compute.
            </div>
          </div>

          <div style="padding:12px 14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10px; color:#0f766e; font-weight:700;">INTERPRETABLE ML &amp; SHAP STABILITY (2024–2026)</div>
            <div style="font-size:11.5px; color:var(--ink); margin-top:4px; line-height:1.45;">
              <strong>Cui et al. (2024, <em>Energy &amp; Buildings</em>):</strong> XGBoost + SHAP ranks household energy drivers across residential archetypes without physical WSN pruning.<br/>
              <strong style="display:inline-block; margin-top:4px;">Seraj et al. (2026, <em>Sustainability</em>) &amp; Szeląg et al. (2026, <em>Energies</em>):</strong> Demonstrate interpretable ensembles and show SHAP rankings shift across target/split setups unless cross-validated.
            </div>
          </div>

          <div style="padding:12px 14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10px; color:#0f766e; font-weight:700;">THERMAL SENSING &amp; HVAC DRIVERS (2026)</div>
            <div style="font-size:11.5px; color:var(--ink); margin-top:4px; line-height:1.45;">
              <strong>Guo et al. (2026, <em>Energy and AI</em>):</strong> Machine learning on indoor thermal comfort databases reveals collinearity among indoor temperature/humidity channels, motivating targeted spatial sensor selection over uniform room deployment.
            </div>
          </div>

          <div style="padding:12px 14px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:10px; color:#0f766e; font-weight:700;">SPECIFIC LITERATURE GAP ADDRESSED</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:4px; line-height:1.45;">
              Recent 2024–2026 works use SHAP descriptively on full sensor arrays and rely on random holdout splits. <strong>None combine</strong>: (1) leak-free 5-fold CV + chronological temporal leakage proof, (2) back-transformed <code>Log1p</code> Wh base-load vs. peak evaluation, and (3) Pareto-optimal physical room pruning (9 → 3 ZigBee nodes).
            </div>
          </div>
        </div>
      </div>
    `;
  }} else {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Research Questions (RQ1 – RQ4) &amp; Benchmark Flaws Addressed</div>
            <div class="chart-sub">Each research question directly targets a methodological gap across Candanedo et al. (2017) and 2024–2026 studies.</div>
          </div>
          <span class="state-badge keep">RQ1 – RQ4</span>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:4px;">
          <div style="padding:14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; font-weight:700;">RQ1 · LINEAR RESCUE &amp; L1 NOISE PRUNING</div>
            <div style="font-weight:600; font-size:13px; margin-top:3px;">Gap: OLS Collapse (R² = 0.16) &amp; Slow Boruta RF</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:5px; line-height:1.45;">
              Can thermodynamic gradients, Fourier time harmonics, <code>np.log1p</code> target stabilization, and L1 <code>LassoCV</code> rescue linear models while analytically zeroing synthetic noise (<code>rv1, rv2 = 0</code>) without Boruta?
            </div>
          </div>

          <div style="padding:14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; font-weight:700;">RQ2 · OVERFITTING &amp; TEMPORAL LEAKAGE</div>
            <div style="font-weight:600; font-size:13px; margin-top:3px;">Gap: Unaudited 10-Min Weather Interpolation Leakage</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:5px; line-height:1.45;">
              To what extent does random splitting on 10-minute data allow deep trees to exploit linearly interpolated hourly airport pressure (<code>Press_mm_hg + NSM</code>) as a timestamp lookup table?
            </div>
          </div>

          <div style="padding:14px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; font-weight:700;">RQ3 · SENSOR MODALITY &amp; SUB-METER ABLATION</div>
            <div style="font-weight:600; font-size:13px; margin-top:3px;">Gap: Dependence on Invasive Sub-Meters (Table 6)</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:5px; line-height:1.45;">
              How much predictive accuracy is preserved when removing the electrical <code>lights</code> sub-meter or external airport weather stations (relying strictly on indoor ZigBee wireless sensors)?
            </div>
          </div>

          <div style="padding:14px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; font-weight:700;">RQ4 · OPTIMAL SPATIAL SENSOR PLACEMENT</div>
            <div style="font-weight:600; font-size:13px; margin-top:3px;">Gap: Full 9-Room WSN vs. Black-Box PCA</div>
            <div style="font-size:11.5px; color:var(--ink-secondary); margin-top:5px; line-height:1.45;">
              Why does <code>PCA_9</code> degrade tree accuracy, and how can cross-family <code>TreeSHAP</code> &amp; <code>LinearSHAP</code> identify the Pareto-optimal subset of indoor ZigBee rooms (<code>k = 1..9</code>)?
            </div>
          </div>
        </div>
      </div>
    `;
  }}

  right.innerHTML = `
    <div class="section">
      <div class="section-head">
        <span class="section-title">Literature Baselines</span>
        <span class="section-meta">2017 – 2026</span>
      </div>
      <div class="spec-card">
        <div style="font-size:12px; color:var(--ink-secondary);">
          Foundational UCI benchmark (Candanedo et al., 2017) &amp; recent 2024–2026 reference points:
        </div>
        <div style="display:flex; flex-direction:column; gap:6px; font-size:11px;" class="mono">
          <div style="display:flex; justify-content:space-between; padding:7px 9px; border-radius:6px; background:var(--surface-muted);">
            <span>2017 Multiple Linear</span>
            <strong>RMSE 93.18W · R² 0.16</strong>
          </div>
          <div style="display:flex; justify-content:space-between; padding:7px 9px; border-radius:6px; background:var(--surface-muted);">
            <span>2017 Random Forest</span>
            <strong>RMSE 68.48W · R² 0.54</strong>
          </div>
          <div style="display:flex; justify-content:space-between; padding:7px 9px; border-radius:6px; background:var(--surface-muted);">
            <span>2017 GBM (10,900t)</span>
            <strong>RMSE 66.65W · R² 0.57</strong>
          </div>
          <div style="display:flex; justify-content:space-between; padding:7px 9px; border-radius:6px; background:var(--accent-soft); border:1px solid #0d9488; color:#0f766e;">
            <span>Ours P12 / k=3 WSN</span>
            <strong>{p12_rmse:.2f}W · -66.7% Nodes</strong>
          </div>
        </div>
      </div>
    </div>
  `;
}}
function setP0Layer(l) {{ p0Layer = l; renderView0(); }}

/* ==========================================================================
   VIEW 5 (SLIDE 06): FINAL RESULTS, DISCUSSION & CONCLUSIONS
   ========================================================================== */
function renderView5() {{
  const left = document.getElementById('left-dynamic-controls');
  const board = document.getElementById('stage-board');
  const right = document.getElementById('right-dynamic-panel');

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Conclusion Layer</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p5Layer === 'scorecard' ? 'active' : ''}}" onclick="setP5Layer('scorecard')">
          <span class="layer-name">Benchmark &amp; 2024–2026 Comparison</span>
          <span class="layer-sub">Wh + CV5</span>
        </button>
        <button class="layer-btn ${{p5Layer === 'deploy' ? 'active' : ''}}" onclick="setP5Layer('deploy')">
          <span class="layer-name">Optimal 3-Sensor IoT Blueprint</span>
          <span class="layer-sub">-66.7% Cost</span>
        </button>
        <button class="layer-btn ${{p5Layer === 'limits' ? 'active' : ''}}" onclick="setP5Layer('limits')">
          <span class="layer-name">Limitations &amp; Future Work</span>
          <span class="layer-sub">Section 6</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Final Project Impact</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Holdout / CV5 RMSE (Wh)</div>
          <div class="kpi-val teal" style="font-size:15px;">{p12_rmse:.2f} / {kcv["P12"]["rmse_mean"]:.2f}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Holdout / CV5 MAE (Wh)</div>
          <div class="kpi-val teal" style="font-size:15px;">{p16_mae:.2f} / {kcv["P16"]["mae_mean"]:.2f}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Sensors Saved</div>
          <div class="kpi-val teal">66.67%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">R² Retained (k=3)</div>
          <div class="kpi-val">{top3_info["env_r2_retained_pct"]:.2f}%</div>
        </div>
      </div>
    </div>
  `;

  if (p5Layer === 'scorecard') {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Benchmark &amp; 2024–2026 Literature Comparison Scorecard</div>
            <div class="chart-sub">Evaluated in physical Wh units across both 5-Fold Cross-Validation (n = 19,735) and 75/25 holdout (n = 4,932).</div>
          </div>
          <span class="state-badge keep">5-FOLD CV VERIFIED</span>
        </div>

        <table style="width:100%; border-collapse:collapse; font-size:12px; margin-top:4px;">
          <thead>
            <tr style="border-bottom:1.5px solid var(--ink); text-align:left; font-size:10.5px; text-transform:uppercase; color:var(--ink-muted);">
              <th style="padding:7px 6px;">Evaluation Dimension</th>
              <th style="padding:7px 6px;">Prior Literature (2017–2026)</th>
              <th style="padding:7px 6px;">Our Winning Pipeline (Holdout &amp; 5-Fold CV)</th>
              <th style="padding:7px 6px; text-align:right;">Net Advancement</th>
            </tr>
          </thead>
          <tbody class="mono" style="font-size:11px;">
            <tr style="border-bottom:1px solid var(--border);">
              <td style="padding:9px 6px; font-family:var(--sans); font-weight:600;">Peak Accuracy (RMSE &amp; R²)</td>
              <td style="padding:9px 6px; color:var(--ink-secondary);">2017 GBM: 66.65 Wh (R² 0.570)</td>
              <td style="padding:9px 6px; font-weight:600;">P12 XGB: {p12_rmse:.2f} Wh (CV5: {kcv["P12"]["rmse_mean"]:.2f} ± {kcv["P12"]["rmse_sd"]:.2f} Wh, R² {kcv["P12"]["r2_mean"]:.3f})</td>
              <td style="padding:9px 6px; text-align:right; color:#0f766e; font-weight:700;">{rmse_vs_paper:+.2f} Wh · 6× Fewer Trees</td>
            </tr>
            <tr style="border-bottom:1px solid var(--border);">
              <td style="padding:9px 6px; font-family:var(--sans); font-weight:600;">Base-Load Error (MAE)</td>
              <td style="padding:9px 6px; color:var(--ink-secondary);">2017 GBM: 35.22 Wh · RF: 31.85 Wh</td>
              <td style="padding:9px 6px; font-weight:600;">P16 Log1p-XGB: {p16_mae:.2f} Wh (CV5: {kcv["P16"]["mae_mean"]:.2f} ± {kcv["P16"]["mae_sd"]:.2f} Wh)</td>
              <td style="padding:9px 6px; text-align:right; color:#0f766e; font-weight:700;">{mae_vs_paper:+.2f} Wh MAE ({mae_vs_paper_pct:+.1f}% Error)</td>
            </tr>
            <tr style="border-bottom:1px solid var(--border);">
              <td style="padding:9px 6px; font-family:var(--sans); font-weight:600;">Interpretable Linear Model</td>
              <td style="padding:9px 6px; color:var(--ink-secondary);">2017 OLS: MAE 51.97 Wh · Seraj (2026)</td>
              <td style="padding:9px 6px; font-weight:600;">P14 Log1p-LassoCV: 42.41 Wh (CV5: 42.44 ± 1.35 Wh)</td>
              <td style="padding:9px 6px; text-align:right; color:#0f766e; font-weight:700;">-9.56 Wh MAE · rv1=rv2=0</td>
            </tr>
            <tr style="border-bottom:1px solid var(--border);">
              <td style="padding:9px 6px; font-family:var(--sans); font-weight:600;">Temporal Leakage Audit</td>
              <td style="padding:9px 6px; color:var(--ink-secondary);">Candanedo (2017): Random 75/25 Split</td>
              <td style="padding:9px 6px; font-weight:600;">Chrono Split Proof: Lookup R² {lookup_r2_rand:.3f} → {lookup_r2_chrono:.2f}</td>
              <td style="padding:9px 6px; text-align:right; color:#0f766e; font-weight:700;">Exposes 93.6% ±10m Leakage</td>
            </tr>
            <tr>
              <td style="padding:9px 6px; font-family:var(--sans); font-weight:600;">SHAP Spatial WSN Pruning</td>
              <td style="padding:9px 6px; color:var(--ink-secondary);">Szeląg (2026) &amp; Guo (2026): Full Array</td>
              <td style="padding:9px 6px; font-weight:600;">{shap_agree_txt}</td>
              <td style="padding:9px 6px; text-align:right; color:#0f766e; font-weight:700;">-66.7% Nodes · {top3_info["env_r2_retained_pct"]:.1f}% R² Kept</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;
  }} else if (p5Layer === 'deploy') {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Final IoT Deployment Recommendation for Low-Energy Smart Homes</div>
            <div class="chart-sub">Solving Section 3.6 of Candanedo et al. (2017): A 3-Node ZigBee Architecture vs. 9-Node Redundant WSN</div>
          </div>
          <span class="state-badge keep">PARETO OPTIMUM (k = 3)</span>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; margin-top:6px;">
{deploy_cards_html}
        </div>
      </div>
    `;
  }} else {{
    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Practical Limitations &amp; Directions for Future Research</div>
            <div class="chart-sub">Critical boundary conditions of the empirical findings and concrete next steps for smart-home deployment.</div>
          </div>
          <span class="state-badge prune">CONCLUSIONS &amp; OUTLOOK</span>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:6px;">
          <div style="padding:15px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:10.5px; color:var(--ink-muted); font-weight:700; text-transform:uppercase;">Practical Limitations</div>
            <div style="display:flex; flex-direction:column; gap:8px; margin-top:8px; font-size:12px; color:var(--ink-secondary); line-height:1.48;">
              <div><strong>1. Single-Building Passive House Scope:</strong> Telemetry originates from one HRV-coupled Belgian Passive House (280 m²); uninsulated or multi-Zone HVAC homes may exhibit lower inter-room thermal coupling.</div>
              <div><strong>2. Unscheduled Future Forecasting Ceiling:</strong> Under strict chronological splitting into unseen May weather without occupancy calendars or smart-plug states, the best models explain only ~16% of Wh variance (LassoCV on Log1p, no lights: Wh R² = {float(chrono_lasso_wh["Test_R2"]):.4f}, MAE = {float(chrono_lasso_wh["Test_MAE"]):.2f} Wh, Log1p-scale R² = {float(chrono_lasso_log["Test_R2"]):.4f}; LightGBM on Log1p: Wh R² = {float(chrono_lgbm["Test_R2"]):.4f}).</div>
              <div><strong>3. Seasonal Coverage (4.5 Months):</strong> Spans winter–spring (Jan–May 2016), excluding peak summer air-conditioning loads.</div>
            </div>
          </div>

          <div style="padding:15px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:10.5px; color:#0f766e; font-weight:700; text-transform:uppercase;">Directions for Future Work</div>
            <div style="display:flex; flex-direction:column; gap:8px; margin-top:8px; font-size:12px; color:var(--ink-secondary); line-height:1.48;">
              <div><strong>1. Cross-Archetype Validation:</strong> Replicate the TreeSHAP Pareto pruning curve (cross-checked against LinearSHAP) across multi-family apartments and cooling-dominated climates (extending Cui et al., 2024 &amp; Guo et al., 2026).</div>
              <div><strong>2. Non-Invasive Occupancy Signals:</strong> Fuse CO₂, Wi-Fi device counts, or smart-meter disaggregated lags with causal temporal transformers (Minassian et al., 2025) to lift strict chronological R².</div>
              <div><strong>3. Edge Microcontroller Deployment:</strong> Deploy the 3-node ZigBee kit (<code>T3, T2, T8</code>) + quantized <code>Log1p-XGBoost</code> on local home gateways for real-time demand response.</div>
            </div>
          </div>
        </div>
      </div>
    `;
  }}

  right.innerHTML = `
    <div class="section">
      <div class="section-head">
        <span class="section-title">Winning Methods</span>
        <span class="section-meta">CONCLUSION</span>
      </div>
      <div class="spec-card">
        <div class="zone-title" style="font-size:15.5px;">3 Sensors + Physics &gt; 9 Sensors + PCA</div>
        <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
          Combining <strong>64 domain-engineered thermodynamic &amp; Fourier features</strong> with <strong>regularized XGBoost (P12 / P16)</strong> and <strong>SHAP spatial pruning (k = 3)</strong> delivers:
        </div>
        <div style="display:flex; flex-direction:column; gap:7px; font-size:11.5px; color:var(--ink);">
          <div style="padding:8px 10px; border-radius:6px; background:var(--surface-muted); border:1px solid var(--border);">
            <strong>1. Peak Winner (P12 Raw-XGB):</strong> Holdout RMSE <strong>{p12_rmse:.2f} Wh</strong> (R² = {p12_r2:.4f}) · 5-Fold CV <strong>{kcv["P12"]["rmse_mean"]:.2f} ± {kcv["P12"]["rmse_sd"]:.2f} Wh</strong> (R² = {kcv["P12"]["r2_mean"]:.4f}).
          </div>
          <div style="padding:8px 10px; border-radius:6px; background:var(--surface-muted); border:1px solid var(--border);">
            <strong>2. Base-Load Winner (P16 Log1p-XGB):</strong> Holdout MAE <strong>{p16_mae:.2f} Wh</strong> ({mae_vs_paper_pct:+.1f}% vs. 2017 GBM) · 5-Fold CV MAE <strong>{kcv["P16"]["mae_mean"]:.2f} ± {kcv["P16"]["mae_sd"]:.2f} Wh</strong>.
          </div>
          <div style="padding:8px 10px; border-radius:6px; background:var(--surface-muted); border:1px solid var(--border);">
            <strong>3. Hardware Pareto Winner (k = 3):</strong> Prunes 6 of 9 ZigBee rooms (<strong>66.7% saved</strong>) while retaining <strong>{top3_info["env_r2_retained_pct"]:.2f}% R²</strong>.
          </div>
        </div>
      </div>
    </div>
  `;
}}
function setP5Layer(l) {{ p5Layer = l; renderView5(); }}

/* ==========================================================================
   VIEW 1: DATA & PHYSICS (PHASE 1)
   ========================================================================== */
function renderView1() {{
  const left = document.getElementById('left-dynamic-controls');
  const board = document.getElementById('stage-board');
  const right = document.getElementById('right-dynamic-panel');

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Analysis Layer</span>
        <span class="section-meta">PHASE 1</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p1Layer === 'diurnal' ? 'active' : ''}}" onclick="setP1Layer('diurnal')">
          <span class="layer-name">24-Hour Diurnal Load Cycle</span>
          <span class="layer-sub">18:00 Peak</span>
        </button>
        <button class="layer-btn ${{p1Layer === 'skew' ? 'active' : ''}}" onclick="setP1Layer('skew')">
          <span class="layer-name">Raw vs. Log1p Normality</span>
          <span class="layer-sub">QQ 0.90</span>
        </button>
        <button class="layer-btn ${{p1Layer === 'vif' ? 'active' : ''}}" onclick="setP1Layer('vif')">
          <span class="layer-name">VIF Multicollinearity Proof</span>
          <span class="layer-sub">15 &gt; 10</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Dataset Telemetry Audit</span>
        <span class="section-meta">100% Retained</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Observations</div>
          <div class="kpi-val">19,735</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Interval</div>
          <div class="kpi-val">10 min</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">IQR Surges (&gt;175W)</div>
          <div class="kpi-val teal">10.83%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Collinear (VIF&gt;10)</div>
          <div class="kpi-val">15 / 26</div>
        </div>
      </div>
    </div>
  `;

  if (p1Layer === 'diurnal') {{
    const maxMean = 200.0;
    const barsSvg = DATA.phase1.hourly.map((h) => {{
      const x = 36 + h.hour * 28;
      const barH = (h.mean / maxMean) * 180;
      const y = 210 - barH;
      const isSel = h.hour === selectedHour;
      const isPeak = h.hour >= 17 && h.hour <= 20;
      const fill = isSel ? '#111110' : (isPeak ? '#0d9488' : '#d4d4ce');
      return `
        <g style="cursor:pointer;" onclick="selectP1Hour(${{h.hour}})">
          <rect x="${{x}}" y="${{y.toFixed(1)}}" width="20" height="${{barH.toFixed(1)}}" rx="3" fill="${{fill}}" />
          <text x="${{x + 10}}" y="${{(y - 6).toFixed(1)}}" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="${{isSel ? '700' : '500'}}" fill="${{isSel ? '#111110' : '#575753'}}">${{Math.round(h.mean)}}</text>
          <text x="${{x + 10}}" y="228" text-anchor="middle" font-family="monospace" font-size="9.5" fill="${{isSel ? '#111110' : '#8c8c85'}}">${{String(h.hour).padStart(2,'0')}}h</text>
        </g>
      `;
    }}).join('');

    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">24-Hour Diurnal Appliance Energy Profile &amp; Physical Surge Clustering</div>
            <div class="chart-sub">Mean electrical load (Wh) across 19,735 10-minute intervals (Jan–May 2016).</div>
          </div>
          <span class="state-badge keep">DBSCAN &amp; LOF SURGES RETAINED</span>
        </div>
        <svg viewBox="0 0 720 245" width="100%" height="260" style="display:block; margin-top:8px;">
          <line x1="30" y1="210" x2="708" y2="210" stroke="#e6e6e2" stroke-width="1" />
          <line x1="30" y1="122" x2="708" y2="122" stroke="#0d9488" stroke-width="1" stroke-dasharray="4 4" />
          <text x="705" y="117" text-anchor="end" font-family="monospace" font-size="9.5" fill="#0f766e">Overall Mean: 97.7 Wh</text>
          ${{barsSvg}}
        </svg>
      </div>
    `;

    const hObj = DATA.phase1.hourly.find((x) => x.hour === selectedHour);
    right.innerHTML = `
      <div class="section">
        <div class="section-head">
          <span class="section-title">Hourly Specification</span>
          <span class="section-meta">${{String(hObj.hour).padStart(2, '0')}}:00 – ${{String(hObj.hour).padStart(2, '0')}}:50</span>
        </div>
        <div class="spec-card">
          <div class="zone-header">
            <div>
              <div class="zone-title">${{hObj.mean.toFixed(2)}} Wh Mean</div>
              <div class="zone-sub">Median: ${{hObj.median}} Wh · 95% CI: ±${{hObj.ci95}} Wh</div>
            </div>
            <span class="state-badge ${{hObj.surges > 140 ? 'keep' : 'prune'}}">${{hObj.surges}} SURGES</span>
          </div>
          <div class="attr-bars">
            <div class="attr-row">
              <div class="attr-lbl"><span>Mean Load vs. 18:00 Peak</span><strong class="mono">${{Math.round((hObj.mean / 190.36) * 100)}}%</strong></div>
              <div class="attr-track"><div class="attr-fill" style="width:${{Math.min(100, (hObj.mean / 190.36) * 100)}}%;"></div></div>
            </div>
            <div class="attr-row">
              <div class="attr-lbl"><span>High-Wh Surges (&gt;175 Wh)</span><strong class="mono">${{hObj.surges}} of 2,138</strong></div>
              <div class="attr-track"><div class="attr-fill" style="width:${{Math.min(100, (hObj.surges / 277) * 100)}}%; background:#111110;"></div></div>
            </div>
          </div>
          <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
            <strong>Why Surges Are Retained:</strong> High-consumption intervals (&gt;175 Wh, up to 1,080 Wh) cluster heavily during morning (10:00–13:00) and dinner/laundry (17:00–19:00) occupancy windows, proving they are genuine multi-appliance cycles rather than sensor faults.
          </div>
        </div>
      </div>
    `;
  }} else if (p1Layer === 'skew') {{
    const raw = DATA.phase1.dist.raw;
    const log = DATA.phase1.dist.log1p;
    board.innerHTML = `
      <div class="chart-card">
        <div class="chart-title">Target Distribution Stabilization: Raw Appliances (Wh) vs. Log1p Transform</div>
        <div class="chart-sub">Resolving severe right-skewness ({tgt_min:,.0f}–{tgt_max:,.0f} Wh) before fitting linear and regularized regression models.</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-top:8px;">
          <div style="padding:18px; border-radius:8px; border:1px solid var(--border); background:var(--surface-muted);">
            <div class="mono" style="font-size:11px; color:var(--ink-muted); text-transform:uppercase;">1 · Raw Target (Appliances Wh)</div>
            <div style="font-size:24px; font-weight:600; margin-top:6px;" class="mono">Skew = ${{raw.skewness.toFixed(2)}}</div>
            <div class="mono" style="font-size:12px; color:var(--ink-secondary); margin-top:4px;">Kurtosis = ${{raw.kurtosis.toFixed(2)}} · Q-Q R² = ${{raw.qq_r2.toFixed(4)}}</div>
            <div style="margin-top:14px; font-size:12px; color:var(--ink-secondary);">
              Mean (97.7 Wh) exceeds Median (60.0 Wh) by +62.8%. OLS on raw Wh suffers from extreme heteroscedastic residual tails (Candanedo 2017 LM Test R² = 0.16).
            </div>
          </div>
          <div style="padding:18px; border-radius:8px; border:1.5px solid #0d9488; background:var(--accent-soft);">
            <div class="mono" style="font-size:11px; color:#0f766e; text-transform:uppercase; font-weight:600;">2 · Transformed Target np.log1p(Wh)</div>
            <div style="font-size:24px; font-weight:600; margin-top:6px; color:#0f766e;" class="mono">Skew = ${{log.skewness.toFixed(2)}}</div>
            <div class="mono" style="font-size:12px; color:var(--ink-secondary); margin-top:4px;">Kurtosis = ${{log.kurtosis.toFixed(2)}} · Q-Q R² = ${{log.qq_r2.toFixed(4)}}</div>
            <div style="margin-top:14px; font-size:12px; color:var(--ink-secondary);">
              Compresses kurtosis by -88.4% (13.67 → 1.59) and lifts Gaussian Q-Q linearity to 0.895 (and residual Q-Q R² to 0.924), reducing linear Test MAE from 51.97 to 42.41 Wh.
            </div>
          </div>
        </div>
      </div>
    `;
    right.innerHTML = `
      <div class="section">
        <div class="section-head"><span class="section-title">Normality Specification</span><span class="section-meta">Q-Q DIAGNOSTIC</span></div>
        <div class="spec-card">
          <div class="attr-bars">
            <div class="attr-row">
              <div class="attr-lbl"><span>Raw Target Q-Q R²</span><strong class="mono">${{(raw.qq_r2 * 100).toFixed(1)}}%</strong></div>
              <div class="attr-track"><div class="attr-fill" style="width:${{raw.qq_r2 * 100}}%; background:#8c8c85;"></div></div>
            </div>
            <div class="attr-row">
              <div class="attr-lbl"><span>Log1p Target Q-Q R²</span><strong class="mono">${{(log.qq_r2 * 100).toFixed(1)}}%</strong></div>
              <div class="attr-track"><div class="attr-fill" style="width:${{log.qq_r2 * 100}}%;"></div></div>
            </div>
          </div>
          <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
            All Log1p pipelines in Phase 2 and Phase 3 are inverse-transformed via <code>np.expm1</code> so every reported RMSE and MAE is evaluated strictly in physical Wh units.
          </div>
        </div>
      </div>
    `;
  }} else {{
    const rowsHtml = DATA.phase1.vif_top10.map((v, i) => `
      <div class="bar-row ${{i === selectedVifIdx ? 'selected' : ''}}" onclick="selectP1Vif(${{i}})">
        <div class="mono" style="font-weight:600; font-size:12px;">#${{i+1}} ${{v.feature}}</div>
        <div class="attr-track" style="height:7px;">
          <div class="attr-fill" style="width:${{Math.min(100, (v.vif_c / 150) * 100)}}%; background:${{v.vif_c > 30 ? '#0d9488' : '#111110'}};"></div>
        </div>
        <div class="mono" style="text-align:right; font-weight:600; font-size:12px;">${{v.vif_c.toFixed(1)}}</div>
      </div>
    `).join('');

    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">Variance Inflation Factor (VIF) &amp; Thermal Coupling Audit</div>
            <div class="chart-sub">15 of 26 distinct continuous predictors exceed the severe multicollinearity threshold (Centered VIF &gt; 10).</div>
          </div>
          <span class="state-badge keep">rv1 = rv2 (r = 1.0000)</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:4px; margin-top:6px;">
          ${{rowsHtml}}
        </div>
      </div>
    `;

    const vSel = DATA.phase1.vif_top10[selectedVifIdx];
    const pairsHtml = DATA.phase1.corr_pairs.map((p) => `
      <div style="display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid var(--border); font-size:11.5px;">
        <span class="mono">${{p.pair}}</span>
        <strong class="mono">${{p.r.toFixed(4)}}</strong>
      </div>
    `).join('');

    right.innerHTML = `
      <div class="section">
        <div class="section-head"><span class="section-title">Collinearity Specification</span><span class="section-meta">${{vSel.feature}}</span></div>
        <div class="spec-card">
          <div class="zone-header">
            <div>
              <div class="zone-title">${{vSel.feature}}</div>
              <div class="zone-sub">Centered VIF: ${{vSel.vif_c}} · Uncentered: ${{vSel.vif_u}}</div>
            </div>
            <span class="state-badge keep">VIF &gt; 10</span>
          </div>
          <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
            Continuous Heat Recovery Ventilation (HRV, 90–95% thermal efficiency) couples indoor zones tightly (e.g. T7–T9 r = 0.945), enabling 66.7% sensor pruning in Phase 4.
          </div>
        </div>
      </div>
      <div class="section">
        <div class="section-head"><span class="section-title">Top Collinear Sensor Pairs</span><span class="section-meta">Pearson r</span></div>
        <div>${{pairsHtml}}</div>
      </div>
    `;
  }}
}}
function setP1Layer(l) {{ p1Layer = l; renderView1(); }}
function selectP1Hour(h) {{ selectedHour = h; renderView1(); }}
function selectP1Vif(i) {{ selectedVifIdx = i; renderView1(); }}

/* ==========================================================================
   VIEW 2: 24-PIPELINE TOURNAMENT & 5-FOLD CV (PHASE 2)
   ========================================================================== */
function renderView2() {{
  const left = document.getElementById('left-dynamic-controls');
  const board = document.getElementById('stage-board');
  const right = document.getElementById('right-dynamic-panel');

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Matrix Metric Layer</span>
        <span class="section-meta">6 × 4 + CV5</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p2Metric === 'adj_r2' ? 'active' : ''}}" onclick="setP2Metric('adj_r2')">
          <span class="layer-name">Test Adjusted R² (Wh)</span>
          <span class="layer-sub">Peak {peak_adj_r2:.4f}</span>
        </button>
        <button class="layer-btn ${{p2Metric === 'rmse' ? 'active' : ''}}" onclick="setP2Metric('rmse')">
          <span class="layer-name">Test RMSE (Wh)</span>
          <span class="layer-sub">Min {p12_rmse:.2f}W</span>
        </button>
        <button class="layer-btn ${{p2Metric === 'mae' ? 'active' : ''}}" onclick="setP2Metric('mae')">
          <span class="layer-name">Test MAE (Wh)</span>
          <span class="layer-sub">Min {p16_mae:.2f}W</span>
        </button>
        <button class="layer-btn ${{p2Metric === 'gap' ? 'active' : ''}}" onclick="setP2Metric('gap')">
          <span class="layer-name">Overfitting Gap (ΔR²)</span>
          <span class="layer-sub">Limit &lt; 0.35</span>
        </button>
        <button class="layer-btn ${{p2Metric === 'cv5' ? 'active' : ''}}" onclick="setP2Metric('cv5')">
          <span class="layer-name">5-Fold Cross-Validation</span>
          <span class="layer-sub">Mean ± SD</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Composite Selection Rules</span>
        <span class="section-meta">4 WINNERS</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p2Rule === 'rule1' ? 'active' : ''}}" onclick="setP2Rule('rule1', 'P12')">
          <span class="layer-name">1 · Peak Accuracy [P12]</span>
          <span class="layer-sub">{p12_rmse:.2f} Wh</span>
        </button>
        <button class="layer-btn ${{p2Rule === 'rule2' ? 'active' : ''}}" onclick="setP2Rule('rule2', 'P16')">
          <span class="layer-name">2 · Base-Load MAE [P16]</span>
          <span class="layer-sub">{p16_mae:.2f} Wh</span>
        </button>
        <button class="layer-btn ${{p2Rule === 'rule3' ? 'active' : ''}}" onclick="setP2Rule('rule3', 'P14')">
          <span class="layer-name">3 · Linear Rescue [P10/P14]</span>
          <span class="layer-sub">rv1=rv2=0</span>
        </button>
        <button class="layer-btn ${{p2Rule === 'rule4' ? 'active' : ''}}" onclick="setP2Rule('rule4', 'P20')">
          <span class="layer-name">4 · PCA_9 Control [P17–24]</span>
          <span class="layer-sub">-{pca9_adj_r2_drop:.3f} R²</span>
        </button>
      </div>
    </div>
  `;

  if (p2Metric === 'cv5') {{
    const cvRows = DATA.kfold_cv.map((c) => {{
      const isSel = c.code === selectedPipelineCode;
      return `
        <tr style="border-bottom:1px solid var(--border); cursor:pointer; background:${{isSel ? 'var(--accent-soft)' : 'transparent'}};"
            onclick="selectPipeline('${{c.code}}')">
          <td style="padding:7px 6px; font-weight:700;">${{c.code}}</td>
          <td style="padding:7px 6px; font-family:var(--sans);">${{c.model}}</td>
          <td style="padding:7px 6px; color:var(--ink-secondary);">${{c.feature_space}} · ${{c.target}}</td>
          <td style="padding:7px 6px; text-align:right; font-weight:600;">${{c.rmse_mean.toFixed(2)}} ± ${{c.rmse_sd.toFixed(2)}}</td>
          <td style="padding:7px 6px; text-align:right;">${{c.mae_mean.toFixed(2)}} ± ${{c.mae_sd.toFixed(2)}}</td>
          <td style="padding:7px 6px; text-align:right; color:#0f766e; font-weight:700;">${{c.r2_mean.toFixed(4)}} ± ${{c.r2_sd.toFixed(4)}}</td>
        </tr>
      `;
    }}).join('');

    board.innerHTML = `
      <div class="matrix-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
          <div>
            <div class="chart-title">5-Fold Cross-Validation Quantitative Results (n = 19,735 · Physical Wh Scale)</div>
            <div class="chart-sub">KFold(n_splits=5, shuffle=True, random_state=42) · Leak-free per-fold StandardScaler &amp; PCA fitting · Log1p back-transformed via expm1.</div>
          </div>
          <span class="state-badge keep">OBJECTIVE CV5 METRICS</span>
        </div>
        <table style="width:100%; border-collapse:collapse; font-size:11.5px;">
          <thead>
            <tr style="border-bottom:1.5px solid var(--ink); text-align:left; font-size:10px; text-transform:uppercase; color:var(--ink-muted);">
              <th style="padding:6px;">Code</th>
              <th style="padding:6px;">Algorithm</th>
              <th style="padding:6px;">Feature Space × Target</th>
              <th style="padding:6px; text-align:right;">CV5 RMSE (Wh)</th>
              <th style="padding:6px; text-align:right;">CV5 MAE (Wh)</th>
              <th style="padding:6px; text-align:right;">CV5 R²</th>
            </tr>
          </thead>
          <tbody class="mono" style="font-size:11px;">${{cvRows}}</tbody>
        </table>
        <div style="margin-top:10px; padding-top:8px; border-top:1px solid var(--border); font-size:11px; color:var(--ink-secondary);" class="mono">
          Hyperparameters: OLS (exact QR) · LassoCV (5-fold L1 α, max_iter=10000) · RF (180 trees, max_depth=20, min_leaf=4, max_feat=0.55) · XGBoost (1800 trees, lr=0.035, depth=6, sub=0.8, col=0.75, α=2.0, λ=10.0)
        </div>
      </div>
    `;
  }} else {{
    const rowOrder = [
      'Raw_Sensors × Raw_Wh',
      'Raw_Sensors × Log1p_Wh',
      'Engineered × Raw_Wh',
      'Engineered × Log1p_Wh',
      'PCA_9 (Control) × Raw_Wh',
      'PCA_9 (Control) × Log1p_Wh'
    ];
    const colOrder = ['OLS', 'LassoCV', 'RandomForest', 'XGBoost'];

    const spotCodes = p2Rule === 'rule1' ? ['P12']
                    : p2Rule === 'rule2' ? ['P16']
                    : p2Rule === 'rule3' ? ['P10', 'P14']
                    : ['P17','P18','P19','P20','P21','P22','P23','P24'];

    let rowsHtml = '';
    rowOrder.forEach((rName) => {{
      let cells = `<th class="row-hdr">${{rName}}</th>`;
      colOrder.forEach((mName) => {{
        const p = DATA.pipelines.find((x) => x.matrix_row === rName && x.model === mName);
        let valStr = '', norm = 0;
        if (p2Metric === 'adj_r2') {{
          valStr = p.adj_r2.toFixed(4);
          norm = Math.max(0, Math.min(1, (p.adj_r2 - 0.03) / 0.56));
        }} else if (p2Metric === 'rmse') {{
          valStr = p.rmse.toFixed(1) + ' W';
          norm = Math.max(0, Math.min(1, (98.0 - p.rmse) / 35.0));
        }} else if (p2Metric === 'mae') {{
          valStr = p.mae.toFixed(1) + ' W';
          norm = Math.max(0, Math.min(1, (55.0 - p.mae) / 27.0));
        }} else {{
          valStr = p.gap.toFixed(3);
          norm = Math.max(0, Math.min(1, (0.46 - p.gap) / 0.46));
        }}
        const bgAlpha = (0.04 + norm * 0.24).toFixed(2);
        const isSel = p.code === selectedPipelineCode;
        const isSpot = spotCodes.includes(p.code);
        cells += `
          <td>
            <div class="p-cell ${{isSel ? 'selected' : ''}} ${{isSpot ? 'spotlight' : ''}}"
                 style="background: rgba(13, 148, 136, ${{bgAlpha}});"
                 onclick="selectPipeline('${{p.code}}')">
              <div class="p-code">
                <span>${{p.code}}</span>
                <span style="color:var(--ink-muted); font-weight:400;">#${{p.rank}}</span>
              </div>
              <div class="p-val">${{valStr}}</div>
              <div class="p-sub">${{p.cell_tag}} · ${{p.active}}f</div>
            </div>
          </td>
        `;
      }});
      rowsHtml += `<tr>${{cells}}</tr>`;
    }});

    board.innerHTML = `
      <div class="matrix-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:10px;">
          <div>
            <div class="chart-title">Focused 24-Pipeline Tournament Matrix (P01–P24)</div>
            <div class="chart-sub">Model-Aware Scaling: StandardScaler for OLS/LassoCV/PCA_9 · Unscaled Identity for RandomForest/XGBoost.</div>
          </div>
          <span class="state-badge keep">75/25 BENCHMARK SPLIT</span>
        </div>
        <table class="matrix-grid">
          <thead>
            <tr>
              <th class="row-hdr">Feature × Target</th>
              <th>OLS (Linear)</th>
              <th>LassoCV (L1)</th>
              <th>Random Forest</th>
              <th>XGBoost</th>
            </tr>
          </thead>
          <tbody>${{rowsHtml}}</tbody>
        </table>
        <div style="display:flex; justify-content:space-between; margin-top:12px; padding-top:10px; border-top:1px solid var(--border); font-size:11.5px; color:var(--ink-secondary);" class="mono">
          <span>2017 Paper Baselines: GBM RMSE 66.65W (R² 0.57, Gap 0.40) · RF 68.48W (R² 0.54) · LM 93.18W (R² 0.16, MAE 51.97W)</span>
          <span>Our Champions: P12 RMSE {p12_rmse:.2f}W · P16 MAE {p16_mae:.2f}W</span>
        </div>
      </div>
    `;
  }}

  const sel = DATA.pipelines.find((x) => x.code === selectedPipelineCode);
  const selCv = DATA.kfold_cv.find((x) => x.code === selectedPipelineCode);
  const hpMap = {{
    'OLS': 'Exact QR least-squares (fit_intercept=True)',
    'LassoCV': '5-fold inner CV α grid (max_iter=10,000)',
    'RandomForest': '180 trees, max_depth=20, min_leaf=4, max_feat=0.55',
    'XGBoost': '1,800 trees, lr=0.035, depth=6, sub=0.8, col=0.75, L1=2.0, L2=10.0'
  }};
  const listHtml = DATA.pipelines.map((p) => `
    <div class="rank-item ${{p.code === selectedPipelineCode ? 'selected' : ''}}" onclick="selectPipeline('${{p.code}}')">
      <span class="mono" style="color:var(--ink-muted); font-size:11px;">#${{p.rank}}</span>
      <div style="overflow:hidden;">
        <div style="font-weight:600; font-size:11.5px;" class="mono">${{p.code}} · ${{p.model}}</div>
        <div style="font-size:10.5px; color:var(--ink-muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${{p.matrix_row}}</div>
      </div>
      <span class="mono" style="font-size:11px; color:var(--ink-secondary);">${{p.rmse.toFixed(1)}}W</span>
      <span class="mono" style="text-align:right; font-weight:600; font-size:11.5px;">${{p.adj_r2.toFixed(3)}}</span>
    </div>
  `).join('');

  right.innerHTML = `
    <div class="section">
      <div class="section-head">
        <span class="section-title">Pipeline Specification</span>
        <span class="section-meta">RANK #${{sel.rank}} OF 24</span>
      </div>
      <div class="spec-card">
        <div class="zone-header">
          <div>
            <div class="zone-title">${{sel.code}} · ${{sel.model}}</div>
            <div class="zone-sub">${{sel.feature_space}} · ${{sel.scaler}} · ${{sel.target}}</div>
          </div>
          <span class="state-badge ${{sel.xai ? 'keep' : 'prune'}}">${{sel.xai ? 'XAI PRESERVED' : 'NO XAI (PCA)'}}</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi-box">
            <div class="kpi-label">Test Adj R² (Wh)</div>
            <div class="kpi-val teal">${{sel.adj_r2.toFixed(4)}}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-label">Test RMSE (Wh)</div>
            <div class="kpi-val">${{sel.rmse.toFixed(2)}} W</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-label">Test MAE (Wh)</div>
            <div class="kpi-val">${{sel.mae.toFixed(2)}} W</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-label">Overfit Gap</div>
            <div class="kpi-val">${{sel.gap.toFixed(4)}}</div>
          </div>
        </div>
        <div style="font-size:11px; color:var(--ink-secondary); display:flex; flex-direction:column; gap:3.5px;" class="mono">
          ${{selCv ? `<div style="color:#0f766e; font-weight:600;">5-Fold CV: RMSE ${{selCv.rmse_mean}}±${{selCv.rmse_sd}}W · MAE ${{selCv.mae_mean}}±${{selCv.mae_sd}}W · R² ${{selCv.r2_mean.toFixed(4)}}</div>` : ''}}
          <div>Hyperparams: ${{hpMap[sel.model]}}</div>
          <div>Active Features: ${{sel.active}} / ${{sel.dim}} · Noise Zeroed: ${{sel.rv_zero ? 'YES (L1)' : 'NO'}}</div>
        </div>
      </div>
    </div>
    <div class="section" style="flex:1; overflow:hidden; display:flex; flex-direction:column;">
      <div class="section-head">
        <span class="section-title">24-Pipeline Leaderboard</span>
        <span class="section-meta">RMSE · Adj R²</span>
      </div>
      <div class="rank-list" style="overflow-y:auto; flex:1;">${{listHtml}}</div>
    </div>
  `;
}}
function setP2Metric(m) {{ p2Metric = m; renderView2(); }}
function setP2Rule(r, code) {{ p2Rule = r; selectedPipelineCode = code; renderView2(); }}
function selectPipeline(code) {{ selectedPipelineCode = code; renderView2(); }}

/* ==========================================================================
   VIEW 3: LITERATURE CRITIQUE RQ1-RQ3 (PHASE 3)
   ========================================================================== */
function renderView3() {{
  const left = document.getElementById('left-dynamic-controls');
  const board = document.getElementById('stage-board');
  const right = document.getElementById('right-dynamic-panel');
  const leak = DATA.phase3.rq2_leakage;
  const abl = DATA.phase3.rq3_ablation;
  const noLightsDelta = abl[1].xgb_r2 - abl[0].xgb_r2;
  const fmtSigned = (v, d) => (v >= 0 ? '+' : '') + v.toFixed(d);

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Research Question</span>
        <span class="section-meta">PHASE 3</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{p3Layer === 'rq1' ? 'active' : ''}}" onclick="setP3Layer('rq1')">
          <span class="layer-name">RQ1 · Linear Rescue &amp; L1 Noise</span>
          <span class="layer-sub">rv1=rv2=0</span>
        </button>
        <button class="layer-btn ${{p3Layer === 'rq2' ? 'active' : ''}}" onclick="setP3Layer('rq2')">
          <span class="layer-name">RQ2 · Temporal Leakage Audit</span>
          <span class="layer-sub">${{leak.neighbor_pct.toFixed(1)}}% Adj</span>
        </button>
        <button class="layer-btn ${{p3Layer === 'rq3' ? 'active' : ''}}" onclick="setP3Layer('rq3')">
          <span class="layer-name">RQ3 · Table 6 Subset Ablation</span>
          <span class="layer-sub">No lights</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Key Benchmark Proof</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Press Lag-1 r</div>
          <div class="kpi-val teal">${{leak.autocorr[0].lag1.toFixed(5)}}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">±10m Neighbors</div>
          <div class="kpi-val">${{leak.neighbor_pct.toFixed(2)}}%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Date Lookup R²</div>
          <div class="kpi-val">${{leak.date_lookup_r2_random.toFixed(4)}}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">No-Lights ΔR²</div>
          <div class="kpi-val teal">${{fmtSigned(noLightsDelta, 4)}}</div>
        </div>
      </div>
    </div>
  `;

  if (p3Layer === 'rq1') {{
    const rq1 = DATA.phase3.rq1_models;
    const rq1Meta = DATA.phase3.rq1_meta;
    const whMax = Math.max(...rq1.map((x) => x.wh_r2)) * 1.15;
    const zeroedCodes = rq1.filter((x) => x.rv1 === 0 && x.rv2 === 0).map((x) => x.code);
    const rows = rq1.map((m, i) => `
      <div class="bar-row ${{i === selectedRqIdx ? 'selected' : ''}}" style="grid-template-columns: 220px 1fr 150px;" onclick="selectP3Idx(${{i}})">
        <div>
          <div style="font-weight:600; font-size:12px;">${{m.name}}</div>
          <div class="mono" style="font-size:10.5px; color:var(--ink-muted);">${{m.active}}/${{m.total}} non-zero coefs · |rv1|=${{m.rv1}}</div>
        </div>
        <div class="attr-track" style="height:8px;">
          <div class="attr-fill" style="width:${{(Math.max(0, m.wh_r2) / whMax) * 100}}%; background:${{m.rv1 === 0 ? '#0d9488' : '#111110'}};"></div>
        </div>
        <div class="mono" style="text-align:right; font-size:11.5px;">
          <strong>Wh R² ${{m.wh_r2.toFixed(3)}}</strong> · ${{m.mae.toFixed(1)}}W
          ${{m.log_r2 === null ? '' : `<div style="font-size:10.5px; color:var(--ink-muted);">Log1p R² ${{m.log_r2.toFixed(3)}}</div>`}}
        </div>
      </div>
    `).join('');

    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">RQ1 · Fixing the 2017 Linear Model Failure &amp; Boruta-Free Noise Elimination</div>
            <div class="chart-sub">Combining cyclical Fourier time harmonics, thermal/humidity gradients, Log1p target stabilization, and L1 LassoCV regularization. Bars show Wh-scale Test R² for every model; Log1p-scale R² is listed separately for Log1p-fitted models.</div>
          </div>
          <span class="state-badge keep">rv1/rv2 ZEROED: ${{zeroedCodes.join(', ') || 'none'}}</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:6px; margin-top:8px;">${{rows}}</div>
      </div>
    `;
    const m = rq1[selectedRqIdx] || rq1[4];
    const maeCut = (rq1Meta.p14_mae - rq1Meta.paper_ols_mae) / rq1Meta.paper_ols_mae * 100;
    right.innerHTML = `
      <div class="section">
        <div class="section-head"><span class="section-title">RQ1 Model Specification</span><span class="section-meta">${{m.code}}</span></div>
        <div class="spec-card">
          <div class="zone-header">
            <div>
              <div class="zone-title">${{m.name}}</div>
              <div class="zone-sub">Non-zero coefficients: ${{m.active}} / ${{m.total}} · Residual Q-Q R² ${{m.qq_r2.toFixed(4)}}</div>
            </div>
            <span class="state-badge ${{m.rv1 === 0 && m.rv2 === 0 ? 'keep' : 'prune'}}">${{m.rv1 === 0 && m.rv2 === 0 ? 'rv1=rv2=0.0' : 'NOISE KEPT'}}</span>
          </div>
          <div class="kpi-grid">
            <div class="kpi-box"><div class="kpi-label">Wh-Scale Test R²</div><div class="kpi-val teal">${{m.wh_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Log1p-Scale Test R²</div><div class="kpi-val">${{m.log_r2 === null ? '—' : m.log_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Test MAE (Wh)</div><div class="kpi-val">${{m.mae.toFixed(2)}} W</div></div>
            <div class="kpi-box"><div class="kpi-label">Test RMSE (Wh)</div><div class="kpi-val">${{m.rmse.toFixed(2)}} W</div></div>
          </div>
          <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
            Candanedo et al. (2017) used the Boruta RF wrapper to drop the synthetic noise variables <code>rv1, rv2</code> and reported OLS Test R² = ${{rq1Meta.paper_ols_r2.toFixed(2)}} (MAE = ${{rq1Meta.paper_ols_mae.toFixed(2)}} Wh). With the α grid used in the pipeline tournament, LassoCV sets <code>rv1 = rv2 = 0</code> in ${{zeroedCodes.join(' and ')}}; with a wider α grid (Exp1) it keeps a tiny <code>rv1 = ${{rq1Meta.exp1_lasso_rv1}}</code>. The MAE drop to ${{rq1Meta.p14_mae.toFixed(2)}} Wh (${{maeCut.toFixed(1)}}%) comes from the Log1p target, not the L1 penalty: plain OLS on Log1p (P13) reaches ${{rq1Meta.p13_mae.toFixed(2)}} Wh.
          </div>
        </div>
      </div>
    `;
  }} else if (p3Layer === 'rq2') {{
    const rows = DATA.phase3.rq2_leakage.split_comparison.map((m, i) => `
      <div class="bar-row ${{i === selectedRqIdx ? 'selected' : ''}}" style="grid-template-columns: 230px 1fr 140px;" onclick="selectP3Idx(${{i}})">
        <div>
          <div style="font-weight:600; font-size:12px;">${{m.model}}</div>
          <div class="mono" style="font-size:10.5px; color:var(--ink-muted);">Random Train R²: ${{m.rand_train_r2.toFixed(2)}} → Test: ${{m.rand_test_r2.toFixed(2)}}</div>
        </div>
        <div style="display:flex; flex-direction:column; gap:4px;">
          <div class="attr-track" style="height:6px;"><div class="attr-fill" style="width:${{Math.max(5, m.rand_test_r2 * 100)}}%; background:#0d9488;"></div></div>
          <div class="attr-track" style="height:6px;"><div class="attr-fill" style="width:${{Math.max(4, Math.max(0, m.chrono_test_r2) * 100)}}%; background:${{m.chrono_test_r2 < 0 ? '#dc2626' : '#111110'}};"></div></div>
        </div>
        <div class="mono" style="text-align:right; font-size:11px;">
          <div>Rand: <strong>${{m.rand_test_r2.toFixed(3)}}</strong></div>
          <div style="color:${{m.chrono_test_r2 < 0 ? '#dc2626' : 'var(--ink)'}};">Chrono: <strong>${{m.chrono_test_r2.toFixed(3)}}</strong></div>
        </div>
      </div>
    `).join('');

    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">RQ2 · The Interpolation Leakage Mechanism: Random 75/25 vs. Strict Chronological Split</div>
            <div class="chart-sub">Why deep unregularized trees memorize linearly interpolated hourly airport weather (Press_mm_hg + NSM) under random splitting.</div>
          </div>
          <span class="state-badge keep">${{leak.neighbor_pct.toFixed(2)}}% ±10m NEIGHBORS</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px; margin-top:8px;">${{rows}}</div>
        <div style="padding:12px; border-radius:7px; background:var(--surface-muted); border:1px solid var(--border); font-size:12px; color:var(--ink-secondary);">
          <strong>Timestamp Lookup Proof:</strong> Predicting the exact chronological index from <code>(Press_mm_hg, T_out, RH_out, Tdewpoint, NSM)</code> achieves <strong>R² = ${{leak.date_lookup_r2_random.toFixed(4)}}</strong> under the paper's 75/25 random split vs. <strong>R² = ${{leak.date_lookup_r2_chrono.toFixed(2)}}</strong> under a strict chronological split.
        </div>
        <div style="font-size:11.5px; color:var(--ink-muted);">
          Each row is the same model and feature set evaluated on both splits; all R² and RMSE values are on the Wh scale. For reference, Candanedo et al. (2017) reported Train R² ${{leak.paper_gbm_train_r2.toFixed(2)}} / Test R² ${{leak.paper_gbm_test_r2.toFixed(2)}} for their ${{leak.paper_gbm_trees.toLocaleString('en-US')}}-tree GBM on a random split. Chronological tree R² values near zero vary in sign across library versions and should be read as ≈ 0.
        </div>
      </div>
    `;
    const m = DATA.phase3.rq2_leakage.split_comparison[selectedRqIdx] || DATA.phase3.rq2_leakage.split_comparison[0];
    const acHtml = leak.autocorr.map((a) => `
      <div style="display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid var(--border); font-size:11.5px;">
        <span>${{a.feature}}</span>
        <strong class="mono">${{a.lag1.toFixed(5)}}</strong>
      </div>
    `).join('');
    right.innerHTML = `
      <div class="section">
        <div class="section-head"><span class="section-title">Split Stress-Test Spec</span><span class="section-meta">RQ2</span></div>
        <div class="spec-card">
          <div class="zone-title" style="font-size:15px;">${{m.model}}</div>
          <div class="kpi-grid">
            <div class="kpi-box"><div class="kpi-label">Random Train R²</div><div class="kpi-val">${{m.rand_train_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Random Overfit Gap</div><div class="kpi-val">${{(m.rand_train_r2 - m.rand_test_r2).toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Random Test R²</div><div class="kpi-val teal">${{m.rand_test_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Random RMSE</div><div class="kpi-val">${{m.rand_rmse.toFixed(2)}} W</div></div>
            <div class="kpi-box"><div class="kpi-label">Chrono Test R²</div><div class="kpi-val">${{m.chrono_test_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Chrono RMSE</div><div class="kpi-val">${{m.chrono_rmse.toFixed(2)}} W</div></div>
          </div>
        </div>
      </div>
      <div class="section">
        <div class="section-head"><span class="section-title">10-Min Lag-1 Autocorrelation</span><span class="section-meta">r(t, t-10m)</span></div>
        <div>${{acHtml}}</div>
      </div>
    `;
  }} else {{
    const rows = DATA.phase3.rq3_ablation.map((s, i) => `
      <div class="bar-row ${{i === selectedRqIdx ? 'selected' : ''}}" style="grid-template-columns: 225px 1fr 125px;" onclick="selectP3Idx(${{i}})">
        <div>
          <div style="font-weight:600; font-size:12px;">${{s.subset}}</div>
          <div style="font-size:10.5px; color:var(--ink-muted);">${{s.features}}</div>
        </div>
        <div class="attr-track" style="height:8px;">
          <div class="attr-fill" style="width:${{(s.xgb_r2 / 0.62) * 100}}%; background:#0d9488;"></div>
        </div>
        <div class="mono" style="text-align:right; font-size:11.5px;">
          <strong>R² ${{s.xgb_r2.toFixed(4)}}</strong> · ${{s.xgb_rmse.toFixed(1)}}W
        </div>
      </div>
    `).join('');

    board.innerHTML = `
      <div class="chart-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
          <div>
            <div class="chart-title">RQ3 · Predictor Subset Ablation Study (Replicating &amp; Extending Table 6)</div>
            <div class="chart-sub">Evaluating XGBoost and LassoCV across 4 hardware subsets to verify sub-meter independence and indoor WSN value.</div>
          </div>
          <span class="state-badge keep">LIGHTS SUB-METER OPTIONAL</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px; margin-top:8px;">${{rows}}</div>
      </div>
    `;
    const s = DATA.phase3.rq3_ablation[selectedRqIdx] || DATA.phase3.rq3_ablation[0];
    right.innerHTML = `
      <div class="section">
        <div class="section-head"><span class="section-title">Subset Specification</span><span class="section-meta">TABLE 6</span></div>
        <div class="spec-card">
          <div class="zone-title" style="font-size:15px;">${{s.subset}}</div>
          <div class="zone-sub">${{s.features}}</div>
          <div class="kpi-grid">
            <div class="kpi-box"><div class="kpi-label">Our XGB Test R²</div><div class="kpi-val teal">${{s.xgb_r2.toFixed(4)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">Our XGB RMSE</div><div class="kpi-val">${{s.xgb_rmse.toFixed(2)}} W</div></div>
            <div class="kpi-box"><div class="kpi-label">2017 GBM R²</div><div class="kpi-val">${{s.paper_gbm_r2.toFixed(2)}}</div></div>
            <div class="kpi-box"><div class="kpi-label">2017 GBM RMSE</div><div class="kpi-val">${{s.paper_gbm_rmse.toFixed(2)}} W</div></div>
          </div>
          <div style="font-size:12px; color:var(--ink-secondary); line-height:1.5;">
            <strong>Physical Takeaway:</strong> Removing the invasive <code>lights</code> electrical sub-meter changes XGBoost Test R² by only ${{fmtSigned(noLightsDelta, 4)}} (${{abl[0].xgb_r2.toFixed(4)}} → ${{abl[1].xgb_r2.toFixed(4)}}, random split). Indoor ZigBee WSN + Time Only (S3: R² ${{abl[2].xgb_r2.toFixed(4)}}) beats Airport Weather + Time Only (S4: R² ${{abl[3].xgb_r2.toFixed(4)}}; 2017 GBM ${{abl[3].paper_gbm_r2.toFixed(2)}}). LassoCV (Log1p fit) for this subset: Wh R² ${{s.lasso_wh_r2.toFixed(4)}}, Log1p R² ${{s.lasso_log_r2.toFixed(4)}}, MAE ${{s.lasso_mae.toFixed(2)}} Wh. Chronological XGBoost R² here is ${{s.xgb_chrono_r2.toFixed(4)}} (≈ 0, within run-to-run noise).
          </div>
        </div>
      </div>
    `;
  }}
}}
function setP3Layer(l) {{ p3Layer = l; selectedRqIdx = 0; renderView3(); }}
function selectP3Idx(i) {{ selectedRqIdx = i; renderView3(); }}

/* ==========================================================================
   VIEW 4: 3D HOUSE & SENSOR PRUNING (PHASE 4 / RQ4)
   ========================================================================== */
function renderView4() {{
  const left = document.getElementById('left-dynamic-controls');
  const right = document.getElementById('right-dynamic-panel');

  left.innerHTML = `
    <div class="section" style="padding-top:16px; border-top:1px solid var(--border);">
      <div class="section-head">
        <span class="section-title">Analysis Layer</span>
        <span class="section-meta" id="layer-tag">RQ4</span>
      </div>
      <div class="layer-list">
        <button class="layer-btn ${{scenario === 'optimal3' ? 'active' : ''}}" id="btn-optimal3" onclick="setScenario('optimal3')">
          <span class="layer-name">Pareto Optimal Pruning</span>
          <span class="layer-sub">k = 3</span>
        </button>
        <button class="layer-btn ${{scenario === 'full9' ? 'active' : ''}}" id="btn-full9" onclick="setScenario('full9')">
          <span class="layer-name">Full WSN SHAP Density</span>
          <span class="layer-sub">k = 9</span>
        </button>
        <button class="layer-btn ${{scenario === 'surge' ? 'active' : ''}}" id="btn-surge" onclick="setScenario('surge')">
          <span class="layer-name">Evening Peak Surge</span>
          <span class="layer-sub">900 Wh</span>
        </button>
        <button class="layer-btn ${{scenario === 'night' ? 'active' : ''}}" id="btn-night" onclick="setScenario('night')">
          <span class="layer-name">Night Standby Baseload</span>
          <span class="layer-sub">20 Wh</span>
        </button>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <span class="section-title">Sensor Budget</span>
        <span class="section-meta" id="lbl-k">3 of 9 Active</span>
      </div>

      <div class="slider-block">
        <div class="slider-row">
          <span>Active ZigBee Nodes (k)</span>
          <strong id="lbl-k-pruned">6 Pruned</strong>
        </div>
        <input type="range" id="slider-k" min="1" max="9" step="1" value="${{activeK}}" oninput="onKChange(this.value)" />
      </div>

      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Cost Saved</div>
          <div class="kpi-val teal" id="kpi-saved">66.7%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">R² Retained</div>
          <div class="kpi-val" id="kpi-r2ret">{top3_info["env_r2_retained_pct"]:.1f}%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Test R²</div>
          <div class="kpi-val" id="kpi-r2">{top3_info["env_test_r2"]:.4f}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Test RMSE</div>
          <div class="kpi-val" id="kpi-rmse">{top3_info["env_test_rmse"]:.1f} Wh</div>
        </div>
      </div>

      <div class="curve-card">
        <div class="curve-head">
          <span>ACCURACY RETENTION</span>
          <span class="mono" id="spark-readout">k=3 · {top3_info["env_r2_retained_pct"]:.1f}%</span>
        </div>
        <svg id="paretoSvg" viewBox="0 0 240 64" width="100%" height="64" style="display:block; overflow:visible;"></svg>
      </div>
    </div>
  `;

  right.innerHTML = `
    <div class="section">
      <div class="section-head">
        <span class="section-title">Zone Specification</span>
        <span class="section-meta" id="spec-rank">RANK #1</span>
      </div>
      <div class="spec-card" id="room-inspector"></div>
    </div>

    <div class="section" style="flex:1;">
      <div class="section-head">
        <span class="section-title">All 9 ZigBee Zones</span>
        <span class="section-meta">TreeSHAP %</span>
      </div>
      <div class="rank-list" id="room-list-container"></div>
    </div>
  `;

  updateKPIs();
  selectRoom(selectedRoomId);
}}

function project3D(x, y, z, cx, cy) {{
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const x1 = x * cosY - z * sinY;
  const z1 = x * sinY + z * cosY;
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const y2 = y * cosP - z1 * sinP;
  const z2 = y * sinP + z1 * cosP;
  const fov = 32.0 / (32.0 + z2 * 0.11);
  return {{
    sx: cx + x1 * zoom * fov,
    sy: cy - y2 * zoom * fov,
    depth: z2
  }};
}}

function drawArchitecturalBase(cx, cy) {{
  ctx.save();
  const yGrid = -1.72;
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.045)';
  for (let gx = -6; gx <= 6; gx += 1.5) {{
    const p0 = project3D(gx, yGrid, -4.5, cx, cy);
    const p1 = project3D(gx, yGrid, 4.5, cx, cy);
    ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
  }}
  for (let gz = -4.5; gz <= 4.5; gz += 1.5) {{
    const p0 = project3D(-6, yGrid, gz, cx, cy);
    const p1 = project3D(6, yGrid, gz, cx, cy);
    ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
  }}

  [[-1.6, 'LEVEL 01 · GROUND'], [0.45 * floorExplode, 'LEVEL 02 · UPPER']].forEach(([ySlab, label]) => {{
    const sc = [
      project3D(-4.35, ySlab, -3.45, cx, cy),
      project3D(4.45, ySlab, -3.45, cx, cy),
      project3D(4.45, ySlab, 3.45, cx, cy),
      project3D(-4.35, ySlab, 3.45, cx, cy)
    ];
    ctx.beginPath();
    ctx.moveTo(sc[0].sx, sc[0].sy);
    for (let i = 1; i < 4; i++) ctx.lineTo(sc[i].sx, sc[i].sy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.65)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.12)';
    ctx.lineWidth = 1;
    ctx.stroke();

    const lp = project3D(4.65, ySlab, 3.45, cx, cy);
    ctx.fillStyle = '#8c8c85';
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(label, lp.sx + 6, lp.sy + 3);
  }});
  ctx.restore();
}}

function getRoomStyle(room, isKept, isSel) {{
  if (scenario === 'optimal3') {{
    if (isKept) {{
      return {{
        floorFill: isSel ? 'rgba(13, 148, 136, 0.30)' : 'rgba(13, 148, 136, 0.20)',
        wallFill: isSel ? 'rgba(13, 148, 136, 0.16)' : 'rgba(13, 148, 136, 0.10)',
        topFill: isSel ? 'rgba(13, 148, 136, 0.22)' : 'rgba(13, 148, 136, 0.14)',
        stroke: isSel ? '#111110' : '#0d9488',
        lineWidth: isSel ? 2.0 : 1.35,
        dashed: false
      }};
    }}
    return {{
      floorFill: 'rgba(220, 220, 214, 0.30)',
      wallFill: 'rgba(235, 235, 230, 0.16)',
      topFill: 'rgba(235, 235, 230, 0.22)',
      stroke: isSel ? '#111110' : '#b8b8b0',
      lineWidth: isSel ? 1.8 : 0.85,
      dashed: !isSel
    }};
  }}
  if (scenario === 'full9') {{
    const t = Math.min(1, Math.max(0, (room.tree_shap_share - 6) / 12.5));
    return {{
      floorFill: `rgba(13, 148, 136, ${{(0.10 + 0.34 * t).toFixed(2)}})`,
      wallFill: `rgba(13, 148, 136, ${{(0.05 + 0.18 * t).toFixed(2)}})`,
      topFill: `rgba(13, 148, 136, ${{(0.08 + 0.22 * t).toFixed(2)}})`,
      stroke: isSel ? '#111110' : '#0d9488',
      lineWidth: isSel ? 2.0 : 1.2,
      dashed: false
    }};
  }}
  if (scenario === 'surge') {{
    const isHot = (room.id === 3 || room.id === 1 || room.id === 2);
    return {{
      floorFill: isHot ? 'rgba(220, 38, 38, 0.22)' : 'rgba(217, 119, 6, 0.10)',
      wallFill: isHot ? 'rgba(220, 38, 38, 0.11)' : 'rgba(217, 119, 6, 0.05)',
      topFill: isHot ? 'rgba(220, 38, 38, 0.15)' : 'rgba(217, 119, 6, 0.08)',
      stroke: isSel ? '#111110' : (isHot ? '#dc2626' : '#d97706'),
      lineWidth: isSel ? 2.0 : 1.3,
      dashed: false
    }};
  }}
  return {{
    floorFill: 'rgba(2, 132, 199, 0.15)',
    wallFill: 'rgba(2, 132, 199, 0.07)',
    topFill: 'rgba(2, 132, 199, 0.10)',
    stroke: isSel ? '#111110' : '#0284c7',
    lineWidth: isSel ? 2.0 : 1.1,
    dashed: false
  }};
}}

let projectedCenters = [];

function drawRoomVolume(room, cx, cy) {{
  const isKept = room.rank <= activeK;
  const isSel = room.id === selectedRoomId;
  const yBase = (room.floor === 1) ? -1.6 : (0.45 * floorExplode);
  const yTop = yBase + room.h * 0.84;
  const x0 = room.x - room.w / 2, x1 = room.x + room.w / 2;
  const z0 = room.z - room.d / 2, z1 = room.z + room.d / 2;

  const corners = [
    project3D(x0, yBase, z0, cx, cy), project3D(x1, yBase, z0, cx, cy),
    project3D(x1, yBase, z1, cx, cy), project3D(x0, yBase, z1, cx, cy),
    project3D(x0, yTop, z0, cx, cy),  project3D(x1, yTop, z0, cx, cy),
    project3D(x1, yTop, z1, cx, cy),  project3D(x0, yTop, z1, cx, cy)
  ];

  const faces = [
    {{ idx: [0, 1, 2, 3], kind: 'floor' }},
    {{ idx: [0, 1, 5, 4], kind: 'wall' }},
    {{ idx: [2, 3, 7, 6], kind: 'wall' }},
    {{ idx: [1, 2, 6, 5], kind: 'wall' }},
    {{ idx: [0, 3, 7, 4], kind: 'wall' }},
    {{ idx: [4, 5, 6, 7], kind: 'top' }}
  ];

  const style = getRoomStyle(room, isKept, isSel);
  faces.sort((a, b) => {{
    const da = (corners[a.idx[0]].depth + corners[a.idx[1]].depth + corners[a.idx[2]].depth + corners[a.idx[3]].depth) / 4;
    const db = (corners[b.idx[0]].depth + corners[b.idx[1]].depth + corners[b.idx[2]].depth + corners[b.idx[3]].depth) / 4;
    return db - da;
  }});

  ctx.save();
  faces.forEach((f) => {{
    ctx.beginPath();
    ctx.moveTo(corners[f.idx[0]].sx, corners[f.idx[0]].sy);
    for (let i = 1; i < 4; i++) ctx.lineTo(corners[f.idx[i]].sx, corners[f.idx[i]].sy);
    ctx.closePath();
    ctx.fillStyle = f.kind === 'floor' ? style.floorFill : (f.kind === 'top' ? style.topFill : style.wallFill);
    ctx.fill();
    ctx.lineWidth = style.lineWidth;
    ctx.strokeStyle = style.stroke;
    ctx.setLineDash(style.dashed ? [3, 3] : []);
    ctx.stroke();
  }});
  ctx.restore();

  const floorPt = project3D(room.x, yBase + 0.14, room.z, cx, cy);
  const pinTop = project3D(room.x, yTop + 0.36, room.z, cx, cy);
  projectedCenters.push({{ id: room.id, sx: floorPt.sx, sy: floorPt.sy, pinX: pinTop.sx, pinY: pinTop.sy, isKept }});

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(floorPt.sx, floorPt.sy);
  ctx.lineTo(pinTop.sx, pinTop.sy);
  ctx.strokeStyle = isKept ? '#0d9488' : '#b8b8b0';
  ctx.lineWidth = 1;
  ctx.stroke();

  if (isKept) {{
    ctx.beginPath();
    ctx.arc(floorPt.sx, floorPt.sy, 8, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(13, 148, 136, 0.18)';
    ctx.fill();
  }}
  ctx.beginPath();
  ctx.arc(floorPt.sx, floorPt.sy, isKept ? 4.2 : 3.0, 0, Math.PI * 2);
  ctx.fillStyle = isKept ? '#0d9488' : '#a1a19a';
  ctx.fill();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  const nameTxt = `T${{room.id}} ${{room.name}}`;
  const valTxt = `${{room.tree_shap_share.toFixed(1)}}%`;
  ctx.font = '500 11px "Inter", -apple-system, sans-serif';
  const w1 = ctx.measureText(nameTxt).width;
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  const w2 = ctx.measureText(valTxt).width;
  const boxW = w1 + w2 + 20, boxH = 22;
  const bx = pinTop.sx - boxW / 2, by = pinTop.sy - boxH - 2;

  ctx.fillStyle = isSel ? '#111110' : (isKept ? '#ffffff' : 'rgba(255, 255, 255, 0.78)');
  ctx.strokeStyle = isSel ? '#111110' : (isKept ? '#0d9488' : '#d4d4ce');
  ctx.lineWidth = isSel ? 1.5 : 1;
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 5);
  ctx.fill();
  ctx.stroke();

  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.font = '500 11px "Inter", -apple-system, sans-serif';
  ctx.fillStyle = isSel ? '#ffffff' : (isKept ? '#111110' : '#8c8c85');
  ctx.fillText(nameTxt, bx + 7, by + boxH / 2);

  ctx.textAlign = 'right';
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  ctx.fillStyle = isSel ? '#5eead4' : (isKept ? '#0f766e' : '#a1a19a');
  ctx.fillText(valTxt, bx + boxW - 7, by + boxH / 2);
  ctx.restore();
}}

canvas.addEventListener('click', (e) => {{
  if (currentView !== 'p4') return;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let bestId = null, bestDist = 44;
  projectedCenters.forEach((p) => {{
    const d = Math.min(Math.hypot(p.sx - mx, p.sy - my), Math.hypot(p.pinX - mx, (p.pinY - 12) - my));
    if (d < bestDist) {{ bestDist = d; bestId = p.id; }}
  }});
  if (bestId !== null) selectRoom(bestId);
}});

function renderLoop() {{
  if (currentView === 'p4') {{
    const w = canvas.clientWidth, h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    const cx = w * 0.5, cy = h * 0.54;

    drawArchitecturalBase(cx, cy);
    const cPos = project3D(0.0, -1.46, 0.0, cx, cy);

    const sortedRooms = [...DATA.rooms].sort((a, b) => {{
      const ya = (a.floor === 1) ? -1.6 : (0.45 * floorExplode);
      const yb = (b.floor === 1) ? -1.6 : (0.45 * floorExplode);
      return project3D(b.x, yb, b.z, cx, cy).depth - project3D(a.x, ya, a.z, cx, cy).depth;
    }});

    projectedCenters = [];
    sortedRooms.forEach((r) => drawRoomVolume(r, cx, cy));

    ctx.save();
    projectedCenters.forEach((p) => {{
      if (!p.isKept) return;
      ctx.beginPath();
      ctx.moveTo(cPos.sx, cPos.sy);
      ctx.lineTo(p.sx, p.sy);
      ctx.strokeStyle = 'rgba(13, 148, 136, 0.40)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
    }});
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(cPos.sx, cPos.sy, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#111110';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = '600 9px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('C', cPos.sx, cPos.sy);
    ctx.restore();
  }}
  requestAnimationFrame(renderLoop);
}}

function renderParetoSparkline() {{
  const svg = document.getElementById('paretoSvg');
  if (!svg) return;
  const w = 240, h = 64, padL = 22, padR = 8, padT = 8, padB = 16;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const minY = 86, maxY = 101;
  const pts = DATA.pareto.map((p) => {{
    const x = padL + ((p.k - 1) / 8) * plotW;
    const y = padT + (1 - (p.env_r2_retained_pct - minY) / (maxY - minY)) * plotH;
    return {{ k: p.k, x, y }};
  }});
  const poly = pts.map((p) => `${{p.x.toFixed(1)}},${{p.y.toFixed(1)}}`).join(' ');
  let html = `
    <line x1="${{padL}}" y1="${{padT + plotH}}" x2="${{w - padR}}" y2="${{padT + plotH}}" stroke="#e6e6e2" stroke-width="1" />
    <text x="${{padL - 4}}" y="${{padT + 5}}" text-anchor="end" font-size="8.5" font-family="monospace" fill="#8c8c85">100%</text>
    <text x="${{padL - 4}}" y="${{padT + plotH}}" text-anchor="end" font-size="8.5" font-family="monospace" fill="#8c8c85">88%</text>
    <polyline fill="none" stroke="#8c8c85" stroke-width="1.3" points="${{poly}}" />
  `;
  pts.forEach((p) => {{
    const isCur = p.k === Number(activeK);
    html += `
      <circle cx="${{p.x.toFixed(1)}}" cy="${{p.y.toFixed(1)}}" r="${{isCur ? 4.2 : 2.2}}" fill="${{isCur ? '#0d9488' : '#b8b8b0'}}" stroke="${{isCur ? '#ffffff' : 'none'}}" stroke-width="1.2" />
      <text x="${{p.x.toFixed(1)}}" y="${{h - 2}}" text-anchor="middle" font-size="8.5" font-family="monospace" font-weight="${{isCur ? '700' : '400'}}" fill="${{isCur ? '#111110' : '#8c8c85'}}">${{p.k}}</text>
    `;
  }});
  svg.innerHTML = html;
  const cur = DATA.pareto.find((x) => x.k === Number(activeK));
  document.getElementById('spark-readout').textContent = `k=${{activeK}} · ${{cur.env_r2_retained_pct.toFixed(1)}}%`;
}}

function updateKPIs() {{
  const p = DATA.pareto.find((x) => x.k === Number(activeK));
  const pruned = 9 - activeK;
  const elK = document.getElementById('lbl-k');
  if (!elK) return;
  elK.textContent = `${{activeK}} of 9 Active`;
  document.getElementById('lbl-k-pruned').textContent = `${{pruned}} Pruned`;
  document.getElementById('kpi-saved').textContent = `${{p.hardware_saved_pct.toFixed(1)}}%`;
  document.getElementById('kpi-r2ret').textContent = `${{p.env_r2_retained_pct.toFixed(1)}}%`;
  document.getElementById('kpi-r2').textContent = p.env_test_r2.toFixed(4);
  document.getElementById('kpi-rmse').textContent = `${{p.env_test_rmse.toFixed(1)}} Wh`;
  renderParetoSparkline();
}}

function renderRoomList() {{
  const container = document.getElementById('room-list-container');
  if (!container) return;
  container.innerHTML = '';
  [...DATA.rooms].sort((a, b) => a.rank - b.rank).forEach((r) => {{
    const isKept = r.rank <= activeK;
    const div = document.createElement('div');
    div.className = 'rank-item' + (r.id === selectedRoomId ? ' selected' : '');
    div.onclick = () => selectRoom(r.id);
    const barW = Math.round((r.tree_shap_share / 19.0) * 100);
    div.innerHTML = `
      <span class="mono" style="color:var(--ink-muted); font-size:11.5px;">#${{r.rank}}</span>
      <div style="overflow:hidden;">
        <div style="font-weight:500; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${{r.name}}</div>
        <div class="mono" style="font-size:10.5px; color:var(--ink-muted);">${{r.code}} · ${{r.exterior ? 'EXT' : 'L0' + r.floor}}</div>
      </div>
      <div>
        <div class="mini-bar"><div class="mini-fill" style="width:${{barW}}%; background:${{isKept ? '#0d9488' : '#b8b8b0'}};"></div></div>
      </div>
      <span class="mono" style="text-align:right; font-size:11.5px; font-weight:${{isKept ? '600' : '400'}}; color:${{isKept ? 'var(--ink)' : 'var(--ink-muted)'}};">${{r.tree_shap_share.toFixed(1)}}%</span>
    `;
    container.appendChild(div);
  }});
}}

function selectRoom(id) {{
  selectedRoomId = id;
  const r = DATA.rooms.find((x) => x.id === id);
  const isKept = r.rank <= activeK;
  const rankEl = document.getElementById('spec-rank');
  if (!rankEl) return;

  if (scenario === 'surge' || scenario === 'night') {{
    const loc = scenario === 'surge' ? DATA.local_explanations.surge_case : DATA.local_explanations.night_case;
    rankEl.textContent = scenario === 'surge' ? 'PEAK SURGE XAI' : 'NIGHT BASELOAD XAI';
    const barsHtml = loc.top_drivers.slice(0, 6).map((d) => {{
      const isPos = d.shap_wh >= 0;
      const wPct = Math.min(100, Math.abs(d.shap_wh) * 1.4);
      return `
        <div class="attr-row">
          <div class="attr-lbl">
            <span class="mono" style="font-size:10.5px;">${{d.feature}} (${{Number(d.value).toFixed(1)}})</span>
            <strong class="mono" style="color:${{isPos ? '#dc2626' : '#0284c7'}};">${{isPos ? '+' : ''}}${{d.shap_wh.toFixed(1)}} Wh</strong>
          </div>
          <div class="attr-track"><div class="attr-fill" style="width:${{wPct}}%; background:${{isPos ? '#dc2626' : '#0284c7'}};"></div></div>
        </div>
      `;
    }}).join('');

    document.getElementById('room-inspector').innerHTML = `
      <div class="zone-header">
        <div>
          <div class="zone-title">Actual: ${{loc.actual_wh.toFixed(0)}} Wh</div>
          <div class="zone-sub">${{loc.timestamp}} · Pred: ${{loc.predicted_wh.toFixed(1)}} Wh (Base: ${{DATA.local_explanations.base_value_wh.toFixed(1)}}W)</div>
        </div>
        <span class="state-badge keep">LOCAL WATERFALL</span>
      </div>
      <div class="attr-bars">${{barsHtml}}</div>
      <div style="font-size:11.5px; color:var(--ink-secondary);">
        Selected Room: <strong>${{r.name}} (${{r.code}})</strong> — TreeSHAP: ${{r.tree_shap_share.toFixed(1)}}%
      </div>
    `;
    renderRoomList();
    return;
  }}

  rankEl.textContent = `RANK #${{r.rank}} OF 9`;
  const tPct = Math.round((r.tree_shap_t / r.tree_shap_total) * 100);
  const rhPct = 100 - tPct;
  const chipsHtml = r.appliances.split(',').map((item) => `<span class="chip">${{item.trim()}}</span>`).join('');

  document.getElementById('room-inspector').innerHTML = `
    <div class="zone-header">
      <div>
        <div class="zone-title">${{r.name}}</div>
        <div class="zone-sub">${{r.code}} · ${{r.exterior ? 'Exterior (north facade)' : `Level 0${{r.floor}} (${{r.floor === 1 ? 'Ground' : 'Upper'}})`}}</div>
      </div>
      <span class="state-badge ${{isKept ? 'keep' : 'prune'}}">${{isKept ? 'ACTIVE' : 'PRUNED'}}</span>
    </div>

    <div class="attr-bars">
      <div class="attr-row">
        <div class="attr-lbl"><span>TreeSHAP Attribution</span><strong class="mono">${{r.tree_shap_share.toFixed(2)}}% (${{r.tree_shap_total.toFixed(2)}} Wh)</strong></div>
        <div class="attr-track"><div class="attr-fill" style="width:${{Math.min(100, r.tree_shap_share * 4.5)}}%;"></div></div>
      </div>
      <div class="attr-row">
        <div class="attr-lbl"><span>LinearSHAP Attribution</span><strong class="mono">${{r.linear_shap_share.toFixed(2)}}%</strong></div>
        <div class="attr-track"><div class="attr-fill" style="width:${{Math.min(100, r.linear_shap_share * 3.6)}}%; background:#111110;"></div></div>
      </div>
      <div class="attr-row">
        <div class="attr-lbl"><span>Sensor Channel Split</span><strong class="mono">T: ${{tPct}}% · RH: ${{rhPct}}%</strong></div>
        <div class="attr-track"><div class="attr-fill" style="width:${{tPct}}%; background:#0284c7;"></div></div>
      </div>
    </div>

    <div>
      <div style="font-size:10.5px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:var(--ink-muted); margin-bottom:6px;">
        Monitored Appliance Loads
      </div>
      <div class="appliance-chips">${{chipsHtml}}</div>
    </div>
  `;
  renderRoomList();
}}

function onKChange(val) {{
  activeK = Number(val);
  if (scenario === 'optimal3' || scenario === 'full9') {{
    scenario = activeK === 9 ? 'full9' : 'optimal3';
    const btnOpt = document.getElementById('btn-optimal3');
    const btnFull = document.getElementById('btn-full9');
    if (btnOpt) btnOpt.classList.toggle('active', activeK === 3);
    if (btnFull) btnFull.classList.toggle('active', activeK === 9);
    const tagEl = document.getElementById('layer-tag');
    if (tagEl) tagEl.textContent = activeK === 9 ? 'BASELINE' : `RQ4 · k=${{activeK}}`;
  }}
  updateKPIs();
  selectRoom(selectedRoomId);
}}

function setScenario(mode) {{
  scenario = mode;
  ['optimal3', 'full9', 'surge', 'night'].forEach((m) => {{
    const btn = document.getElementById('btn-' + m);
    if (btn) btn.classList.toggle('active', m === mode);
  }});
  const tagEl = document.getElementById('layer-tag');
  if (mode === 'optimal3') {{
    activeK = 3;
    document.getElementById('slider-k').value = 3;
    if (tagEl) tagEl.textContent = 'RQ4 · k=3';
    updateKPIs();
  }} else if (mode === 'full9') {{
    activeK = 9;
    document.getElementById('slider-k').value = 9;
    if (tagEl) tagEl.textContent = 'BASELINE';
    updateKPIs();
  }} else if (mode === 'surge') {{
    if (tagEl) tagEl.textContent = '15:40 PEAK';
  }} else {{
    if (tagEl) tagEl.textContent = '03:10 BASE';
  }}
  selectRoom(selectedRoomId);
}}

switchView('p0');
requestAnimationFrame(renderLoop);
</script>
</body>
</html>
"""
    with out_path.open("w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[INFO] Saved Interactive 3D Digital Twin HTML to {out_path}")


def main() -> None:
    """Build 2D spatial SHAP floor-plan heatmap and interactive 3D house digital twin."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)

    with LITERATURE_JSON.open("r", encoding="utf-8") as f:
        lit_data = json.load(f)
    with TOURNAMENT_JSON.open("r", encoding="utf-8") as f:
        tourn_data = json.load(f)

    generate_2d_floorplan_shap_heatmap(lit_data, FLOORPLAN_PNG)
    generate_interactive_3d_digital_twin_html(lit_data, tourn_data, DIGITAL_TWIN_HTML)


if __name__ == "__main__":
    main()

"""Build publication figures from the validated causal-evaluation outputs.

Every empirical figure exports its plotted source data and PDF/SVG/PNG versions.
No result values are entered manually in this script.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "experiments" / "results" / "causal_protocols"
OUT = ROOT / "figures"
DATA = OUT / "source_data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
METHOD_LABEL = {
    "ASOR_static": "Static ASOR",
    "R_corrected_fixedK": "Fixed-$K$ router",
    "FixedShare": "Fixed Share",
    "Persistence": "Last-winner persistence",
}
COLORS = {
    "ASOR_static": "#0072B2",
    "R_corrected_fixedK": "#009E73",
    "FixedShare": "#D55E00",
    "Persistence": "#CC79A7",
    "NP": "#0072B2", "PJM": "#E69F00", "BE": "#009E73",
    "FR": "#D55E00", "DE": "#7856A8",
}
MARKERS = {"ASOR_static": "o", "R_corrected_fixedK": "s", "FixedShare": "^", "Persistence": "D"}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.8,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.025,
})


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ["pdf", "svg"]:
        fig.savefig(OUT / f"{stem}.{suffix}")
    fig.savefig(OUT / f"{stem}.png", dpi=400)
    plt.close(fig)


def clean(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.16, 1.05, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")


def figure1() -> None:
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 3.7), sharex=True,
                             gridspec_kw={"hspace": 0.55})
    schedules = []
    for ax in axes:
        ax.set_xlim(-1, 51)
        ax.set_ylim(-0.1, 2.2)
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#777777")
        ax.set_xticks([0, 24, 48])
        ax.set_xticklabels(["$t$", "$t+24$", "$t+48$"])
        ax.tick_params(length=2.5)

    ax = axes[0]
    panel_label(ax, "a")
    ax.set_title("Invalid one-origin update for hourly forecasts ($H=24$)", loc="left", pad=4)
    ax.add_patch(Rectangle((1, 1.25), 23, 0.38, facecolor="#B8D8EA", edgecolor="#0072B2", linewidth=0.7))
    ax.text(12.5, 1.44, "complete target from origin $t$", ha="center", va="center", color="#164A63")
    ax.add_patch(Rectangle((2, 1.25), 22, 0.38, facecolor="#E64B3522", edgecolor="none"))
    ax.plot([1, 1], [0.72, 1.85], color="#333333", lw=0.8)
    ax.text(1, 0.52, "next forecast", ha="center", va="top")
    ax.add_patch(FancyArrowPatch((12.5, 1.2), (1.3, 0.82), arrowstyle="-|>", mutation_scale=8,
                                 connectionstyle="arc3,rad=0.2", color="#D55E00", lw=1.0))
    ax.text(7.5, 0.75, "uses 23 future labels", color="#B43C00", ha="center", va="bottom", fontweight="bold")
    ax.plot(24, 1.9, marker="v", color="#0072B2", ms=4)
    ax.text(24, 2.04, "target complete", ha="center", va="bottom", color="#0072B2")
    schedules.append({"panel": "a_invalid_hourly", "forecast_origin": 1, "used_target_origin": 0,
                      "target_complete_time": 24, "unavailable_hours_used": 23})

    ax = axes[1]
    panel_label(ax, "b")
    ax.set_title("Primary daily protocol: nonoverlapping targets, delay $d=1$", loc="left", pad=4)
    ax.add_patch(Rectangle((1, 1.25), 23, 0.38, facecolor="#B8D8EA", edgecolor="#0072B2", linewidth=0.7))
    ax.add_patch(Rectangle((25, 0.45), 23, 0.38, facecolor="#D9EDE4", edgecolor="#009E73", linewidth=0.7))
    ax.text(12.5, 1.44, "previous daily target", ha="center", va="center", color="#164A63")
    ax.text(36.5, 0.64, "next daily target", ha="center", va="center", color="#175B45")
    ax.plot([24, 24], [0.25, 1.9], color="#333333", lw=0.8)
    ax.text(24, 0.12, "issue next forecast", ha="center", va="top")
    ax.add_patch(FancyArrowPatch((20, 1.2), (23.6, 0.88), arrowstyle="-|>", mutation_scale=8,
                                 connectionstyle="arc3,rad=0.15", color="#009E73", lw=1.0))
    ax.text(16.5, 0.72, "legal update", color="#007A5A", ha="center", fontweight="bold")
    schedules.append({"panel": "b_daily", "forecast_origin": 24, "used_target_origin": 0,
                      "target_complete_time": 24, "unavailable_hours_used": 0})

    ax = axes[2]
    panel_label(ax, "c")
    ax.set_title("Hourly-delayed protocol: overlapping targets, delay $d=24$", loc="left", pad=4)
    ax.add_patch(Rectangle((1, 1.25), 23, 0.38, facecolor="#B8D8EA", edgecolor="#0072B2", linewidth=0.7))
    ax.add_patch(Rectangle((25, 0.45), 23, 0.38, facecolor="#D9EDE4", edgecolor="#009E73", linewidth=0.7))
    ax.text(12.5, 1.44, "target issued 24 origins earlier", ha="center", va="center", color="#164A63")
    ax.text(36.5, 0.64, "current 24-hour target", ha="center", va="center", color="#175B45")
    ax.plot([24, 24], [0.25, 1.9], color="#333333", lw=0.8)
    ax.text(24, 0.12, "hourly origin", ha="center", va="top")
    ax.add_patch(FancyArrowPatch((20, 1.2), (23.6, 0.88), arrowstyle="-|>", mutation_scale=8,
                                 connectionstyle="arc3,rad=0.15", color="#009E73", lw=1.0))
    ax.text(16.5, 0.72, "oldest complete block", color="#007A5A", ha="center", fontweight="bold")
    schedules.append({"panel": "c_hourly_delayed", "forecast_origin": 24, "used_target_origin": 0,
                      "target_complete_time": 24, "unavailable_hours_used": 0})
    axes[-1].set_xlabel("Physical time (hours relative to origin $t$)")
    pd.DataFrame(schedules).to_csv(DATA / "fig1_feedback_timing.csv", index=False)
    save(fig, "fig1_feedback_timing")


def figure2(summary: pd.DataFrame, intervals: pd.DataFrame) -> None:
    methods = list(METHOD_LABEL)
    learner = summary[(summary.protocol == "daily") & (summary.method == "LEAR")].set_index("market").test_mse_mean
    rows = []
    for method in methods:
        vals = summary[(summary.protocol == "daily") & (summary.method == method)].set_index("market").test_mse_mean
        for market in MARKETS:
            match = intervals[(intervals.protocol == "daily") & (intervals.market == market)
                              & (intervals.comparison == f"{method}-LEAR")]
            assert len(match) == 1
            interval = match.iloc[0]
            rows.append({"market": market, "method": method,
                         "relative_mse_percent": 100 * (vals[market] / learner[market] - 1),
                         "ci_low_percent": 100 * interval.block_ci_low / learner[market],
                         "ci_high_percent": 100 * interval.block_ci_high / learner[market],
                         "delta_mse": interval.delta_mse,
                         "lear_mse": learner[market]})
    data = pd.DataFrame(rows)
    data.to_csv(DATA / "fig2_daily_routing.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    clean(ax)
    ax.axhline(0, color="#333333", lw=0.8, zorder=1)
    offsets = np.linspace(-0.27, 0.27, len(methods))
    x = np.arange(len(MARKETS))
    for offset, method in zip(offsets, methods):
        part = data[data.method == method].set_index("market").loc[MARKETS]
        y = part.relative_mse_percent.to_numpy()
        low = y - part.ci_low_percent.to_numpy()
        high = part.ci_high_percent.to_numpy() - y
        ax.errorbar(x + offset, y, yerr=np.vstack([low, high]), fmt=MARKERS[method],
                    ms=4.1, mfc="white", mew=1.0, color=COLORS[method], lw=0.85,
                    elinewidth=0.75, capsize=2.0, capthick=0.7, label=METHOD_LABEL[method], zorder=3)
    ax.set_xticks(x, MARKETS)
    ax.set_ylabel("MSE difference from LEAR (%)")
    ax.set_xlabel("Electricity-price market")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.4, columnspacing=1.3)
    save(fig, "fig2_daily_routing")


def figure3(summary: pd.DataFrame) -> None:
    methods = ["ASOR_static", "R_corrected_fixedK", "FixedShare"]
    rows = []
    for protocol in ["daily", "hourly_delayed"]:
        learner = summary[(summary.protocol == protocol) & (summary.method == "LEAR")].set_index("market").test_mse_mean
        for method in methods:
            vals = summary[(summary.protocol == protocol) & (summary.method == method)].set_index("market").test_mse_mean
            for market in MARKETS:
                rows.append({"protocol": protocol, "market": market, "method": method,
                             "relative_mse_percent": 100 * (vals[market] / learner[market] - 1)})
    data = pd.DataFrame(rows)
    data.to_csv(DATA / "fig3_protocol_shift.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), sharey=True,
                             gridspec_kw={"wspace": 0.16})
    for index, (ax, method) in enumerate(zip(axes, methods)):
        clean(ax)
        ax.axhline(0, color="#555555", lw=0.7)
        for market in MARKETS:
            part = data[(data.method == method) & (data.market == market)].set_index("protocol").loc[["daily", "hourly_delayed"]]
            ax.plot([0, 1], part.relative_mse_percent, marker="o", ms=3.5, lw=1.05,
                    color=COLORS[market], label=market)
        ax.set_xticks([0, 1], ["Daily\n$d=1$", "Hourly\n$d=24$"])
        ax.set_xlim(-0.18, 1.18)
        ax.set_title(METHOD_LABEL[method], pad=5)
        ax.set_xlabel("Origin and feedback protocol")
        panel_label(ax, chr(ord("a") + index))
    axes[0].set_ylabel("MSE difference from LEAR (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.35, columnspacing=1.2)
    save(fig, "fig3_protocol_shift")


def figure4(diagnostics: pd.DataFrame) -> None:
    data = diagnostics[diagnostics.protocol == "daily"].set_index("market").loc[MARKETS].reset_index()
    data["fixed_share_leader_switch_percent"] = 100 * data.fixed_share_leader_switch_rate
    data["persistence_winner_switch_percent"] = 100 * data.persistence_winner_switch_rate
    data.to_csv(DATA / "fig4_aggregation_diagnostics.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw={"wspace": 0.34})
    x = np.arange(len(MARKETS))
    width = 0.34
    specs = [
        ("fixed_share_effective_experts", "Effective expert count", (0, 3.8), "#0072B2"),
        ("fixed_share_mean_max_weight", "Mean maximum weight", (0, 1.0), "#009E73"),
    ]
    for index, (ax, (column, ylabel, ylim, color)) in enumerate(zip(axes[:2], specs)):
        clean(ax)
        ax.bar(x, data[column], width=0.58, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xticks(x, MARKETS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Market")
        for xi, value in zip(x, data[column]):
            ax.text(xi, value + 0.035 * ylim[1], f"{value:.2f}", ha="center", va="bottom", fontsize=6.2)
        ax.text(-0.16, 1.14, chr(ord("a") + index), transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left")
    axes[0].text(0.98, 0.93, "Pool size: 21", transform=axes[0].transAxes, ha="right", va="top", color="#555555")

    ax = axes[2]
    clean(ax)
    ax.bar(x - width / 2, data.fixed_share_leader_switch_percent, width=width,
           color=COLORS["FixedShare"], label="Fixed Share leader", zorder=3)
    ax.bar(x + width / 2, data.persistence_winner_switch_percent, width=width,
           color=COLORS["Persistence"], label="Last realized winner", zorder=3)
    ax.set_xticks(x, MARKETS)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Adjacent-origin switch rate (%)")
    ax.set_xlabel("Market")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), handlelength=1.1)
    ax.text(-0.16, 1.14, "c", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")
    save(fig, "fig4_aggregation_diagnostics")


def main() -> None:
    summary = pd.read_csv(RESULT / "summary_by_protocol_market.csv")
    intervals = pd.read_csv(RESULT / "paired_block_bootstrap.csv")
    diagnostics = pd.read_csv(RESULT / "aggregation_diagnostics.csv")
    assert len(summary) == 130 and len(intervals) == 110 and len(diagnostics) == 10
    figure1()
    figure2(summary, intervals)
    figure3(summary)
    figure4(diagnostics)
    manifest = {
        "source": str(RESULT),
        "figures": ["fig1_feedback_timing", "fig2_daily_routing", "fig3_protocol_shift", "fig4_aggregation_diagnostics"],
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 400,
        "color_palette": "Okabe-Ito-derived colorblind-safe palette",
        "empirical_values_entered_manually": False,
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

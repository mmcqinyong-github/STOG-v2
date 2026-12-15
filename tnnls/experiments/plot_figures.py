"""Plot the manuscript figures from validated result tables.

Style: compact Nature-like layout, sans-serif fonts, colour-blind-safe palette,
no chartjunk, vector PDF/SVG and 400 dpi PNG. Empirical values are read from
the result CSV files; the timing schematic in Fig. 1 is drawn from protocol
constants. No empirical number is typed into this script by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "experiments" / "results" / "causal_protocols"
CROSS = ROOT / "experiments" / "results" / "cross_domain"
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
    "Persistence": "#B1589B",
    "NP": "#0072B2", "PJM": "#E69F00", "BE": "#009E73",
    "FR": "#D55E00", "DE": "#6A3D9A",
}
MARKERS = {"ASOR_static": "o", "R_corrected_fixedK": "s", "FixedShare": "^", "Persistence": "D"}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.3,
    "axes.labelsize": 7.6,
    "axes.titlesize": 7.8,
    "axes.linewidth": 0.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.dpi": 150,
})


def clean_axes(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D8D8D8", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, label, x=-0.14, y=1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8.6, fontweight="bold",
            va="bottom", ha="left")


def _clean_pdf(path: Path, title: str):
    """Set document properties and remove tool signatures from PDF metadata."""
    from pypdf import PdfReader, PdfWriter
    reader = PdfReader(str(path))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata({
        "/Title": title,
        "/Author": "Yong Qin; Xuwen Qin",
        "/Subject": "Timing Changes the Winner: A Feedback-Causal Evaluation of Adaptive Forecast Mixtures",
        "/Keywords": "delayed feedback; forecast combination; forecast mixtures; online learning",
        "/Creator": "Yong Qin",
        "/Producer": "Yong Qin",
    })
    with open(path, "wb") as fh:
        writer.write(fh)


def _clean_png(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        im.save(path, format="PNG", dpi=(400, 400))


def save(fig: plt.Figure, stem: str, title: str, dpi: int = 400) -> None:
    fig.savefig(OUT / f"{stem}.pdf", metadata={"Title": title, "Author": "Yong Qin; Xuwen Qin",
                                               "Subject": "Forecast aggregation under delayed feedback",
                                               "Keywords": "time series; forecast combination; delayed feedback",
                                               "Creator": "", "Producer": ""})
    fig.savefig(OUT / f"{stem}.svg", metadata={"Date": None, "Creator": None})
    fig.savefig(OUT / f"{stem}.png", dpi=dpi)
    plt.close(fig)
    _clean_pdf(OUT / f"{stem}.pdf", title)
    _clean_png(OUT / f"{stem}.png")
    svg_path = OUT / f"{stem}.svg"
    svg_text = svg_path.read_text(encoding="utf-8").replace("matplotlib.", "")
    svg_path.write_text(svg_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Fig. 1  Timing geometry schematic
# ---------------------------------------------------------------------------
def fig1():
    fig, axes = plt.subplots(3, 1, figsize=(7.05, 4.15), gridspec_kw={"hspace": 0.85})
    rows = []
    specs = [
        ("a", "Invalid one-origin update (hourly origins, $H=24$)", "invalid"),
        ("b", "Block-aligned protocol ($\\Delta=24$, $d=1$)", "aligned"),
        ("c", "Dense-delayed protocol ($\\Delta=1$, $d=24$)", "dense"),
    ]
    for ax, (lab, title, kind) in zip(axes, specs):
        ax.set_xlim(-2.5, 52)
        ax.set_ylim(-1.45, 1.45)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_position(("data", -1.42))
        ax.spines["bottom"].set_linewidth(0.6)
        ax.tick_params(axis="x", labelsize=6.8, length=2.4, pad=1.5)
        ax.set_xticks([0, 12, 24, 36, 48])
        panel_label(ax, lab, x=-0.055, y=0.98)
        ax.set_title(title, loc="left", x=0.02, pad=5.5, fontsize=7.8)

        if kind == "invalid":
            # target block issued at t=0 spans 0..24; at t=1 only hour 0..1 arrived
            ax.add_patch(Rectangle((1, 0.05), 23, 0.62, facecolor="#F6D5C8", edgecolor="#C4512D", lw=0.55, hatch="////"))
            ax.add_patch(Rectangle((0, 0.05), 1, 0.62, facecolor="#57B894", edgecolor="#1F7A5C", lw=0.55))
            ax.text(12.4, 0.36, "23 of 24 target hours not yet observed at $t+1$", ha="center", va="center",
                    fontsize=6.4, color="#7A2E14",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
            ax.annotate("", xy=(1.0, -0.08), xytext=(1.0, 0.03),
                        arrowprops=dict(arrowstyle="-|>", lw=0.75, color="#1F7A5C", mutation_scale=6))
            ax.text(1.0, -0.38, "update at $t+1$\nuses 1 label", ha="center", va="top", fontsize=6.4, color="#1F5E47")
            ax.annotate("", xy=(24, 0.72), xytext=(1, 0.72),
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#666666", ls=(0, (2, 1.5))))
            ax.plot([24], [0.78], marker="v", ms=4.2, color="#C4512D")
            ax.text(24, 0.92, "complete at $t+24$", ha="center", va="bottom", fontsize=6.3, color="#C4512D")
            ax.text(0, 1.05, "origin $t$", ha="left", va="bottom", fontsize=6.4, color="#333333")
            rows.append({"panel": "a_invalid", "forecast_origin": 0, "used_target_origin": 0,
                         "target_complete_time": 24, "unavailable_hours_used": 23})
        elif kind == "aligned":
            ax.add_patch(Rectangle((0, 0.05), 24, 0.62, facecolor="#CDE8DC", edgecolor="#1F7A5C", lw=0.55))
            ax.add_patch(Rectangle((24, 0.05), 24, 0.62, facecolor="#E7F1FA", edgecolor="#2B6FA3", lw=0.55))
            ax.text(12, 0.36, "previous target block (complete)", ha="center", va="center", fontsize=6.5, color="#14533C")
            ax.text(36, 0.36, "next target block", ha="center", va="center", fontsize=6.5, color="#1F4E73")
            ax.plot([24, 24], [-0.12, 0.82], color="#444444", lw=0.65)
            ax.text(24, -0.18, "issue forecast\n+ update from block 0–24", ha="center", va="top", fontsize=6.2, color="#333333")
            ax.annotate("", xy=(22.5, 0.05), xytext=(12, -0.35),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#1F7A5C", mutation_scale=6,
                                        connectionstyle="arc3,rad=-0.25"))
            ax.text(1.0, 1.05, "origin $t=24$", ha="left", va="bottom", fontsize=6.4, color="#333333")
            rows.append({"panel": "b_aligned", "forecast_origin": 24, "used_target_origin": 0,
                         "target_complete_time": 24, "unavailable_hours_used": 0})
        else:
            # overlapping hourly targets; at t=24 only block 0..24 complete
            ax.add_patch(Rectangle((0, 0.05), 24, 0.62, facecolor="#CDE8DC", edgecolor="#1F7A5C", lw=0.55))
            ax.add_patch(Rectangle((24, 0.05), 24, 0.62, facecolor="#F3F3F3", edgecolor="#8A8A8A", lw=0.55, hatch="..."))
            ax.add_patch(Rectangle((24, -1.22), 24, 0.32, facecolor="#FBE7D9", edgecolor="#C4512D", lw=0.5, hatch="///"))
            ax.text(12, 0.36, "oldest complete block (delay 24)", ha="center", va="center", fontsize=6.4, color="#14533C")
            ax.text(36, 0.36, "current target (incomplete)", ha="center", va="center", fontsize=6.4, color="#555555",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2))
            ax.text(36, -1.06, "overlapping 24-hour targets", ha="center", va="center", fontsize=6.0, color="#7A2E14",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))
            ax.plot([24, 24], [-0.15, 0.82], color="#444444", lw=0.65)
            ax.text(24, -0.18, "issue forecast at $t$\nfrom block $t-24$–$t$", ha="center", va="top", fontsize=6.2, color="#333333")
            ax.annotate("", xy=(23.2, 0.05), xytext=(14, -0.35),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#1F7A5C", mutation_scale=6,
                                        connectionstyle="arc3,rad=-0.25"))
            ax.text(1.0, 1.05, "origin $t$", ha="left", va="bottom", fontsize=6.4, color="#333333")
            rows.append({"panel": "c_dense", "forecast_origin": 24, "used_target_origin": 0,
                         "target_complete_time": 24, "unavailable_hours_used": 0})
    axes[-1].set_xlabel("Elapsed time from block origin (base steps, hours in the electricity-price study)", labelpad=1.5)
    fig.align_ylabels(axes)
    pd.DataFrame(rows).to_csv(DATA / "fig1_feedback_timing.csv", index=False)
    save(fig, "fig1_feedback_timing", "Fig. 1. Feedback timing geometries.")


# ---------------------------------------------------------------------------
# Fig. 2  Daily routing forest plot
# ---------------------------------------------------------------------------
def fig2():
    df = pd.read_csv(DATA / "fig2_daily_routing.csv")
    methods = ["ASOR_static", "R_corrected_fixedK", "FixedShare", "Persistence"]
    fig, ax = plt.subplots(figsize=(7.05, 2.9))
    y = {m: len(MARKETS) - 1 - i for i, m in enumerate(MARKETS)}
    offsets = {m: (i - 1.5) * 0.16 for i, m in enumerate(methods)}
    ax.axvline(0, color="#3A3A3A", lw=0.7, zorder=1)
    for method in methods:
        sub = df[df.method == method].set_index("market")
        for market in MARKETS:
            r = sub.loc[market]
            yy = y[market] + offsets[method]
            ax.plot([r.ci_low_percent, r.ci_high_percent], [yy, yy], color=COLORS[method], lw=0.8,
                    solid_capstyle="butt", zorder=2)
            ax.plot([r.ci_low_percent] * 2, [yy - 0.035, yy + 0.035], color=COLORS[method], lw=0.8)
            ax.plot([r.ci_high_percent] * 2, [yy - 0.035, yy + 0.035], color=COLORS[method], lw=0.8)
            ax.scatter(r.relative_mse_percent, yy, s=19, marker=MARKERS[method], color=COLORS[method],
                       edgecolor="white", linewidth=0.35, zorder=3)
    ax.set_yticks([y[m] for m in MARKETS])
    ax.set_yticklabels(MARKETS)
    ax.set_ylim(-0.55, len(MARKETS) - 0.45)
    ax.set_xlim(-48, 74)
    ax.set_xlabel("MSE difference from LEAR (%)")
    ax.tick_params(axis="y", length=0)
    clean_axes(ax, grid_axis="x")
    ax.axvspan(-48, 0, color="#EAF4EF", zorder=0)
    ax.text(-46, len(MARKETS) - 0.55, "lower MSE", ha="left", va="center", fontsize=6.2, color="#2F6B4F")
    ax.text(72, len(MARKETS) - 0.55, "higher MSE", ha="right", va="center", fontsize=6.2, color="#8A3C21")
    handles = [Line2D([0], [0], marker=MARKERS[m], color=COLORS[m], lw=0.9, ms=4.2,
                      mec="white", mew=0.35, label=METHOD_LABEL[m]) for m in methods]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
              columnspacing=1.3, handletextpad=0.5, borderaxespad=0.0)
    panel_label(ax, "a", x=-0.065, y=1.02)
    save(fig, "fig2_daily_routing", "Fig. 2. Daily-origin performance relative to LEAR.")


# ---------------------------------------------------------------------------
# Fig. 3  Protocol sensitivity
# ---------------------------------------------------------------------------
def fig3():
    df = pd.read_csv(DATA / "fig3_protocol_shift.csv")
    methods = [("ASOR_static", "Static ASOR"), ("R_corrected_fixedK", "Fixed-$K$ router"), ("FixedShare", "Fixed Share")]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.45), sharey=True, gridspec_kw={"wspace": 0.18})
    for ax, (method, title), lab in zip(axes, methods, ["a", "b", "c"]):
        ax.axhline(0, color="#3A3A3A", lw=0.6, zorder=1)
        for market in MARKETS:
            vals = [df[(df.protocol == p) & (df.method == method) & (df.market == market)].relative_mse_percent.iloc[0]
                    for p in ["daily", "hourly_delayed"]]
            ax.plot([0, 1], vals, color=COLORS[market], lw=1.15, marker="o", ms=3.0, mew=0.3, zorder=2)
            ax.scatter([0, 1], vals, color=COLORS[market], s=12, zorder=3, edgecolor="white", linewidth=0.35)
        ax.set_xlim(-0.12, 1.12)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Daily\n$\\Delta{=}24$\n$d{=}1$", "Hourly\n$\\Delta{=}1$\n$d{=}24$"], fontsize=6.4, linespacing=1.05)
        ax.set_ylim(-11.5, 28.5)
        ax.set_title(title, pad=4)
        clean_axes(ax, grid_axis="y")
        panel_label(ax, lab, x=-0.14 if lab == "a" else -0.08, y=1.03)
    axes[0].set_ylabel("MSE difference from LEAR (%)")
    handles = [Line2D([0], [0], color=COLORS[m], lw=1.2, marker="o", ms=3.0, label=m) for m in MARKETS]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.035),
               columnspacing=1.1, handlelength=1.4, handletextpad=0.45)
    save(fig, "fig3_protocol_shift", "Fig. 3. Protocol sensitivity of aggregation rules.")


# ---------------------------------------------------------------------------
# Fig. 4  Aggregation diagnostics
# ---------------------------------------------------------------------------
def fig4():
    df = pd.read_csv(DATA / "fig4_aggregation_diagnostics.csv")
    df = df[df.protocol == "daily"].set_index("market").loc[MARKETS]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25), gridspec_kw={"wspace": 0.42})
    x = np.arange(len(MARKETS))
    # a effective expert count
    ax = axes[0]
    bars = ax.bar(x, df["fixed_share_effective_experts"], width=0.62, color="#2B6FA3", edgecolor="white", linewidth=0.4, zorder=2)
    for xi, v in zip(x, df["fixed_share_effective_experts"]):
        ax.text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1)
    ax.axhline(21, color="#8A8A8A", lw=0.55, ls=(0, (3, 2)))
    ax.text(4.45, 21.4, "pool = 21", ha="right", va="bottom", fontsize=6.0, color="#666666")
    ax.set_ylim(0, 23.8)
    ax.set_yticks([0, 5, 10, 15, 20, 21])
    ax.set_ylabel("Effective expert count")
    ax.set_title("Weight concentration", pad=4)
    # b mean max weight
    ax = axes[1]
    ax.bar(x, df["fixed_share_mean_max_weight"], width=0.62, color="#57B894", edgecolor="white", linewidth=0.4, zorder=2)
    for xi, v in zip(x, df["fixed_share_mean_max_weight"]):
        ax.text(xi, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1)
    ax.set_ylim(0, 0.96)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Mean maximum weight")
    ax.set_title("Leader share", pad=4)
    # c switch rates
    ax = axes[2]
    w = 0.34
    fs = df["fixed_share_leader_switch_percent"].to_numpy()
    pw = df["persistence_winner_switch_percent"].to_numpy()
    ax.bar(x - w / 2, fs, width=w, color="#D55E00", edgecolor="white", linewidth=0.4, zorder=2)
    ax.bar(x + w / 2, pw, width=w, color="#B1589B", edgecolor="white", linewidth=0.4, zorder=2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Adjacent-origin switch rate (%)")
    ax.set_title("Leader switching", pad=4)
    handles = [Line2D([0], [0], color="#D55E00", lw=5, label="Fixed Share leader"),
               Line2D([0], [0], color="#B1589B", lw=5, label="Last realized winner")]
    ax.legend(handles=handles, loc="upper left", fontsize=5.9, handlelength=1.2, borderaxespad=0.2)
    for ax, lab in zip(axes, ["a", "b", "c"]):
        ax.set_xticks(x)
        ax.set_xticklabels(MARKETS)
        ax.tick_params(axis="x", pad=2)
        clean_axes(ax, grid_axis="y")
        panel_label(ax, lab, x=-0.22 if lab == "a" else -0.16, y=1.04)
    save(fig, "fig4_aggregation_diagnostics", "Fig. 4. Aggregation diagnostics under the daily protocol.")


# ---------------------------------------------------------------------------
# Fig. 5  Cross-domain stress test
# ---------------------------------------------------------------------------
def fig5():
    m_path = CROSS / "cross_domain_metrics.csv"
    i_path = CROSS / "intervals.csv"
    if not m_path.exists() or not i_path.exists():
        return
    m = pd.read_csv(m_path)
    inter = pd.read_csv(i_path)
    ds_order = ["ETTm1", "Weather", "Traffic"]
    ds_label = {"ETTm1": "ETTm1\n(15 min)", "Weather": "Weather\n(10 min)", "Traffic": "Traffic\n(1 h)"}
    proto_order = ["block_aligned", "dense_delayed"]
    proto_label = {"block_aligned": "Block-aligned", "dense_delayed": "Dense-delayed"}

    # seed-averaged MSE per dataset/protocol/method
    mean = m.groupby(["dataset", "protocol", "method"]).test_mse.mean().reset_index()
    piv = mean.pivot_table(index=["dataset", "protocol"], columns="method", values="test_mse")
    for c in ["RidgeAR", "ASOR_static", "FixedShare", "ASOR_online"]:
        piv[f"rel_{c}"] = 100 * (piv[c] / piv["RidgeAR"] - 1)
    piv = piv.reset_index()

    rows = []
    for ds in ds_order:
        for proto in proto_order:
            r = piv[(piv.dataset == ds) & (piv.protocol == proto)].iloc[0]
            for comp in ["ASOR_static-RidgeAR", "FixedShare-RidgeAR", "ASOR_online-ASOR_static"]:
                ci = inter[(inter.dataset == ds) & (inter.protocol == proto) & (inter.comparison == comp)]
                if len(ci) == 0:
                    continue
                ci = ci.iloc[0]
                # convert raw MSE interval to percent of Ridge MSE
                base = r["RidgeAR"]
                rows.append({
                    "dataset": ds, "protocol": proto, "comparison": comp,
                    "relative_mse_percent": 100 * ci.delta_mse / base,
                    "ci_low_percent": 100 * ci.ci_low / base,
                    "ci_high_percent": 100 * ci.ci_high / base,
                    "ridge_mse": base,
                })
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "fig5_cross_domain.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), sharex=True, sharey=False,
                             gridspec_kw={"wspace": 0.16})
    fig.subplots_adjust(left=0.135, right=0.985, top=0.86, bottom=0.31)
    comp_info = [("ASOR_static-RidgeAR", "Static ASOR", "#0072B2", "o"),
                 ("FixedShare-RidgeAR", "Fixed Share", "#D55E00", "^")]
    y_base = {ds: len(ds_order) - 1 - i for i, ds in enumerate(ds_order)}
    for ax, (proto, lab) in zip(axes, zip(proto_order, ["a", "b"])):
        ax.axvline(0, color="#333333", lw=0.7)
        for k, (comp, name, color, marker) in enumerate(comp_info):
            for ds in ds_order:
                r = out[(out.dataset == ds) & (out.protocol == proto) & (out.comparison == comp)]
                if len(r) == 0:
                    continue
                r = r.iloc[0]
                yy = y_base[ds] + (0.14 if k == 0 else -0.14)
                ax.plot([r.ci_low_percent, r.ci_high_percent], [yy, yy], color=color, lw=0.85)
                ax.plot([r.ci_low_percent] * 2, [yy - 0.03, yy + 0.03], color=color, lw=0.85)
                ax.plot([r.ci_high_percent] * 2, [yy - 0.03, yy + 0.03], color=color, lw=0.85)
                ax.scatter(r.relative_mse_percent, yy, marker=marker, s=20, color=color, edgecolor="white",
                           linewidth=0.35, zorder=3)
        ax.set_yticks([y_base[d] for d in ds_order])
        ax.set_yticklabels([ds_label[d] for d in ds_order])
        ax.set_ylim(-0.6, len(ds_order) - 0.4)
        ax.set_title(f"{'Block-aligned' if proto == 'block_aligned' else 'Dense-delayed'} origins", pad=4)
        ax.set_xlabel("MSE difference from RidgeAR (%)")
        ax.set_xlim(-11, 86)
        clean_axes(ax, grid_axis="x")
        panel_label(ax, lab, x=-0.13, y=1.02)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([0], [0], color=c, marker=m, lw=0.9, ms=4, mec="white", mew=0.3, label=name)
               for _, name, c, m in comp_info]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
               fontsize=6.8, frameon=False, handlelength=1.6, columnspacing=1.6)
    save(fig, "fig5_cross_domain", "Fig. 5. Cross-domain stress test on non-price time series.")


def main():
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    manifest = {
        "figures": ["fig1_feedback_timing", "fig2_daily_routing", "fig3_protocol_shift",
                    "fig4_aggregation_diagnostics", "fig5_cross_domain"],
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 400,
        "palette": "Okabe-Ito-derived colour-blind-safe palette",
        "values_from_result_tables": True,
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("FIGURES_DONE")


if __name__ == "__main__":
    main()

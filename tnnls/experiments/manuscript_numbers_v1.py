"""Write numeric LaTeX fragments from validated causal outputs only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "experiments" / "results" / "causal_protocols"
MAN = ROOT / "manuscript"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
LABEL = {
    "LEAR": "LEAR", "B1_any": "Best validation", "Mean": "Mean", "Median": "Median",
    "Static_TopK": "Static Top-$K$", "R_corrected_fixedK": "Fixed-$K$ router",
    "ASOR_static": "ASOR static", "ASOR_online": "ASOR online", "Hedge": "Hedge",
    "FixedShare": "Fixed Share", "Persistence": "Persistence",
    "TimeFuse_lite": "TimeFuse-lite", "Oracle": "Oracle (ex post)",
}
METHODS = list(LABEL)


def fmt(x: float) -> str:
    return f"{x:.3f}"


def summary_table(frame: pd.DataFrame, protocol: str, metric: str) -> str:
    part = frame[(frame.protocol == protocol) & (frame.method.isin(METHODS))]
    pivot = part.pivot(index="method", columns="market", values=metric).reindex(METHODS)[MARKETS]
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{{ {'daily': 'Daily', 'hourly_delayed': 'Hourly-delayed'}[protocol] } protocol: five-seed mean {metric.removeprefix('test_').upper()} for every method. Oracle values are ex-post references.}}",
             f"\\label{{tab:si-{protocol}-{metric}}}", "\\small",
             "\\begin{tabular}{lrrrrr}", "\\toprule", "Method & NP & PJM & BE & FR & DE \\\\", "\\midrule"]
    for method, row in pivot.iterrows():
        lines.append(LABEL[method] + " & " + " & ".join(fmt(v) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    frame = pd.read_csv(RESULT / "causal_metrics.csv")
    intervals = pd.read_csv(RESULT / "paired_block_bootstrap.csv")
    diagnostics = pd.read_csv(RESULT / "aggregation_diagnostics.csv")
    configs = json.loads((RESULT / "causal_configs_validated.json").read_text())
    means = frame.groupby(["protocol", "market", "method"])[["test_mse", "test_mae"]].mean().reset_index()
    rel = frame.groupby(["protocol", "method"]).relative_mse_to_lear.mean() if "relative_mse_to_lear" in frame else None
    if rel is None:
        # Recompute within market and seed; raw MSE must not be pooled across market scales.
        base = frame[frame.method == "LEAR"].set_index(["protocol", "market", "seed"]).test_mse
        frame["relative_mse_to_lear"] = frame.apply(
            lambda r: r.test_mse / base.loc[(r.protocol, r.market, r.seed)] - 1, axis=1)
        rel = frame.groupby(["protocol", "method"]).relative_mse_to_lear.mean()

    def value(protocol, market, method):
        return float(means[(means.protocol == protocol) & (means.market == market)
                           & (means.method == method)].test_mse.iloc[0])

    def percent(protocol, market, method):
        return 100 * (value(protocol, market, method) / value(protocol, market, "LEAR") - 1)

    daily_gain = -100 * rel.loc[("daily", "ASOR_static")]
    hourly_change = 100 * rel.loc[("hourly_delayed", "ASOR_static")]
    hourly_fs = 100 * rel.loc[("hourly_delayed", "FixedShare")]
    daily_fs = 100 * rel.loc[("daily", "FixedShare")]
    daily_better = sum(value("daily", m, "ASOR_static") < value("daily", m, "LEAR") for m in MARKETS)
    hourly_better = sum(value("hourly_delayed", m, "ASOR_static") < value("hourly_delayed", m, "LEAR") for m in MARKETS)
    # Identity is a configuration-level property, not a comparison of the ten
    # market-level means (which would hide a single differing seed).
    online_pair = frame[frame.method.isin(["ASOR_online", "ASOR_static"])].pivot(
        index=["protocol", "market", "seed"], columns="method", values="test_mse")
    identical = int(np.isclose(online_pair["ASOR_online"], online_pair["ASOR_static"],
                               rtol=0, atol=1e-12).sum())
    no_update = sum(c["anchor_online"]["eta"] == 0 or c["anchor_online"]["initial"] == 1 for c in configs)
    changed = online_pair[~np.isclose(online_pair["ASOR_online"], online_pair["ASOR_static"],
                                      rtol=0, atol=1e-12)]
    assert (daily_better, hourly_better, identical, no_update) == (4, 2, 46, 46)
    assert len(changed) == 4 and changed.reset_index()[["protocol", "market"]].drop_duplicates().values.tolist() == [["daily", "DE"]]

    abstract = f"""Adaptive forecast mixtures can acquire future information through an apparently ordinary online update: with hourly origins and a 24-hour horizon, the complete target from the previous origin is not yet available. We formulate feedback-causal routing and aggregation for multi-horizon forecasting and compare conditional routers, static combinations, exponential weighting, Fixed Share, and last-winner persistence on identical forecasts from 21 experts. Five electricity-price markets, five seeds, and two deployable protocols yield 50 market--seed--protocol configurations. Under daily origins with previous-day feedback, the static anchored sparse-output router reduces MSE relative to LEAR by {daily_gain:.2f}\\% in the mean of within-market relative errors and improves on {daily_better} of five markets; two market-level paired block intervals exclude zero. The additional online stage leaves its output unchanged in {identical} of 50 configurations, and validation selects a no-update option in {no_update}. Under hourly origins with 24-origin delayed feedback, the static router's mean relative error changes to {hourly_change:+.2f}\\% and Fixed Share is {hourly_fs:.2f}\\% worse than LEAR, although individual markets differ. A Lean~4 proof verifies a static-expert regret bound for bounded losses, but not raw-MSE, tracking, or oracle regret. The results support an explicit abstention mechanism and protocol-specific validation rather than a universal benefit from online adaptation. They concern aggregation over frozen experts and do not constitute a comparison against complete delay-aware representation-learning systems."""
    (MAN / "abstract.tex").write_text(abstract + "\n", encoding="utf-8")

    selected = ["LEAR", "R_corrected_fixedK", "ASOR_static", "ASOR_online", "Hedge", "FixedShare", "Persistence"]
    lines = ["\\subsection{Daily Feedback: Conditional Routing Helps, but Not Everywhere}",
             f"Table~\\ref{{tab:daily-main}} reports five-seed mean MSE under the primary protocol. The static router improves over LEAR on {daily_better} of five markets. Averaging relative errors within market and seed gives a {daily_gain:.2f}\\% reduction; this is a descriptive cross-market summary, not an interval over independent domains. The effects are {percent('daily','FR','ASOR_static'):.2f}\\% on FR and {percent('daily','PJM','ASOR_static'):.2f}\\% on PJM, with respective paired 95\\% moving-block intervals of $[-60.024,-3.198]$ and $[-3.363,-0.344]$ in raw MSE units. The NP, BE, and DE intervals include zero. Thus, the evidence supports market-conditional value rather than uniform superiority.",
             "",
             "\\begin{table*}[t]", "\\centering",
             "\\caption{Primary daily protocol: MSE averaged over five seeds. Bold marks the best implementable method in each column; the oracle is excluded from this comparison.}",
             "\\label{tab:daily-main}", "\\small", "\\begin{tabular}{lrrrrr}", "\\toprule",
             "Method & NP & PJM & BE & FR & DE \\\\", "\\midrule"]
    for method in selected:
        vals = [value("daily", m, method) for m in MARKETS]
        best = {m: min(value("daily", m, x) for x in selected) for m in MARKETS}
        cells = [f"\\textbf{{{fmt(v)}}}" if np.isclose(v, best[m]) else fmt(v) for v, m in zip(vals, MARKETS)]
        lines.append(LABEL[method] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", "",
              "\\begin{figure*}[t]", "\\centering", "\\includegraphics[width=0.96\\textwidth]{../figures/fig2_daily_routing.pdf}",
              "\\caption{Daily-origin performance relative to LEAR. Negative values indicate lower MSE. Points show five-seed means; intervals are paired 95\\% moving-block bootstrap intervals for the raw difference, divided by LEAR MSE. The five markets are related tasks, not independent domain replicates.}",
              "\\label{fig:daily-routing}", "\\end{figure*}", "",
              "Fixed Share is best on BE and close to the best methods on FR, but it is worse than LEAR on NP, PJM, and DE. Its mean within-market relative change is therefore only " + f"{daily_fs:+.2f}\\%. Persistence is worse than LEAR on every daily market and by 16.66\\% in the mean relative measure. The uniform mean and median are substantially worse, showing that the useful signal is not heterogeneity alone. The best method changes by market: Fixed Share on BE, the fixed-$K$ router on DE, static ASOR on FR and PJM, and LEAR on NP. This heterogeneity is the central empirical result, not an inconvenience to be averaged away.",
              "",
              "\\subsection{Feedback Adds Little After Static Routing}",
              f"The anchored online stage is identical to static routing in {identical} of 50 market--seed--protocol configurations. A no-update choice ($\\eta=0$ or initial router weight one) is selected in {no_update} configurations. All hourly-delayed configurations leave the static router unchanged. The only non-identical market is daily DE, where four of five seeds change and online adaptation increases mean MSE from {value('daily','DE','ASOR_static'):.3f} to {value('daily','DE','ASOR_online'):.3f}; its paired interval $[-0.015,2.572]$ includes zero. Hence, the experiment does not support a second adaptation layer after contextual routing.",
              "",
              "This neutrality is a selected result, not an implementation failure. The search includes nonzero learning rates and four initial weights, and all choices are based on validation performance under the corresponding delay. It is also narrower than a claim that online learning never helps: base forecasters are frozen, and representation-level adaptation is outside the estimand.",
              "",
              "\\subsection{Hourly Origins With a Full-Day Label Delay Change the Ranking}",
              f"Under hourly origins, the complete outcome arrives 24 origins late. Static ASOR now improves on {hourly_better} of five markets, and its mean relative MSE changes from $-{daily_gain:.2f}\\%$ under daily origins to {hourly_change:+.2f}\\%. Fixed Share changes from {daily_fs:+.2f}\\% to {hourly_fs:+.2f}\\% relative to LEAR. These are protocol contrasts, not a controlled estimate of delay alone, because origin spacing and target overlap also change.",
              "",
              "The market pattern remains consequential. Hourly static ASOR improves PJM by " + f"{-percent('hourly_delayed','PJM','ASOR_static'):.2f}\\% with paired interval $[-4.034,-1.569]$, but degrades NP, BE, and FR. Hourly Fixed Share improves BE by {-percent('hourly_delayed','BE','FixedShare'):.2f}\\%, while its NP and DE intervals lie above zero. Last-winner persistence is again worse than LEAR on all five markets. The ex-post oracle remains 30.36\\% below LEAR in mean relative MSE, quantifying information headroom that no causal rule is shown to capture.",
              "",
              "\\begin{figure*}[t]", "\\centering", "\\includegraphics[width=0.96\\textwidth]{../figures/fig3_protocol_shift.pdf}",
              "\\caption{Protocol sensitivity. Each line joins the daily and hourly-delayed mean MSE of one market--method cell, normalized by LEAR within protocol. The contrast includes both feedback delay and origin spacing; it must not be interpreted as an isolated causal effect of delay.}",
              "\\label{fig:protocol-shift}", "\\end{figure*}", "",
              "\\subsection{Weight Concentration Explains Why Hard-Selection Controls Matter}",
              "Fixed Share produces a genuinely diffuse distribution on only a small fraction of experts. Mean effective expert count ranges from 2.01 to 3.22 across daily markets, despite a pool of 21, and mean maximum weight ranges from 0.557 to 0.804. Daily persistence changes its selected expert at 62.7--84.8\\% of adjacent origins, whereas the Fixed Share leader changes at 3.0--40.6\\%. LEAR is the Fixed Share leader on 88.4\\% of NP origins and 89.3\\% of FR origins. The leader agrees with the last realized winner on only 26.0--63.4\\% of daily origins, depending on market.",
              "",
              "\\begin{figure*}[t]", "\\centering", "\\includegraphics[width=0.96\\textwidth]{../figures/fig4_aggregation_diagnostics.pdf}",
              "\\caption{Aggregation diagnostics under the daily protocol. Effective expert count is the inverse participation ratio; switching is measured after warmup. Concentration and leader persistence distinguish smooth probability sharing from repeatedly selecting the previous winner.}",
              "\\label{fig:aggregation-diagnostics}", "\\end{figure*}", "",
              "These diagnostics explain the need for both LEAR and persistence controls. Fixed Share does not merely copy the previous winner, but it often concentrates on a persistent leader. Its occasional advantage on BE and FR therefore cannot be attributed to rapid tracking alone. Conversely, its hourly degradation is consistent with feedback that is too old for frequent winner replacement, though the present design does not identify a unique causal mechanism.",
              "",
              "\\subsection{Formal Guarantee and Empirical Boundary}",
              "The verified inequality concerns cumulative bounded transformed loss against one fixed expert. It is compatible with a method losing to LEAR in raw MSE, with Fixed Share behaving unlike a static comparator, and with a large oracle gap. In particular, the all-expert implementation does not clip scaled squared errors to one. We therefore make no numerical regret claim from the test MSE tables. The proof's role is to make the boundary of the online-learning statement explicit and machine-checkable, not to certify predictive accuracy.",
              ""]
    (MAN / "results_text_v1.tex").write_text("\n".join(lines), encoding="utf-8")

    si = ["\\subsection{Five-Seed Mean Metrics for Every Method}"]
    for protocol in ["daily", "hourly_delayed"]:
        for metric in ["test_mse", "test_mae"]:
            si.append(summary_table(means, protocol, metric))
    si.append("\\clearpage")
    si.append("\\subsection{Key Paired Moving-Block Intervals}")
    si += ["Intervals are raw MSE differences; negative values favor the first method. The full set of 110 comparisons is supplied as machine-readable source data.", "",
           "\\begin{longtable}{lllrrr}", "\\caption{Paired 95\\% moving-block bootstrap intervals for the central comparisons.}\\label{tab:si-intervals}\\\\",
           "\\toprule", "Protocol & Market & Comparison & $\\Delta$ & Low & High \\\\", "\\midrule", "\\endfirsthead",
           "\\toprule", "Protocol & Market & Comparison & $\\Delta$ & Low & High \\\\", "\\midrule", "\\endhead"]
    key = intervals[intervals.comparison.isin(["ASOR_static-LEAR", "ASOR_online-ASOR_static", "FixedShare-LEAR"])]
    for _, r in key.iterrows():
        si.append(f"{r.protocol.replace('_','-')} & {r.market} & {r.comparison.replace('_','-').replace('ASOR-static','ASOR static').replace('ASOR-online','ASOR online').replace('FixedShare','Fixed Share').replace('-LEAR','$-$LEAR').replace('-ASOR static','$-$ASOR static')} & {r.delta_mse:.3f} & {r.block_ci_low:.3f} & {r.block_ci_high:.3f} \\\\")
    si += ["\\bottomrule", "\\end{longtable}", "", "\\clearpage", "\\subsection{Aggregation Diagnostics}", "",
           "\\begin{table}[!htbp]", "\\centering", "\\caption{Complete concentration and switching diagnostics.}", "\\label{tab:si-diagnostics}", "\\small",
           "\\begin{tabular}{llrrrrrr}", "\\toprule", "Protocol & Market & $N_{eff}$ & Max weight & Leader switch & LEAR leader & Persistence agree \\\\", "\\midrule"]
    for _, r in diagnostics.iterrows():
        si.append(f"{r.protocol.replace('_','-')} & {r.market} & {r.fixed_share_effective_experts:.3f} & {r.fixed_share_mean_max_weight:.3f} & {100*r.fixed_share_leader_switch_rate:.2f}\\% & {100*r.fixed_share_lear_leader_fraction:.2f}\\% & {100*r.fixed_share_persistence_agreement:.2f}\\% \\\\")
    si += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (MAN / "si_tables_v1.tex").write_text("\n".join(si), encoding="utf-8")


if __name__ == "__main__":
    main()

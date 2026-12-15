> Note: the current v3 release of this package is at `https://github.com/mmcqinyong-github/STOG-v3` (`tnnls/`). This directory is kept as the v2 archive.

# Timing Changes the Winner: reproducibility package

Code, frozen protocol definitions, result tables, figure source data, and Lean 4
sources for the manuscript

**Timing Changes the Winner: A Feedback-Causal Evaluation of Adaptive Forecast Mixtures**
Yong Qin (Dongguan University of Technology) and Xuwen Qin (The University of Melbourne)

The manuscript source and compiled PDFs are under `manuscript/`
(`main_v2.tex`, `supplement_v2.tex`, `main_v2.pdf`, `supplement_v2.pdf`).

## What is in this folder

| Path | Content |
|---|---|
| `experiments/` | All experiment and analysis scripts for the electricity-price study and the cross-domain check |
| `experiments/CAUSAL_PROTOCOL.md` | Frozen timing and analysis rules |
| `experiments/results/causal_protocols/` | 650-row metrics table, validated configuration records, paired block-bootstrap intervals, diagnostics, per-origin error blocks |
| `experiments/results/anchor_router_v3/`, `fusion_baselines/` | Router and baseline result tables that feed the causal protocols |
| `experiments/results/cross_domain/` | Metrics, configurations, interval estimates, and the linear adaptation diagnostic for ETTm1, Weather and Traffic |
| `figures/` | Figures 1-5 in PDF, SVG and 400-dpi PNG, plus `source_data/` CSV files |
| `manuscript/` | LaTeX sources, bibliography, and the compiled main text and supplement |
| `proofs/` | `AnchoredRegret.lean` and its axiom audit |
| `checks/` | Build logs, unit-test logs, Lean compilation and axiom logs, and the machine-readable consistency reports |
| `prediction_pipeline/` | Upstream scripts that fit the 19 neural experts on the electricity-price data and save per-origin forecasts |

## Environment

- Python 3.14.8, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0,
  matplotlib 3.11.2, torch 2.15.0 with CUDA 13.4. The neural experts in
  `prediction_pipeline/` were trained on one NVIDIA RTX 4080 SUPER (16 GB).
- Lean 4 toolchain `leanprover/lean4:v4.35.0-rc3` with Mathlib at commit
  `c20717e` for `proofs/AnchoredRegret.lean`.
- LaTeX: the two PDFs were compiled with Tectonic 0.16.9 from
  `manuscript/main_v2.tex` and `manuscript/supplement_v2.tex`.

## Directory layout expected by the scripts

The scripts use paths relative to a workspace that contains an `Experiments/`
folder next to a `TNNLS/` folder:

```
workspace/
  Experiments/
    dataset/epf/{NP,PJM,BE,FR,DE}.csv
    dataset/Long-term multivariate dataset/{ETT-small/ETTm1.csv, weather/weather.csv, traffic/traffic.csv}
    results/preds_v3/               # cached expert forecasts (792 MB, not stored here)
  TNNLS/                            # copy of this folder
```

To rebuild such a workspace:

```bash
git clone https://github.com/mmcqinyong-github/STOG-v2.git
mkdir -p stog-workspace/Experiments/results
cp -r STOG-v2/tnnls stog-workspace/TNNLS
```

The public electricity-price data (Lago et al., 2021) go to
`Experiments/dataset/epf/`, and the ETTm1, Weather and Traffic files to
`Experiments/dataset/Long-term multivariate dataset/`. The cached forecasts in
`Experiments/results/preds_v3/` are the only large missing input; they are
produced by `prediction_pipeline/run_e6_v3_preds.py`, which expects the
electricity-price CSV files under `prediction_pipeline/dataset/epf/` and writes
to `prediction_pipeline/results/preds_v3/` (copy that folder to
`workspace/Experiments/results/preds_v3/` afterwards). Five seeds
{2021, 42, 3407, 7, 12345}, five markets and 19 experts produce 495 files.

## Reproducing the reported tables and figures

From `workspace/TNNLS/experiments/`:

```bash
# unit tests for delay, label perturbation and d=1 equivalence
python test_causal_aggregation_v2.py

# static router and baselines, then the two feedback-causal protocols
python run_anchor_router_v3.py
python run_causal_protocols.py
python analyze_causal_protocols.py

# cross-domain replication on ETTm1, Weather and Traffic
python cross_domain_timing.py --stage all
python adaptation_diagnostic.py

# numeric LaTeX fragments and all five figures
python manuscript_numbers_v2.py
python plot_figures.py
```

`manuscript_numbers_v2.py` reads only the validated result files and asserts the
consistency conditions behind every number quoted in the text. `plot_figures.py`
writes the figure source-data CSV files before drawing. `checks/` contains the
logs of these runs from the reported results.

## Headline result files

- `experiments/results/causal_protocols/causal_metrics.csv`: 2 protocols x 5 markets x 5 seeds x 13 methods.
- `experiments/results/causal_protocols/paired_block_bootstrap.csv`: 110 paired intervals.
- `experiments/results/causal_protocols/aggregation_diagnostics.csv`: concentration and switching diagnostics.
- `experiments/results/cross_domain/cross_domain_metrics.csv`: 3 series x 2 protocols x 5 seeds x 12 methods.
- `experiments/results/cross_domain/intervals.csv`: 18 paired intervals.
- `experiments/results/cross_domain/adaptation_diagnostic.csv`: frozen versus online ridge backbone.

## Lean 4 development

`proofs/AnchoredRegret.lean` proves the one-step potential inequality and the
static-expert regret bound for bounded losses with arbitrary positive priors.
`proofs/AnchoredRegret_Audit.lean` prints the axioms of the five main
declarations; the recorded output in `checks/anchored_regret_axioms.log` is
`[propext, Classical.choice, Quot.sound]` for each, with no `sorryAx`. To check,
place both files in a Lean 4 project that depends on Mathlib at commit
`c20717e` and run `lake env lean AnchoredRegret_Audit.lean`. The same Lean files
are mirrored at https://github.com/mmcqinyong-github/STOG-lean4-v2.

## License

MIT, see `LICENSE`.

# Result archives

This directory holds the machine-readable result files behind every table, figure and
number reported in the STOG-Router manuscript ("Predictable model selection for time
series within spectral bounds").

- One CSV per experiment, in the same experiment directories as the runner scripts
  (`runners/run_*.py`). Directory names follow the experiment identifiers used in the
  manuscript (`e1_v3`, `e2_v2`, `e3_v2`, `e4_v4`, `e6_v3`, `e7_v2`, `e9_v2`, `e10_v3`,
  `analysis_v3`, `stats`, ...).
- Files are plain comma-separated values, produced by the fixed run configurations
  committed alongside the runners. Aggregates in the manuscript are medians with
  interquartile ranges computed from these files.
- `figures/` contains the per-panel data (not the rendered images) used by the
  figure-generation scripts.

Processed window tensors and per-window prediction archives (`.npz`, several GB) are
not stored in this repository; they are available from the corresponding author on
reasonable request.

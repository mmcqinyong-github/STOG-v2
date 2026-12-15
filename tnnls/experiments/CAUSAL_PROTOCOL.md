# Causal incremental-forecasting protocol (frozen before execution)

## Reason for correction

The cached test tensors contain hourly rolling origins with a 24-hour horizon. Updating at origin t+1 with the complete outcome vector from origin t makes 23 target hours available before their real-world arrival. Earlier `fusion_baselines` and `anchor_router_v3` online results are therefore retained only as abstract prequential diagnostics and are excluded from deployment claims. No earlier test metric will be used to select a new method or enlarge a grid.

## Primary protocol: daily origins

- Origins: `range(0, n_test, 24)` within the existing chronological test split.
- At each origin, all 21 cached expert forecasts are available for the next 24 hours.
- The complete 24-hour outcome from origin t becomes available only after the forecast at origin t and is usable at origin t+1.
- Online aggregation delay: one daily origin.
- Validation tuning uses `range(0, n_validation, 24)` only.
- Persistence selects the previous daily origin's realized winner; the first origin uses the uniform expert mean.
- Primary endpoint: per-market MSE over all daily origins and 24 horizon hours, averaged over the five existing seeds. Secondary endpoint: MAE.
- Paired 95% moving-block bootstrap: seven daily origins (168 hours), 10,000 draws, seeds paired at each origin. Daily origins are nonoverlapping in their target blocks.

## Sensitivity protocol: hourly origins with delayed labels

- Origins: every existing hourly test origin.
- The complete label vector from origin t-24 is used before predicting origin t, once that full block has arrived. Labels from origins t-23 through t have not completely arrived and are not used.
- Online aggregation and winner-persistence delay: 24 hourly origins; the first 24 origins use uniform weights.
- Validation tuning uses the same delay.
- Paired 95% moving-block bootstrap: 168 hourly origins, 10,000 draws. Hourly windows overlap and are not described as independent samples.

## Frozen algorithms and grids

No base forecaster is retrained. The 21-expert pool, chronological split, feature set, static router scorer and static router configuration are inherited from `anchor_router_v3`.

- FixedShare/Hedge: `eta in {0.1, 1, 10, 100}`, `share in {0, 0.01, 0.1}`. Hedge (`share=0`) and FixedShare (`share>0`) are selected independently by validation MSE.
- Anchored online two-expert aggregation: `eta in {0, 1, 5, 10, 20}`, `initial router weight in {0.25, 0.5, 0.75, 1}`.
- Static Top-K: `K in {1, 2, 3, 5, 10, 21}`.
- Persistence has no fitted parameter.
- TimeFuse-lite is a static, previously fitted mechanism-comparison arm, not an official TimeFuse reproduction. Its cached errors are evaluated at the same origins.

## Analysis discipline

The two protocols are computed in one pass over each market-seed block. No test outcome is inspected before both result tables are written. No candidate is added after execution. The analysis reports all markets and all methods, including cases where LEAR or another static method wins. The per-origin oracle is an ex-post lower reference, never an implementable predictor.

## Interpretation limits

Five markets are related electricity-price tasks, not a universal sample of forecasting domains. Five seeds quantify deep-expert training variation, not independent temporal replicates. Feedback methods adapt combination weights while base experts remain frozen; comparisons therefore concern aggregation policies under this constraint, not all possible online-learning systems. Persistence was added as a mechanism diagnostic after the abstract prequential analysis and is labeled accordingly rather than described as preregistered.

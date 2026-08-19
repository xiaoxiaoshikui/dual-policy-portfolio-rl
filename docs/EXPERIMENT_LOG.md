# DRD Experiment Log

This is the internal research log kept during development, included here for transparency and reproducibility context. It records the experimental trail (including failed and superseded directions) behind the results summarized in the main [README](../README.md).

Batch/study directory names referenced below correspond to local run artifacts that are not included in this repository (see "Reproducing results" in the README).

## Canonical status

As of `2026-04-14`, the canonical mainline is:

- one market = one multi-asset portfolio environment
- one market = one `DRD-v2` model
- `DRD-v2` = dual direct experts + risk-aware gate + execution controls

The old `Gen2 DualPPO` path remains in the repo only as a legacy baseline path.

## Canonical code path

Main method:

- `train_gen2_drd_v2.py`
- `src/agents/drd_v2_trainer.py`
- `src/agents/paper_baseline_models.py`
- `src/environments/portfolio_env.py`
- `run_gen2_drd_v2_batch.py`
- `experiment_params/drd_v2_leaderboard_params_20260413.json`

Legacy / baseline paths:

- `train_gen2.py`
- `src/agents/dual_ppo_trainer.py`
- `train_gen2_baseline.py`
- `train_gen2_lit_baselines.py`

## What DRD-v2 is

`DRD-v2` replaces the old dual-PPO experts with direct portfolio experts:

- aggressive expert: `RAT`-style direct actor
- conservative expert: `EIIE`-style direct actor
- gate: downside CVaR + predictive signal
- execution controls:
  - `no_trade_band`
  - `rebalance_interval`

Why this exists:

- old `DualPPO` was not stable enough across markets
- online switching was not consistently better than inference-only switching
- high turnover was the main reason RL underperformed in `AUS/HK`
- direct portfolio actors were much stronger than PPO experts

## Basket protocols

### Fixed basket

Primary optimization / leaderboard protocol for method development.

- `experiment_params/leaderboard_market_baskets_20260413.json`

This is a hand-fixed, large-cap, sector-diversified basket per market.

### Train-period liquid + sector cap

Primary robustness protocol.

- `experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json`
- `experiment_params/leaderboard_train_liquid_sectorcap_report_20260413.csv`
- `build_train_liquid_baskets.py`

This protocol uses:

- train-period average `Close * Volume`
- minimum coverage threshold
- sector cap

### Coverage-based asset selection

Legacy protocol only. This is the old `train_gen2.py` default behavior and should not be treated as the main paper protocol.

## Threshold calibration policy

Automatic market-specific threshold calibration is integrated into:

- `train_gen2.py`
- `train_gen2_drd_v2.py`

Behavior:

- compute train-period equal-weight portfolio returns
- convert to downside-only losses with `max(0, -reward)`
- compute rolling CVaR on the training set
- set:
  - `theta_high = p80`
  - `theta_low = p40`

Supporting files:

- `analyze_market_risk_quantiles.py`
- `models/gen2/analyses/market_risk_quantiles_20260413/summary.csv`

This replaced manual global thresholds as the preferred default.

## Main DRD-v2 parameter set

Primary parameter file:

- `experiment_params/drd_v2_leaderboard_params_20260413.json`

Common choices:

- `auto_calibrate_thresholds = true`
- `theta_high_quantile = 0.8`
- `theta_low_quantile = 0.4`
- `risk_window = 10`
- longer `min_dwell_steps`
- explicit turnover and cash penalties
- execution controls enabled

Treat this as the default mainline configuration unless a specific experiment overrides it.

## Core experimental findings

### Old Gen2 / DualPPO findings

Keep these as baselines and failure analysis:

- dual-policy structure has value
- online switching is conditional, not universally superior
- `AUS/HK` were hurt mainly by turnover and cost drag
- `SG` was highly sensitive to gate calibration
- basket protocol changes results materially

Interpretation:

- old `DualPPO` experiments explain why `DRD-v2` is needed
- they are not the final method to optimize further

### DRD-v2 fixed-basket mainline

Batch:

- `models/gen2/studies/leaderboard_drd_v2_fixed_baskets_20260413`

Completed `3-seed` results:

- `AUS`: mean `+40.34%`, mean MDD `-8.45%`, mean Sharpe `0.9171`
- `HK`: mean `+52.93%`, mean MDD `-18.13%`, mean Sharpe `0.6435`
- `JP`: mean `+117.00%`, mean MDD `-24.68%`, mean Sharpe `1.1265`
- `SG`: mean `+64.75%`, mean MDD `-15.11%`, mean Sharpe `1.4666`

Interpretation:

- `DRD-v2` is clearly stronger than the old `DualPPO` family on all four fixed-basket markets
- `AUS` is stable and low-drawdown
- `HK` is stable with higher return but deeper drawdown
- `JP` is the strongest fixed-basket market on raw return
- `SG` remained strong after the gate fix

### SG gate failure and fix

The initial `SG` failure was not a data or environment bug.

Actual issue:

- gate score was mis-scaled
- conservative reward was too strong
- the model got stuck almost entirely in `con`

Fix applied in `src/agents/drd_v2_trainer.py`:

- downside risk changed to `max(0, -reward)`
- predictive term centered to `max(0, signal - 0.5)`
- `SG` conservative penalties softened

Validation:

- `results/sg_drd_v2_fixcheck`
- `+65.73%`, MDD `-11.74%`, Sharpe `1.4826`

### DRD-v2 strict pilot

Batch:

- `models/gen2/studies/leaderboard_drd_v2_train_liquid_sectorcap_pilot_20260413`

`seed=42` strict results:

- `AUS`: `+24.41%`, MDD `-11.31%`, Sharpe `0.6154`
- `HK`: `+74.88%`, MDD `-22.97%`, Sharpe `0.8880`
- `JP`: `+143.75%`, MDD `-28.04%`, Sharpe `1.2444`
- `SG`: `+51.49%`, MDD `-13.15%`, Sharpe `1.1631`

Interpretation:

- under the stricter basket protocol, `DRD-v2` is already much stronger than old strict `DualPPO`
- the largest gains are in `HK/JP/SG`

### DRD-v2 strict 5-seed mainline

Batch:

- `models/gen2/studies/leaderboard_drd_v2_train_liquid_sectorcap_seed42_46_20260413`

Completed `5-seed` results:

- `AUS`: `+27.69% +/- 0.51%`, mean MDD `-10.10%`, mean Sharpe `0.6988`
- `HK`: `+72.12% +/- 7.17%`, mean MDD `-20.81%`, mean Sharpe `0.8677`
- `JP`: `+165.38% +/- 11.84%`, mean MDD `-27.85%`, mean Sharpe `1.3325`
- `SG`: `+52.30% +/- 3.54%`, mean MDD `-13.12%`, mean Sharpe `1.1687`

Interpretation:

- strict-protocol `DRD-v2` is much more stable than old `DualPPO`
- `JP` is the strongest stable default strict market
- `AUS` is stable but still well behind the strongest classical baselines
- `HK` and `SG` are competitive, but not current strict leaders

### Strict predictor ablation

Batch:

- `models/gen2/studies/leaderboard_drd_v2_train_liquid_sectorcap_pred0_20260413`

This sets:

- `prediction_weight = 0`

Completed `3-seed` results:

- `AUS`: mean `+26.55%`
- `HK`: mean `+76.53%`
- `JP`: mean `+148.46%`
- `SG`: mean `+50.68%`

Compared against the default strict `DRD-v2` seeds `42/43/44`:

- `AUS`: slightly worse without predictor
- `HK`: better without predictor
- `JP`: much worse without predictor
- `SG`: worse without predictor

Interpretation:

- the predictor is not universally useless
- it appears harmful or unnecessary in `HK`
- it is clearly helpful in `JP`
- it remains mildly helpful in `AUS/SG`
- predictor strength should be treated as market-specific

## Strict strong-baseline status

Batch:

- `models/gen2/studies/leaderboard_train_liquid_sectorcap_strong_baselines_20260413`

Current strongest completed strict baselines:

- `AUS`
  - `buy_hold_equal +43.56%`
  - `mean_variance_long_only +42.21%`
  - `equal_weight_rebalance +41.86%`
  - `eiie_paper_direct +37.23%`
  - `rat_paper_direct +36.70%`
- `HK`
  - `eiie_paper_direct +121.48%`
  - `mean_variance_long_only +82.76%`
  - `equal_weight_rebalance +81.82%`
  - `rat_paper_direct +81.66%`
  - `buy_hold_equal +77.81%`
- `JP`
  - `eiie_paper_direct +168.35%`
  - `equal_weight_rebalance +165.20%`
  - `rat_paper_direct +163.23%`
  - `buy_hold_equal +148.75%`
  - `mean_variance_long_only +128.39%`
- `SG`
  - `buy_hold_equal +68.48%`
  - `mean_variance_long_only +63.33%`
  - `equal_weight_rebalance +62.29%`
  - `rat_paper_direct +58.80%`
  - `eiie_paper_direct +52.93%`

Current strict position of `DRD-v2`:

- `AUS`: not competitive with strongest classical baselines on raw return
- `HK`: strong, but below `EIIE direct` and still below best classical baselines
- `JP`: closest to the frontier; raw return is near the top and Sharpe is currently best
- `SG`: competitive with `EIIE direct`, but still below `buy_hold`, `EW`, `mean-variance`, and `RAT direct`

Interpretation:

- strict protocol is the main reality check for the method
- `DRD-v2` has clearly beaten old RL baselines under strict baskets
- remaining gaps are against strong direct actors and strong passive/classical baselines

## Baseline landscape

### Internal RL baselines

- `single_ppo`
- `dual_independent_switch`
- old `dual_online_switch`

### Classical baselines

- `buy_hold_equal`
- `equal_weight_rebalance`
- `mean_variance_long_only`

### Generic RL baselines

- `single_a2c`
- `single_ddpg`

`single_td3` was tested earlier and is now treated as a dropped legacy baseline.

Reason:

- it was consistently weak
- it added little interpretive value
- it slowed background batches materially

Completed generic RL observation:

- `single_a2c` is a meaningful competitor
- `single_ddpg` is consistently weak and not a primary threat

### Literature-style / paper-closer baselines

- `eiie_style_ppo`
- `rat_style_ppo`
- `sarl_style_ppo`
- `eiie_paper_direct`
- `rat_paper_direct`
- `sarl_paper_ddpg`

Important observation:

- strongest current opponents are paper-closer direct methods, especially `eiie_paper_direct` and `rat_paper_direct`
- these were the main evidence that the repo should move from old `DualPPO` toward `DRD-v2`

## Gate-training explorations

### Full-expert and soft-gate variants

To test whether hard `candidate_ticks` slicing was hurting the experts, two additional `DRD-v2` training variants were added:

- `full_expert`
  - both experts train on the full training distribution
  - gate only affects evaluation and execution
- `soft_gate`
  - both experts train on the full distribution
  - gate score only changes per-step training weight

Files:

- `src/agents/drd_v2_trainer.py`
- `train_gen2_drd_v2.py`
- `experiment_params/drd_v2_train_liquid_full_expert_20260413.json`
- `experiment_params/drd_v2_train_liquid_soft_gate_20260413.json`

Strict pilot (`seed=42`) results:

- baseline strict `DRD-v2`
  - `AUS +24.41%`
  - `HK +74.88%`
  - `JP +143.75%`
  - `SG +51.49%`
- `full_expert`
  - `AUS +27.14%`
  - `HK +65.27%`
  - `JP +156.52%`
  - `SG +52.54%`
- `soft_gate`
  - `AUS +27.97%`
  - `HK +78.12%`
  - `JP +145.90%`
  - `SG +53.85%`

Interpretation:

- both variants support the view that hard candidate-tick slicing is part of the problem
- `soft_gate` is the more balanced direction across markets
- `full_expert` helps `JP`, but hurts `HK`

### Soft-gate-plus exploration

An additional `soft_gate+` branch was tested with one extra market-specific change:

- `HK prediction_weight = 0`

Batch:

- `models/gen2/studies/drd_v2_train_liquid_soft_gate_plus_seed42_44_20260413`

Completed results showed this was a negative move overall:

- `AUS`: weaker than strict `DRD-v2`
- `HK`: clearly weaker than strict `DRD-v2`
- `JP`: weaker than strict `DRD-v2`
- `SG`: weaker than strict `DRD-v2`

Interpretation:

- `soft_gate` remains plausible
- but the `HK prediction_weight = 0` adjustment should not be promoted into the main branch

### Regime-classifier gate exploration

The repo now also contains a second gate direction:

- `predictor_type = regime`

Instead of predicting next-step price direction, this branch predicts whether the aggressive or conservative expert should be preferred over a short forward horizon.

Files:

- `src/agents/paper_baseline_models.py`
- `src/agents/drd_v2_trainer.py`
- `train_gen2_drd_v2.py`

#### Raw-return regime labels

Batch:

- `models/gen2/studies/drd_v2_train_liquid_regime_soft_gate_pilot_20260414`

Strict pilot (`seed=42`) results:

- `AUS +26.55%`
- `HK +63.21%`
- `JP +138.61%`
- `SG +51.82%`

Diagnostics:

- predictor accuracies:
  - `AUS 62.19%`
  - `HK 56.13%`
  - `JP 46.07%`
  - `SG 56.53%`
- label balance was reasonable (`con` label share about `36%~44%`)

Interpretation:

- this raw-return regime gate did not beat the current strict `DRD-v2` mainline
- the problem is not extreme class imbalance
- the likely issue is the label definition itself, especially in `JP`

#### Risk-adjusted regime labels

To address label-definition issues, a new regime-label mode was added:

- `regime_label_mode = risk_adjusted`
- utility:
  - `future_return - regime_risk_penalty * downside_mean`

Files and params:

- `train_gen2_drd_v2.py`
- `src/agents/drd_v2_trainer.py`
- `experiment_params/drd_v2_train_liquid_regime_riskadj_hkjp_20260414.json`

This branch is currently being piloted only on:

- `HK`
- `JP`

Batch:

- `models/gen2/studies/drd_v2_train_liquid_regime_riskadj_hkjp_pilot_20260414`

Completed pilot results:

- `HK`: `+68.00%`, MDD `-21.69%`, Sharpe `0.8349`
- `JP`: `+149.10%`, MDD `-27.12%`, Sharpe `1.2675`

Interpretation:

- better than the raw-return regime gate in `HK`
- still below the strict mainline in both `HK` and `JP`
- not strong enough to replace the movement-based gate

## JP targeted tuning branch

The repo now also contains a dedicated `JP` tuner:

- `run_jp_drd_v2_tuner.py`
- `models/gen2/studies/jp_drd_v2_tuner_20260414`

Purpose:

- do a narrow `JP`-only search around the current strict mainline
- avoid wasting time on full-market grid sweeps

Search axes:

- `theta_high_quantile`
- `theta_low_quantile`
- `prediction_weight`
- `no_trade_band`

Current already-validated `JP` branches:

- strict mainline `5-seed`
  - `+165.38% +/- 11.84%`, mean MDD `-27.85%`, mean Sharpe `1.3325`
- gate-calibrated strict `5-seed`
  - `models/gen2/studies/jp_gate_calib_5seed_20260414`
  - `+220.39% +/- 61.22%`, mean MDD `-14.62%`, mean Sharpe `1.7327`
  - this is the current strongest completed `JP` batch under the strict protocol
- `theta_high_quantile = 0.88` `5-seed`
  - `models/gen2/studies/jp_theta088_seed42_46_20260414_fixed`
  - `+143.61% +/- 6.94%`, mean MDD `-27.86%`, mean Sharpe `1.2040`
  - good single-seed pilot, but not better than the strict mainline once expanded to `5` seeds

Current tuner status:

- coarse search is running
- early single-seed candidates have appeared, including very strong outliers
- top coarse candidates currently cluster around:
  - `theta_high_quantile 0.78~0.82`
  - `theta_low_quantile 0.35~0.40`
  - `prediction_weight 0.02~0.03`
  - `no_trade_band 0.01~0.015`
- `jp_best5seed_20260414` is only a partial validation batch
  - directory contains `seed_43~46`
  - the matching `seed_42` lives under tuner coarse
  - combined `5-seed` estimate for that config is about `+212.06% +/- 72.66%`
  - very strong, but higher variance than `jp_gate_calib_5seed_20260414`

Interpretation:

- use `jp_gate_calib_5seed_20260414` as the strongest completed `JP` result
- use the original strict `5-seed` mainline as the stable default reference
- treat the ongoing tuner as an upper-bound search branch until multi-seed confirmation is complete

## Crypto branch

`CRYPTO` is now a parallel research branch rather than just a thought experiment.

### Daily crypto market

Data and protocol:

- raw panel:
  - `data/raw/crypto_top20_ohlcv.xlsx`
- strict basket:
  - `experiment_params/crypto_train_liquid_sectorcap_baskets_20260414.json`
- basket report:
  - `experiment_params/crypto_train_liquid_sectorcap_report_20260414.csv`

Current strict basket:

- `BTC`
- `ETH`
- `BCH`
- `BNB`
- `XMR`
- `ETC`
- `LINK`
- `XRP`
- `DOGE`
- `LTC`

Initial `DRD-v2` pilot:

- `models/gen2/studies/drd_v2_crypto_train_liquid_pilot_20260414`
- `seed=42`
- result:
  - `+21.07%`, MDD `-54.03%`, Sharpe `0.1756`

Daily crypto baselines on the same basket:

- `buy_hold_equal +26.24%`
- `equal_weight_rebalance +33.90%`
- `mean_variance_long_only +41.20%`

Interpretation:

- the first daily crypto pilot worked end-to-end
- but it was not yet competitive against even simple baselines

### Daily crypto follow-up pilots

Batch:

- `models/gen2/studies/crypto_followups_20260414`

Completed `seed=42` follow-ups:

- `gate_more_con_72`
  - `+16.18%`, MDD `-55.11%`, Sharpe `0.1422`
- `gate_more_con_70_pw04`
  - `+62.71%`, MDD `-42.16%`, Sharpe `0.4751`
- `gate_stickier_con_72`
  - `+67.07%`, MDD `-49.22%`, Sharpe `0.4636`
- `high_beta_mainline`
  - `-59.53%`, MDD `-70.34%`, Sharpe `-1.0215`

Interpretation:

- daily crypto can be improved materially by gate tuning
- two variants already beat the simple daily crypto baselines:
  - `gate_more_con_70_pw04`
  - `gate_stickier_con_72`
- the `high_beta` basket is currently a failed direction

### Daily crypto promoted tuned branches

Expanded `5-seed` daily crypto results:

- `models/gen2/studies/crypto_gate_stickier_con_72_seed42_44_20260414`
  - `+57.76% +/- 17.23%`, mean MDD `-49.20%`, mean Sharpe `0.4257`
- `models/gen2/studies/crypto_gate_more_con_70_pw04_seed42_44_20260414`
  - `+60.78% +/- 25.98%`, mean MDD `-45.92%`, mean Sharpe `0.4500`

Interpretation:

- daily crypto has now moved from "below simple baselines" to "clearly above completed baselines"
- `gate_more_con_70_pw04` is the current best daily crypto configuration on return and Sharpe
- `gate_stickier_con_72` is a slightly steadier alternative with lower variance

### Daily crypto full baseline sweep

Batch:

- `models/gen2/studies/crypto_daily_full_baselines_20260414`

Completed or mostly completed daily crypto baselines:

- `buy_hold_equal`
  - `+26.24%`, MDD `-53.64%`, Sharpe `0.1877`
- `equal_weight_rebalance`
  - `+33.90%`, MDD `-51.37%`, Sharpe `0.2441`
- `mean_variance_long_only`
  - `+41.20%`, MDD `-48.77%`, Sharpe `0.3878`
- `single_ppo`
  - `+13.24% +/- 17.55%`, mean MDD `-49.67%`, mean Sharpe `0.0998`
- `single_a2c`
  - `+24.66% +/- 1.82%`, mean MDD `-48.52%`, mean Sharpe `0.2024`
- `single_ddpg`
  - currently very weak on completed seeds, roughly `-41.19%` mean return
- `eiie_style_ppo`
  - `+26.52% +/- 10.88%`, mean MDD `-49.45%`, mean Sharpe `0.2074`
- `rat_style_ppo`
  - `+36.16% +/- 2.28%`, mean MDD `-47.87%`, mean Sharpe `0.2788`
- `sarl_style_ppo`
  - `+20.93% +/- 3.58%`, mean MDD `-52.79%`, mean Sharpe `0.1664`
- `eiie_paper_direct`
  - `+38.79% +/- 4.97%`, mean MDD `-55.35%`, mean Sharpe `0.2652`
- `rat_paper_direct`
  - `+38.07% +/- 8.92%`, mean MDD `-52.23%`, mean Sharpe `0.2851`
- `sarl_paper_ddpg`
  - still incomplete; keep this as the main unresolved daily crypto baseline

Interpretation:

- among completed daily crypto baselines, none currently beats the tuned `DRD-v2` crypto branches
- strongest completed baseline remains classical `mean_variance_long_only`, far below tuned `DRD-v2`
- the most important unfinished crypto daily baseline is `sarl_paper_ddpg`

### Daily crypto high-beta basket

Files:

- `experiment_params/crypto_high_beta_basket_20260414.json`
- `models/gen2/studies/crypto_high_beta_baselines_20260414`

Baseline behavior on the high-beta basket:

- `buy_hold_equal -37.03%`
- `equal_weight_rebalance -38.29%`
- `mean_variance_long_only -6.69%`

Interpretation:

- this basket creates a much harsher regime than the original daily crypto basket
- but the first `DRD-v2` attempt on it also failed badly
- this is useful as a stress-test branch, not a paper-ready result

### Hourly crypto branch

New market:

- `CRYPTO_H1`

Files:

- downloader:
  - `data/download_crypto_hourly.py`
- full hourly panel:
  - `data/raw/crypto_top20_ohlcv_h1.parquet`
- core-10 hourly panel:
  - `data/raw/crypto_core10_ohlcv_h1.parquet`
- pilot params:
  - `experiment_params/drd_v2_crypto_h1_pilot_20260414.json`

Core-10 hourly pilot:

- `models/gen2/studies/drd_v2_crypto_h1_core10_pilot_20260414`
- `seed=42`
- result:
  - `-7.14%`, MDD `-36.09%`, Sharpe `-0.0334`

Interpretation:

- hourly crypto data ingestion works
- but the first hourly `DRD-v2` pilot is not yet good
- the branch remains exploratory

## What old experiments are still for

Old experiments are still useful for:

- baseline comparison
- failure analysis
- motivation for `DRD-v2`
- ablation references
- parameter search priors

But they should no longer define the main project direction.

## Current active experiments

Primary benchmark focus:

- strict-protocol comparison under `train-period liquid + sector cap`
- gate-training improvements that can beat the current strict `DRD-v2` line

Currently active:

- `jp_drd_v2_tuner_20260414`
  - `JP`-only narrow tuner
  - coarse search is in progress
- `crypto_daily_full_baselines_20260414`
  - daily crypto full baseline sweep
  - most baselines are finished or nearly finished
  - `sarl_paper_ddpg` remains the main incomplete method

Completed recent batches:

- `leaderboard_fixed_baskets_extra_rl_20260413`
- `leaderboard_train_liquid_sectorcap_20260413`
- `leaderboard_drd_v2_train_liquid_sectorcap_pred0_20260413`
- `leaderboard_drd_v2_train_liquid_sectorcap_seed42_46_20260413`
- `drd_v2_train_liquid_full_expert_pilot_20260413`
- `drd_v2_train_liquid_soft_gate_pilot_20260413`
- `drd_v2_train_liquid_soft_gate_plus_seed42_44_20260413`
- `drd_v2_train_liquid_regime_soft_gate_pilot_20260414`
- `drd_v2_train_liquid_regime_riskadj_hkjp_pilot_20260414`
- `drd_v2_crypto_train_liquid_pilot_20260414`
- `jp_gate_calib_5seed_20260414`
- `crypto_strict_baselines_20260414`
- `crypto_high_beta_baselines_20260414`
- `crypto_followups_20260414`
- `crypto_gate_stickier_con_72_seed42_44_20260414`
- `crypto_gate_more_con_70_pw04_seed42_44_20260414`
- `drd_v2_crypto_h1_core10_pilot_20260414`

## Repro commands

Main strict `DRD-v2`:

```powershell
python run_gen2_drd_v2_batch.py `
  --markets AUS,HK,JP,SG `
  --seeds 42,43,44,45,46 `
  --param-file experiment_params/drd_v2_leaderboard_params_20260413.json `
  --basket-file experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json `
  --output-root models\gen2\studies\leaderboard_drd_v2_train_liquid_sectorcap_seed42_46_20260413
```

Risk-adjusted regime pilot:

```powershell
python run_gen2_drd_v2_batch.py `
  --markets HK,JP `
  --seeds 42 `
  --param-file experiment_params/drd_v2_train_liquid_regime_riskadj_hkjp_20260414.json `
  --basket-file experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json `
  --output-root models\gen2\studies\drd_v2_train_liquid_regime_riskadj_hkjp_pilot_20260414
```

# DRD: Dual-Policy Risk-Aware Reinforcement Learning for Portfolio Management

DRD is a market-level, multi-asset portfolio management framework that pairs two specialized
reinforcement-learning experts — an **aggressive** direct-allocation policy (RAT-style) and a
**conservative** direct-allocation policy (EIIE-style) — behind a calibrated risk gate that decides,
tick by tick, which expert should be in control.

Most single-policy RL portfolio managers optimize one strategy for the whole backtest, which makes
them brittle across regime shifts. DRD instead trains two policies that specialize on the regimes
they are meant to handle, and switches between them with a **HybridRiskGate** that fuses rolling
CVaR with a learned downside predictor — giving an auditable, threshold-based trigger for defensive
de-risking instead of a black-box allocation signal.

A paper describing this method in full is currently under double-blind peer review. Citation
details will be added here once it is public.

![DRD architecture: online execution (risk gate + policy bank) and offline calibration (candidate-tick specialization)](docs/assets/architecture.png)

## Method summary

- **Policy bank**: an aggressive expert (`RAT`-style direct actor) and a conservative expert
  (`EIIE`-style direct actor), each trained on the candidate ticks it is meant to govern
  (*candidate-tick specialization*), so neither policy is diluted by regimes it will never be asked
  to act in.
- **HybridRiskGate**: combines rolling CVaR (`ρ_t`) with a centered downside predictor
  (`max(0, p̂_t − 0.5)`) into a single gate score, thresholded against calibrated `θ_low` / `θ_high`
  bands to pick the active expert.
- **Execution controls**: `no_trade_band` and `rebalance_interval` keep turnover and transaction
  costs in check, and a minimum-dwell constraint prevents rapid mode flapping.
- **Auto-calibration**: gate thresholds are derived per market from the training-period downside
  return distribution (`p40` / `p80` quantiles by default) rather than hand-tuned globally.

See [`src/agents/drd_v2_trainer.py`](src/agents/drd_v2_trainer.py) and
[`src/environments/portfolio_env.py`](src/environments/portfolio_env.py) for the implementation, and
[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) for the full experimental trail — including the
failure modes and ablations that motivated each design choice.

## Headline results

Out-of-sample, strict train-period-liquid + sector-cap protocol (5 seeds unless noted; full detail
and baseline comparisons in [`docs/results/`](docs/results/)):

| Market | Protocol | Seeds | Return | MDD | Sharpe |
|---|---|---|---|---|---|
| Japan equity | strict, gate-calibrated | 5 | **+220.4% ± 68.4%** | −14.6% | **1.733** |
| Japan equity | strict, default mainline | 5 | +165.4% ± 11.8% | −27.9% | 1.333 |
| Hong Kong equity | strict, default mainline | 5 | +72.1% ± 7.2% | −20.8% | 0.868 |
| Singapore equity | strict, default mainline | 5 | +52.3% ± 3.5% | −13.1% | 1.169 |
| Australia equity | strict, default mainline | 5 | +27.7% ± 0.5% | −10.1% | 0.699 |
| Daily crypto (10-asset) | tuned gate | 5 | +60.8% ± 29.0% | −45.9% | 0.450 |

On Japan, the gate-calibrated DRD configuration beats every completed baseline under the same
strict protocol, including `EIIE-direct` (+168.3%), `Equal-Weight` (+165.2%), and `Buy-and-Hold`
(+148.8%), while cutting maximum drawdown by more than 20 percentage points relative to
`EIIE-direct`. Full baseline tables (classical, single-policy RL, and literature-style direct
baselines) are in [`docs/results/baseline_comparison_strict.csv`](docs/results/baseline_comparison_strict.csv).

Results are not uniformly positive: on AUS, DRD remains behind the strongest classical/passive
baselines on raw return, and daily crypto has a much wider MDD than equities. Both are discussed
honestly in the experiment log rather than hidden.

## Repository structure

```
.
├── src/
│   ├── agents/            # DRD-v2 trainer, expert policies, baseline model implementations
│   └── environments/      # multi-asset portfolio Gym environments (per-market variants)
├── train_gen2_drd_v2.py   # main DRD-v2 training entry point
├── run_gen2_drd_v2_batch.py   # multi-market / multi-seed batch runner
├── run_jp_drd_v2_tuner.py, run_gen2_market_tuner.py, ...  # search / tuning entry points
├── analyze_*.py           # diagnostics, gating behavior, risk-quantile analysis
├── build_train_liquid_baskets.py  # builds the train-period-liquid + sector-cap basket protocol
├── experiment_params/     # JSON configs for every reported experiment (thresholds, baskets, seeds)
├── data/                  # data-download scripts (raw market data is not redistributed, see below)
├── notebooks/             # exploratory notebooks
└── docs/
    ├── EXPERIMENT_LOG.md  # research log: what was tried, what worked, what didn't
    ├── assets/            # architecture diagram
    └── results/           # curated result summaries (CSV)
```

`models/`, `results/`, and `archive/` are used locally as script output directories and are not
tracked in this repository (see `.gitignore`) — they can grow to several GB per full experiment
sweep.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch, Stable-Baselines3, and Gymnasium.

## Data

Raw OHLCV panels (AUS/HK/JP/SG equities, top-20 liquid names per market, and a 10-asset daily
crypto basket) are not redistributed in this repository. Rebuild them locally with:

```bash
python data/download_data.py            # equity markets
python data/download_crypto_hourly.py   # hourly crypto panel
```

Expected layout is `data/raw/{market}_top20_ohlcv.xlsx` and `data/raw/crypto_*.parquet` — see the
paths referenced in `experiment_params/*.json` for the exact filenames each config expects.

## Reproducing the main results

```bash
python run_gen2_drd_v2_batch.py \
  --markets AUS,HK,JP,SG \
  --seeds 42,43,44,45,46 \
  --param-file experiment_params/drd_v2_leaderboard_params_20260413.json \
  --basket-file experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json \
  --output-root models/gen2/studies/leaderboard_drd_v2_train_liquid_sectorcap_seed42_46_20260413
```

(On Windows PowerShell, replace the trailing `\` line continuations with `` ` ``.) This reproduces
the strict-protocol 5-seed mainline. See `docs/EXPERIMENT_LOG.md` for the parameter files behind
every other reported configuration (gate-calibrated JP, crypto variants, ablations, baselines).

## Status

This is an active research codebase. The dual-policy / DRD-v2 path described above is the current
mainline; earlier single-policy and dual-PPO baselines remain in the repo as legacy comparison
points (`train_gen2.py`, `src/agents/dual_ppo_trainer.py`). See `docs/EXPERIMENT_LOG.md` for what is
still being tuned.

## License

MIT — see [LICENSE](LICENSE).

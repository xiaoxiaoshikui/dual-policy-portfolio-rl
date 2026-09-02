<div align="center">

# DRD: Dual-Policy Risk-Aware Reinforcement Learning for Portfolio Management

**An aggressive expert. A conservative expert. A calibrated gate that knows which one to trust.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](requirements.txt)
[![Status](https://img.shields.io/badge/status-active%20research-orange.svg)](docs/EXPERIMENT_LOG.md)

**Stack:** Python · PyTorch · Stable-Baselines3 · Gymnasium

</div>

---

> [!IMPORTANT]
> **Bottom line:** Under a strict, cost- and constraint-aware backtest protocol, gate-calibrated DRD improves return, drawdown, and Sharpe jointly over every completed baseline on Japan equity and improves drawdown over the strongest baseline on daily crypto — but the gains are not uniform: DRD trails the strongest passive/classical baselines on raw return in Australia, and crypto drawdowns remain much wider than equities'.

DRD is a market-level, multi-asset portfolio management framework that pairs two specialized
reinforcement-learning experts — an **aggressive** direct-allocation policy (RAT-style) and a
**conservative** direct-allocation policy (EIIE-style) — behind a calibrated risk gate that decides,
tick by tick, which expert should be in control.

Most single-policy RL portfolio managers optimize one strategy for an entire backtest, which makes
them brittle across regime shifts. DRD instead trains two policies that specialize on the regimes
they are meant to handle, and switches between them with a **HybridRiskGate** that fuses rolling
CVaR with a learned downside predictor — giving an auditable, threshold-based trigger for defensive
de-risking instead of a black-box allocation signal.

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Headline results](#headline-results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the main results](#reproducing-the-main-results)
- [Status](#status)
- [Citation](#citation)
- [License](#license)

---

## Highlights

- **Dual-policy specialization** — the aggressive and conservative experts each train only on the
  candidate ticks they will actually be asked to act on (*candidate-tick specialization*), instead
  of diluting one policy across every regime.
- **Auditable switching** — the `HybridRiskGate` score is a simple, inspectable function of rolling
  CVaR and a centered downside predictor, thresholded against per-market calibrated bands — not a
  learned black box.
- **Execution-aware by construction** — proportional transaction costs, a `no_trade_band`, and a
  minimum-dwell constraint are part of training and evaluation, not a post-hoc adjustment.
- **Evaluated under a strict protocol** — five markets (AUS/HK/JP/SG equities + daily crypto),
  train-period-liquid + sector-cap asset selection, out-of-sample test windows, 5-seed reporting.

---

## Architecture

At a glance — online execution runs market state through the risk signals and the policy bank at
every tick; offline calibration fits the gate's thresholds once, ahead of training either expert:

```mermaid
flowchart LR
    subgraph ONLINE["Online execution (inference)"]
        direction LR
        MS["Market state<br/>x_t , w̃_t−1"] --> RS["Risk signals<br/>ρ_t (CVaR), p̂_t (downside)"]
        RS -->|risk signals| GATE["HybridRiskGate<br/>g_t = ρ_t + λp·[p̂_t − 0.5]₊"]
        GATE -->|g_t| MODE["Mode m_t<br/>thresholded vs θ_low / θ_high"]
        MS -. contextual .-> RAT["RAT<br/>aggressive expert"]
        MS -. contextual .-> EIIE["EIIE<br/>conservative expert"]
        RAT -->|w_t agg| SEL["Portfolio selector"]
        EIIE -->|w_t con| SEL
        MODE -->|m_t| SEL
        SEL --> EXE["w_t executed"]
    end
```

```mermaid
flowchart LR
    subgraph OFFLINE["Offline calibration & candidate-tick specialization (training time)"]
        direction LR
        TRACE["Gate trace<br/>g_1:T on train set"] --> THRESH["Thresholds<br/>θ_low , θ_high"]
        THRESH --> CAND["Candidate ticks<br/>T_agg , T_con"]
        CAND --> TRAINEXP["Expert training<br/>RAT / aggressive · EIIE / conservative"]
        TRAINEXP --> NOLEAK["No leakage<br/>exclusion band between experts"]
    end
```

<p align="center">
  <img src="docs/assets/architecture.svg" alt="DRD architecture: online execution through the policy bank and HybridRiskGate, plus offline gate calibration and candidate-tick specialization" width="100%">
</p>

**Online execution (inference).** Market state feeds both the risk signals (rolling CVaR `ρ_t` and a
downside predictor `p̂_t`) and the policy bank. The `HybridRiskGate` combines the two risk signals
into a single score `g_t`, which is thresholded into a mode `m_t`; the portfolio selector then
executes the aggressive or conservative expert's proposed weights accordingly.

**Offline calibration (training time).** Gate thresholds `θ_low` / `θ_high` are calibrated from the
training-set gate-score distribution, which defines the candidate ticks each expert specializes on
— with an explicit exclusion band so no tick leaks into both experts' training sets.

See [`src/agents/drd_v2_trainer.py`](src/agents/drd_v2_trainer.py) and
[`src/environments/portfolio_env.py`](src/environments/portfolio_env.py) for the implementation, and
[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) for the full experimental trail — including the
failure modes and ablations that motivated each design choice.

---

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
`EIIE-direct`. On daily crypto, DRD improves MDD from −58.7% (`EIIE-direct`, the strongest crypto
baseline) to −45.9% while also leading on return and Sharpe. Full baseline tables (classical,
single-policy RL, and literature-style direct baselines) are in
[`docs/results/baseline_comparison_strict.csv`](docs/results/baseline_comparison_strict.csv).

> [!WARNING]
> Results are not uniformly positive: on AUS, DRD remains behind the strongest classical/passive
> baselines on raw return, and daily crypto has a much wider MDD than equities. Both are discussed
> honestly in the experiment log rather than hidden.

<p align="center">
  <img src="docs/assets/equity_curves.png" alt="Portfolio value and drawdown curves for DRD and all baselines on Japan equity and daily crypto" width="100%">
</p>

Portfolio value (top) and drawdown depth (bottom) for every method, Japan equity and daily crypto
test periods; the shaded band is DRD's 5-seed mean ± 1 std. On Japan, DRD tracks the field early and
then separates with a shallower drawdown and a steeper late-period climb; the strongest classical
baseline (Mean-Variance) suffers a drawdown past −60% mid-period that DRD avoids.

<p align="center">
  <img src="docs/assets/main_results.png" alt="Risk-return frontier: drawdown depth vs. total return, marker size scaled by Sharpe ratio, for every method on Japan equity and daily crypto" width="100%">
</p>

The same results as a risk–return frontier — x-axis is drawdown depth (smaller/left is better), y-axis
is total return, marker size scales with Sharpe. DRD sits in the top-left on both markets: it is not
a higher-return outlier bought with extra risk, but a joint improvement on return, drawdown, and
Sharpe together.

### Ablation: gate design (Japan)

The gate's design choices — the downside predictor, the switching threshold, and post-hoc
calibration — are not incidental; each measurably moves the return/drawdown/variance trade-off
(`Con Share` = fraction of steps the conservative expert is active):

| Configuration | Seeds | Return | MDD | Sharpe | Con Share |
|---|---|---|---|---|---|
| Strict mainline | 5 | 165.4% ± 13.2% | −27.8% ± 0.5% | 1.333 ± 0.042 | 0.210 ± 0.031 |
| No predictor | 3 | 148.5% ± 5.3% | −27.7% ± 0.7% | 1.262 ± 0.031 | 0.196 ± 0.001 |
| Higher threshold (θ_high q0.88) | 5 | 143.6% ± 7.8% | −27.9% ± 0.5% | 1.204 ± 0.040 | 0.144 ± 0.008 |
| Soft gate | 3 | 149.7% ± 13.0% | −27.8% ± 0.7% | 1.264 ± 0.081 | 0.200 ± 0.009 |
| Tuner winner (no calibration, exploratory) | 5 | 212.1% ± 81.2% | −17.6% ± 8.9% | 1.657 ± 0.501 | 0.205 ± 0.029 |
| **Gate calibration (primary)** | 5 | **220.4% ± 68.4%** | **−14.6% ± 8.1%** | **1.733 ± 0.447** | 0.193 ± 0.020 |

Removing the downside predictor hurts materially; raising the switching threshold alone pushes the
model toward an overly aggressive operating point (lower conservative engagement, lower Sharpe).
Post-hoc gate calibration — binary-searching `θ_high` so the training-period conservative share
lands in a target range — is the cheapest lever, and it does not require retraining either expert
from scratch. Full data: [`docs/results/jp_gate_design_ablation.csv`](docs/results/jp_gate_design_ablation.csv).

### Execution realism

Reported returns already account for proportional transaction costs (20bps Japan, 10bps crypto) and
enforce a `no_trade_band` plus a minimum-dwell constraint on mode switches — the gains above are not
an artifact of unrealistically frequent, cost-free rebalancing.

### The gate in context

<p align="center">
  <img src="docs/assets/regime_showcase.png" alt="DRD's gate score against calibrated thresholds, aligned to portfolio value trajectories on Japan equity and daily crypto" width="100%">
</p>

A single seed, shown end to end. Top: DRD against the strongest classical baseline (Mean-Variance)
and the strongest direct-actor baseline (EIIE). Bottom: the underlying gate score `g_t` against its
calibrated `θ_low` / `θ_high` thresholds, with conservative-mode windows shaded — the switching
decision is a readable time series aligned to realized price action, not a latent variable inside a
black box.

<details>
<summary><strong>Additional analyses (switch-timing direction, walk-forward robustness)</strong></summary>

<p align="center">
  <img src="docs/assets/gating_event_study.png" alt="5-day forward return delta around gate switch events, by market and switch direction" width="100%">
</p>

5-day forward return, relative to each market's unconditional mean, in the days following a gate
switch — split by direction (aggressive→conservative on the left, conservative→aggressive on the
right). Japan and Hong Kong show the pattern you'd want (de-risking ahead of weaker forward returns,
re-risking ahead of stronger ones); it is weaker in Singapore and Australia, i.e. switch timing is
not equally informative in every market.

<p align="center">
  <img src="docs/assets/walkforward_results.png" alt="DRD vs. an inference-only gate variant (DRD-Offline) across sequential walk-forward windows on Hong Kong and Japan" width="100%">
</p>

DRD compared against an inference-only variant (`DRD-Offline`: the gate is evaluated but not
re-calibrated within each window) across sequential walk-forward windows on Hong Kong and Japan. The
two track closely window to window, which is evidence that DRD's edge comes mainly from the trained
expert policies and the calibrated gate design, rather than from continually re-fit gate parameters.

</details>

---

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
    ├── assets/            # architecture diagram + result figures
    └── results/           # curated result summaries (CSV)
```

`models/`, `results/`, and `archive/` are used locally as script output directories and are not
tracked in this repository (see `.gitignore`) — they can grow to several GB per full experiment
sweep.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch, Stable-Baselines3, and Gymnasium.

---

## Data

Raw OHLCV panels (AUS/HK/JP/SG equities, top-20 liquid names per market, and a 10-asset daily
crypto basket) are not redistributed in this repository. Rebuild them locally with:

```bash
python data/download_data.py            # equity markets
python data/download_crypto_hourly.py   # hourly crypto panel
```

Expected layout is `data/raw/{market}_top20_ohlcv.xlsx` and `data/raw/crypto_*.parquet` — see the
paths referenced in `experiment_params/*.json` for the exact filenames each config expects.

---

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

---

## Status

This is an active research codebase. The dual-policy / DRD-v2 path described above is the current
mainline; earlier single-policy and dual-PPO baselines remain in the repo as legacy comparison
points (`train_gen2.py`, `src/agents/dual_ppo_trainer.py`). See `docs/EXPERIMENT_LOG.md` for what is
still being tuned.

---

## Citation

> [!NOTE]
> A paper describing this method in full is currently under double-blind peer review. Citation
> details will be added here once it is public.

---

## License

MIT — see [LICENSE](LICENSE).

"""
Train one market-level dual-policy portfolio model per market.

Example:
    python train_gen2.py --market AUS
    python train_gen2.py --market HK --num-assets 10 --timesteps-agg 20000 --timesteps-con 20000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.download_data import TICKERS
from src.agents import DualPPOTrainer, RiskPenaltyWrapper, SlidingWindowRiskMeasure
from src.environments import PortfolioMarketEnv


RAW_FILE_BY_MARKET = {
    "AUS": Path("data/raw/aus_top20_ohlcv.xlsx"),
    "HK": Path("data/raw/hk_top20_ohlcv.xlsx"),
    "JP": Path("data/raw/jp_top20_ohlcv.xlsx"),
    "SG": Path("data/raw/sg_top20_ohlcv.xlsx"),
    "CRYPTO": Path("data/raw/crypto_top20_ohlcv.xlsx"),
    "CRYPTO_H1": Path("data/raw/crypto_top20_ohlcv_h1.parquet"),
}

MARKET_TRADE_FEES = {
    "AUS": 0.0010,
    "HK": 0.0025,
    "JP": 0.0020,
    "SG": 0.0015,
    "CRYPTO": 0.0015,
    "CRYPTO_H1": 0.0015,
}

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

TICKER_NOTES = {
    "AUS": {
        "SVW AU Equity": {
            "actual_download_ticker": "SGH.AX",
            "reason": "Legacy constituent ticker was unavailable in the refreshed Yahoo dataset, so a proxy ticker was used.",
        }
    },
    "HK": {
        "2388 HK Equity": {
            "actual_download_ticker": "2388.HK",
            "reason": "Added to keep the Hong Kong basket at 20 names after 0011.HK became unavailable following delisting.",
        }
    },
    "SG": {
        "JCNC SP Equity": {
            "actual_download_ticker": "C07.SI",
            "reason": "Yahoo-compatible Singapore ticker mapping correction.",
        },
        "ST SP Equity": {
            "actual_download_ticker": "Z74.SI",
            "reason": "Yahoo-compatible Singapore ticker mapping correction.",
        },
        "YZJSGD SP Equity": {
            "actual_download_ticker": "BS6.SI",
            "reason": "Yahoo-compatible Singapore ticker mapping correction.",
        },
    },
}


def rolling_cvar_from_losses(
    losses: np.ndarray,
    window_size: int,
    confidence_level: float,
) -> np.ndarray:
    values: list[float] = []
    for end in range(1, len(losses) + 1):
        start = max(0, end - window_size)
        window = np.sort(losses[start:end])[::-1]
        n_tail = max(1, int((1.0 - confidence_level) * len(window)))
        values.append(float(window[:n_tail].mean()))
    return np.asarray(values, dtype=np.float32)


def estimate_conservative_share(
    signal: np.ndarray,
    theta_high: float,
    theta_low: float,
    min_dwell_steps: int,
) -> dict[str, float]:
    mode = "agg"
    mode_steps = 0
    con_steps = 0
    switches = 0

    for score in signal:
        can_switch = mode_steps >= min_dwell_steps
        if mode == "agg" and can_switch and score > theta_high:
            mode = "con"
            mode_steps = 0
            switches += 1
        elif mode == "con" and can_switch and score < theta_low:
            mode = "agg"
            mode_steps = 0
            switches += 1
        if mode == "con":
            con_steps += 1
        mode_steps += 1

    total = max(1, len(signal))
    return {
        "estimated_con_share": round(float(con_steps / total), 6),
        "estimated_switches": int(switches),
    }


def calibrate_thresholds_from_panel(
    df_train: pd.DataFrame,
    selected_assets: list[str],
    *,
    risk_window: int,
    confidence_level: float,
    theta_high_quantile: float,
    theta_low_quantile: float,
    min_dwell_steps: int,
) -> dict:
    close = df_train.xs("Close", axis=1, level=1).loc[:, selected_assets]
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if returns.empty:
        raise RuntimeError("Not enough training rows remain to calibrate thresholds.")

    equal_weight_ret = returns.mean(axis=1).to_numpy(dtype=np.float32)
    reward = np.log(np.clip(1.0 + equal_weight_ret, 1e-8, None))
    downside_losses = np.maximum(0.0, -reward).astype(np.float32)
    signal = rolling_cvar_from_losses(
        losses=downside_losses,
        window_size=risk_window,
        confidence_level=confidence_level,
    )

    theta_high = float(np.quantile(signal, theta_high_quantile))
    theta_low = float(np.quantile(signal, theta_low_quantile))
    regime = estimate_conservative_share(
        signal=signal,
        theta_high=theta_high,
        theta_low=theta_low,
        min_dwell_steps=min_dwell_steps,
    )
    quantiles = {
        "p25": round(float(np.quantile(signal, 0.25)), 6),
        "p40": round(float(np.quantile(signal, 0.40)), 6),
        "p50": round(float(np.quantile(signal, 0.50)), 6),
        "p75": round(float(np.quantile(signal, 0.75)), 6),
        "p80": round(float(np.quantile(signal, 0.80)), 6),
        "p95": round(float(np.quantile(signal, 0.95)), 6),
    }
    return {
        "method": "train_equal_weight_downside_cvar_quantiles",
        "train_rows_used": int(len(returns)),
        "risk_window": int(risk_window),
        "confidence_level": float(confidence_level),
        "theta_high_quantile": float(theta_high_quantile),
        "theta_low_quantile": float(theta_low_quantile),
        "suggested_theta_high": round(theta_high, 6),
        "suggested_theta_low": round(theta_low, 6),
        "min_dwell_steps": int(min_dwell_steps),
        **quantiles,
        **regime,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one market-level dual-policy portfolio model."
    )
    parser.add_argument("--market", choices=sorted(RAW_FILE_BY_MARKET.keys()), required=True)
    parser.add_argument("--data-file", default=None, help="Optional local Excel override.")
    parser.add_argument("--num-assets", type=int, default=10, help="Number of assets to include in the market state.")
    parser.add_argument(
        "--assets",
        default=None,
        help="Comma-separated explicit asset list. Overrides --num-assets.",
    )
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-agg", type=int, default=50_000)
    parser.add_argument("--timesteps-con", type=int, default=30_000)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--theta-high", type=float, default=0.02)
    parser.add_argument("--theta-low", type=float, default=0.01)
    parser.add_argument(
        "--auto-calibrate-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Calibrate theta_high/theta_low from train-period downside CVaR quantiles.",
    )
    parser.add_argument("--theta-high-quantile", type=float, default=0.8)
    parser.add_argument("--theta-low-quantile", type=float, default=0.4)
    parser.add_argument("--min-dwell-steps", type=int, default=5)
    parser.add_argument("--lambda-risk", type=float, default=0.5)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--risk-window", type=int, default=5)
    parser.add_argument(
        "--policy-net-arch",
        default="64,64",
        help="Comma-separated MLP hidden layer sizes for both PPO policies (e.g. '64,64').",
    )
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: models/gen2/<market>/run_<timestamp>",
    )
    return parser.parse_args()


def load_market_panel(
    market: str,
    data_file: str | None,
    num_assets: int,
    explicit_assets: list[str] | None,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    path = Path(data_file) if data_file else RAW_FILE_BY_MARKET[market]
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, header=[0, 1], index_col=0)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
    elif path.suffix.lower() in {".pkl", ".pickle"}:
        df = pd.read_pickle(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
    else:
        raise ValueError(f"Unsupported market data format: {path.suffix}")
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        raise ValueError("Expected MultiIndex columns (asset, field) in the market data file.")

    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()

    available_assets = list(dict.fromkeys(df.columns.get_level_values(0)))
    close = df.xs("Close", axis=1, level=1).loc[:, available_assets]
    coverage = close.notna().sum().astype(int)

    if explicit_assets:
        missing_assets = [asset for asset in explicit_assets if asset not in available_assets]
        if missing_assets:
            raise ValueError(f"Requested assets not found in dataset: {missing_assets}")
        selected_assets = explicit_assets
    else:
        selected_assets = list(
            coverage.sort_values(ascending=False, kind="stable").head(num_assets).index
        )

    if len(selected_assets) < 2:
        raise ValueError("Need at least two assets to build a portfolio market environment.")

    required_cols = pd.MultiIndex.from_tuples(
        [(asset, field) for asset in selected_assets for field in OHLCV]
    )
    panel = df.loc[:, required_cols].copy().dropna().sort_index()
    if len(panel) == 0:
        raise RuntimeError("No overlapping rows remain after selecting the requested assets.")

    coverage_dict = {asset: int(coverage[asset]) for asset in selected_assets}
    return panel, selected_assets, coverage_dict


def save_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def history_to_frame(history: list[dict]) -> pd.DataFrame:
    if not history:
        return pd.DataFrame()

    rows = []
    for item in history:
        row = {
            "episode_id": item.get("episode_id"),
            "date": item["date"],
            "portfolio_value": item["portfolio_value"],
            "reward": item["reward"],
            "gross_return": item["gross_return"],
            "turnover": item["turnover"],
            "cost_rate": item["cost_rate"],
            "mode": item.get("mode"),
            "risk": item.get("risk"),
        }
        weights = item.get("weights")
        asset_names = item.get("asset_names", [])
        if weights is not None and len(asset_names) + 1 == len(weights):
            for asset_name, weight in zip(asset_names, weights[:-1]):
                row[f"w_{asset_name}"] = float(weight)
            row["w_CASH"] = float(weights[-1])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_eval_history(eval_history: pd.DataFrame) -> dict:
    if eval_history.empty:
        return {
            "final_value": None,
            "total_return_pct": None,
            "max_drawdown_pct": None,
            "sharpe_ratio": None,
            "eval_steps": 0,
            "eval_switches": None,
            "eval_agg_share": None,
            "eval_con_share": None,
        }

    values = eval_history["portfolio_value"].astype(float)
    running_peak = values.cummax()
    drawdown = values / running_peak - 1.0

    daily_rewards = eval_history["reward"].astype(float)
    reward_std = float(daily_rewards.std())
    if reward_std > 1e-8:
        sharpe = round(float(daily_rewards.mean() / reward_std * np.sqrt(252)), 4)
    else:
        sharpe = 0.0

    summary = {
        "final_value": round(float(values.iloc[-1]), 6),
        "total_return_pct": round(float((values.iloc[-1] - 1.0) * 100.0), 6),
        "max_drawdown_pct": round(float(drawdown.min() * 100.0), 6),
        "sharpe_ratio": sharpe,
        "eval_steps": int(len(eval_history)),
        "eval_switches": None,
        "eval_agg_share": None,
        "eval_con_share": None,
    }

    if "mode" in eval_history.columns:
        modes = eval_history["mode"].astype(str)
        summary["eval_switches"] = int((modes != modes.shift(1)).fillna(False).sum())
        summary["eval_agg_share"] = round(float((modes == "agg").mean()), 6)
        summary["eval_con_share"] = round(float((modes == "con").mean()), 6)
    return summary


def main() -> None:
    args = parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be in (0, 1).")
    if not 0 < args.theta_low_quantile < 1 or not 0 < args.theta_high_quantile < 1:
        raise ValueError("--theta-low-quantile and --theta-high-quantile must be in (0, 1).")
    if args.theta_low_quantile >= args.theta_high_quantile:
        raise ValueError("--theta-low-quantile must be smaller than --theta-high-quantile.")
    if args.min_dwell_steps < 0:
        raise ValueError("--min-dwell-steps must be >= 0.")

    market = args.market.upper()
    explicit_assets = None
    if args.assets:
        explicit_assets = [asset.strip() for asset in args.assets.split(",") if asset.strip()]

    panel, selected_assets, coverage = load_market_panel(
        market=market,
        data_file=args.data_file,
        num_assets=args.num_assets,
        explicit_assets=explicit_assets,
    )

    run_name = pd.Timestamp.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path("models") / "gen2" / market.lower() / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    split = int(len(panel) * args.train_ratio)
    df_train = panel.iloc[:split].copy()
    df_test = panel.iloc[split:].copy()

    if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
        raise RuntimeError("Not enough rows for the requested window size after the train/test split.")

    threshold_calibration = None
    resolved_theta_high = float(args.theta_high)
    resolved_theta_low = float(args.theta_low)
    if args.auto_calibrate_thresholds:
        threshold_calibration = calibrate_thresholds_from_panel(
            df_train=df_train,
            selected_assets=selected_assets,
            risk_window=args.risk_window,
            confidence_level=args.confidence_level,
            theta_high_quantile=args.theta_high_quantile,
            theta_low_quantile=args.theta_low_quantile,
            min_dwell_steps=args.min_dwell_steps,
        )
        resolved_theta_high = float(threshold_calibration["suggested_theta_high"])
        resolved_theta_low = float(threshold_calibration["suggested_theta_low"])

    if resolved_theta_low >= resolved_theta_high:
        raise ValueError("Resolved theta_low must be smaller than resolved theta_high.")

    trade_fee = MARKET_TRADE_FEES[market]
    requested_config = vars(args).copy()
    run_config = {
        **requested_config,
        "resolved_theta_high": round(resolved_theta_high, 6),
        "resolved_theta_low": round(resolved_theta_low, 6),
    }
    metadata = {
        "market": market,
        "data_file": str(args.data_file or RAW_FILE_BY_MARKET[market]),
        "selected_assets": selected_assets,
        "selected_asset_download_tickers": {
            asset: TICKERS[market][asset] for asset in selected_assets
        },
        "selected_asset_ticker_notes": {
            asset: TICKER_NOTES.get(market, {}).get(asset)
            for asset in selected_assets
            if asset in TICKER_NOTES.get(market, {})
        },
        "asset_coverage_rows": coverage,
        "num_assets": len(selected_assets),
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "date_start": str(panel.index.min().date()),
        "date_end": str(panel.index.max().date()),
        "trade_fee": trade_fee,
        "window_size": args.window_size,
        "auto_calibrate_thresholds": bool(args.auto_calibrate_thresholds),
        "resolved_theta_high": round(resolved_theta_high, 6),
        "resolved_theta_low": round(resolved_theta_low, 6),
    }
    save_json(output_dir / "run_config.json", run_config)
    save_json(output_dir / "market_metadata.json", metadata)
    if threshold_calibration is not None:
        save_json(output_dir / "threshold_calibration.json", threshold_calibration)

    print("=" * 60)
    print(f"Market: {market}")
    print(f"Assets: {len(selected_assets)}")
    print(f"Selected: {selected_assets}")
    print(f"Rows: train={len(df_train)}, test={len(df_test)}")
    print(f"Trade fee: {trade_fee:.4f}")
    print(
        "Thresholds: "
        f"theta_high={resolved_theta_high:.6f}, theta_low={resolved_theta_low:.6f}"
        + (" [auto-calibrated]" if threshold_calibration is not None else "")
    )

    risk_measure = SlidingWindowRiskMeasure(
        confidence_level=args.confidence_level,
        window_size=args.risk_window,
    )

    env_agg = PortfolioMarketEnv(
        df_train,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_train)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
    )
    env_con_base = PortfolioMarketEnv(
        df_train,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_train)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
    )
    env_con = RiskPenaltyWrapper(
        env_con_base,
        risk_measure=risk_measure,
        lambda_risk=args.lambda_risk,
    )

    net_arch = [int(x) for x in args.policy_net_arch.split(",") if x.strip()]

    trainer = DualPPOTrainer(
        env_agg=env_agg,
        env_con=env_con,
        risk_measure=risk_measure,
        theta_high=resolved_theta_high,
        theta_low=resolved_theta_low,
        min_dwell_steps=args.min_dwell_steps,
        verbose=args.verbose,
        ppo_kwargs={
            "seed": args.seed,
            "n_steps": args.ppo_n_steps,
            "batch_size": args.ppo_batch_size,
            "learning_rate": args.learning_rate,
            "device": args.device,
            "policy_kwargs": {"net_arch": net_arch},
        },
    )
    trainer.train(
        total_timesteps_agg=args.timesteps_agg,
        total_timesteps_con=args.timesteps_con,
    )
    training_diagnostics = trainer.get_training_diagnostics()
    training_diagnostics["training_scheme"] = "dual_online_switch"
    training_diagnostics["seed"] = int(args.seed)
    save_json(output_dir / "training_diagnostics.json", training_diagnostics)

    env_test = PortfolioMarketEnv(
        df_test,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_test)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
    )
    rewards, eval_history_raw = trainer.test(
        env_test,
        n_episodes=args.eval_episodes,
        seed=args.seed,
        deterministic=True,
        capture_history=True,
    )

    model_prefix = output_dir / f"{market.lower()}_market_dual"
    trainer.save(str(model_prefix))

    eval_history = history_to_frame(eval_history_raw)
    if not eval_history.empty:
        eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)

    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": "dual_online_switch",
                "seed": int(args.seed),
                "num_assets": len(selected_assets),
                "episodes": len(rewards),
                "mean_reward": round(float(np.mean(rewards)), 6),
                "std_reward": round(float(np.std(rewards)), 6),
                "min_reward": round(float(np.min(rewards)), 6),
                "max_reward": round(float(np.max(rewards)), 6),
                "final_value": eval_summary["final_value"],
                "total_return_pct": eval_summary["total_return_pct"],
                "max_drawdown_pct": eval_summary["max_drawdown_pct"],
                "sharpe_ratio": eval_summary["sharpe_ratio"],
                "eval_steps": eval_summary["eval_steps"],
                "eval_switches": eval_summary["eval_switches"],
                "eval_agg_share": eval_summary["eval_agg_share"],
                "eval_con_share": eval_summary["eval_con_share"],
                "agg_effective_samples": training_diagnostics["modes"]["agg"]["effective_samples"],
                "con_effective_samples": training_diagnostics["modes"]["con"]["effective_samples"],
                "agg_avg_segment_length": training_diagnostics["modes"]["agg"]["avg_segment_length"],
                "con_avg_segment_length": training_diagnostics["modes"]["con"]["avg_segment_length"],
                "agg_update_count": training_diagnostics["modes"]["agg"]["update_count"],
                "con_update_count": training_diagnostics["modes"]["con"]["update_count"],
                "sample_imbalance_ratio": training_diagnostics["sample_imbalance_ratio"],
            }
        ]
    )
    summary.to_csv(output_dir / "market_eval.csv", index=False)

    print("=" * 60)
    print(summary.to_string(index=False))
    print(f"Saved artifacts -> {output_dir}")


if __name__ == "__main__":
    main()

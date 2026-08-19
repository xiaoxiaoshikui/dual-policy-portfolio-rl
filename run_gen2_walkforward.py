"""
Lightweight walk-forward study for Gen2 market-level portfolio models.

This focuses on comparing:
- dual_online_switch
- dual_independent_switch

The script uses trailing rolling windows so the study stays lightweight while
still testing robustness across multiple market periods.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from train_gen2 import (
    MARKET_TRADE_FEES,
    RAW_FILE_BY_MARKET,
    history_to_frame,
    load_market_panel,
    save_json,
    summarize_eval_history,
)
from train_gen2_baseline import build_training_diagnostics, evaluate_dual_independent_switch
from src.agents import DualPPOTrainer, RiskPenaltyWrapper, SlidingWindowRiskMeasure
from src.environments import PortfolioMarketEnv


DEFAULT_PARAMS = {
    "HK": {
        "theta_high": 0.018,
        "theta_low": 0.008,
        "risk_window": 10,
        "min_dwell_steps": 8,
        "lambda_risk": 0.6,
    },
    "JP": {
        "theta_high": 0.018,
        "theta_low": 0.008,
        "risk_window": 5,
        "min_dwell_steps": 5,
        "lambda_risk": 0.5,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a lightweight walk-forward study for Gen2.")
    parser.add_argument("--market", choices=["HK", "JP"], required=True)
    parser.add_argument(
        "--methods",
        default="dual_online_switch,dual_independent_switch",
        help="Comma-separated list of methods.",
    )
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-rows", type=int, default=2016, help="Approx. 8 years of trading days.")
    parser.add_argument("--test-rows", type=int, default=252, help="Approx. 1 year of trading days.")
    parser.add_argument("--step-rows", type=int, default=252)
    parser.add_argument("--num-windows", type=int, default=3)
    parser.add_argument("--timesteps-agg", type=int, default=50000)
    parser.add_argument("--timesteps-con", type=int, default=30000)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--policy-net-arch", default="64,64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: models/gen2/studies/walkforward_<market>_<timestamp>",
    )
    return parser.parse_args()


def parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_window_specs(total_rows: int, train_rows: int, test_rows: int, step_rows: int, num_windows: int) -> list[dict]:
    required_rows = train_rows + test_rows + step_rows * max(0, num_windows - 1)
    if total_rows < required_rows:
        raise ValueError(
            "Not enough rows for the requested walk-forward setup. "
            f"total_rows={total_rows}, required_rows={required_rows}"
        )

    start = total_rows - required_rows
    windows: list[dict] = []
    for window_id in range(num_windows):
        train_start = start + window_id * step_rows
        train_end = train_start + train_rows
        test_end = train_end + test_rows
        windows.append(
            {
                "window_id": window_id,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": train_end,
                "test_end": test_end,
            }
        )
    return windows


def make_env(df: pd.DataFrame, window_size: int, trade_fee: float, initial_cash: float) -> PortfolioMarketEnv:
    return PortfolioMarketEnv(
        df,
        window_size=window_size,
        frame_bound=(window_size, len(df)),
        trade_fee=trade_fee,
        initial_cash=initial_cash,
    )


def run_dual_online(
    args: argparse.Namespace,
    market: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    params: dict,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk_measure = SlidingWindowRiskMeasure(
        confidence_level=args.confidence_level,
        window_size=params["risk_window"],
    )
    env_agg = make_env(df_train, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    env_con_base = make_env(df_train, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    env_con = RiskPenaltyWrapper(
        env_con_base,
        risk_measure=risk_measure,
        lambda_risk=params["lambda_risk"],
    )
    net_arch = [int(x) for x in args.policy_net_arch.split(",") if x.strip()]

    trainer = DualPPOTrainer(
        env_agg=env_agg,
        env_con=env_con,
        risk_measure=risk_measure,
        theta_high=params["theta_high"],
        theta_low=params["theta_low"],
        min_dwell_steps=params["min_dwell_steps"],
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

    env_test = make_env(df_test, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    rewards, eval_history_raw = trainer.test(
        env_test,
        n_episodes=args.eval_episodes,
        seed=args.seed,
        deterministic=True,
        capture_history=True,
    )

    trainer.save(str(output_dir / f"{market.lower()}_market_dual"))
    eval_history = history_to_frame(eval_history_raw)
    eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)

    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": "dual_online_switch",
                "seed": int(args.seed),
                "episodes": len(rewards),
                "mean_reward": round(float(np.mean(rewards)), 6),
                "std_reward": round(float(np.std(rewards)), 6),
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
    return summary, eval_history


def run_dual_independent(
    args: argparse.Namespace,
    market: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    params: dict,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common_ppo_kwargs = {
        "seed": args.seed,
        "n_steps": args.ppo_n_steps,
        "batch_size": args.ppo_batch_size,
        "learning_rate": args.learning_rate,
        "device": args.device,
        "policy_kwargs": {"net_arch": [int(x) for x in args.policy_net_arch.split(",") if x.strip()]},
    }
    risk_measure_train = SlidingWindowRiskMeasure(
        confidence_level=args.confidence_level,
        window_size=params["risk_window"],
    )
    env_agg = make_env(df_train, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    env_con_base = make_env(df_train, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    env_con = RiskPenaltyWrapper(
        env_con_base,
        risk_measure=risk_measure_train,
        lambda_risk=params["lambda_risk"],
    )
    model_agg = PPO("MlpPolicy", env_agg, verbose=args.verbose, **common_ppo_kwargs)
    model_con = PPO("MlpPolicy", env_con, verbose=args.verbose, **common_ppo_kwargs)
    model_agg.learn(total_timesteps=args.timesteps_agg, progress_bar=False)
    model_con.learn(total_timesteps=args.timesteps_con, progress_bar=False)

    env_test = make_env(df_test, args.window_size, MARKET_TRADE_FEES[market], args.initial_cash)
    eval_risk_measure = SlidingWindowRiskMeasure(
        confidence_level=args.confidence_level,
        window_size=params["risk_window"],
    )
    rewards, eval_history_raw = evaluate_dual_independent_switch(
        model_agg=model_agg,
        model_con=model_con,
        env=env_test,
        risk_measure=eval_risk_measure,
        theta_high=params["theta_high"],
        theta_low=params["theta_low"],
        min_dwell_steps=params["min_dwell_steps"],
        n_episodes=args.eval_episodes,
        seed=args.seed,
        deterministic=True,
    )
    model_agg.save(str(output_dir / f"{market.lower()}_independent_agg"))
    model_con.save(str(output_dir / f"{market.lower()}_independent_con"))
    training_args = argparse.Namespace(
        timesteps_agg=args.timesteps_agg,
        timesteps_con=args.timesteps_con,
        timesteps_single=None,
        ppo_n_steps=args.ppo_n_steps,
        theta_high=params["theta_high"],
        theta_low=params["theta_low"],
        min_dwell_steps=params["min_dwell_steps"],
        lambda_risk=params["lambda_risk"],
        seed=args.seed,
    )
    training_diagnostics = build_training_diagnostics(
        args=training_args,
        method="dual_independent_switch",
    )
    save_json(output_dir / "training_diagnostics.json", training_diagnostics)

    eval_history = history_to_frame(eval_history_raw)
    eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)
    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": "dual_independent_switch",
                "seed": int(args.seed),
                "episodes": len(rewards),
                "mean_reward": round(float(np.mean(rewards)), 6),
                "std_reward": round(float(np.std(rewards)), 6),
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
    return summary, eval_history


def main() -> None:
    args = parse_args()
    market = args.market.upper()
    methods = parse_csv_list(args.methods)
    explicit_assets = parse_csv_list(args.assets)

    panel, selected_assets, coverage = load_market_panel(
        market=market,
        data_file=args.data_file,
        num_assets=args.num_assets,
        explicit_assets=explicit_assets or None,
    )
    windows = build_window_specs(
        total_rows=len(panel),
        train_rows=args.train_rows,
        test_rows=args.test_rows,
        step_rows=args.step_rows,
        num_windows=args.num_windows,
    )

    output_root = (
        Path(args.output_root)
        if args.output_root
        else Path("models") / "gen2" / "studies" / f"walkforward_{market.lower()}_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    params = DEFAULT_PARAMS[market]
    save_json(
        output_root / "study_config.json",
        {
            "market": market,
            "methods": methods,
            "selected_assets": selected_assets,
            "coverage": coverage,
            "params": params,
            "windows": windows,
            "args": vars(args),
        },
    )

    run_rows: list[dict] = []
    for spec in windows:
        df_train = panel.iloc[spec["train_start"] : spec["train_end"]].copy()
        df_test = panel.iloc[spec["test_start"] : spec["test_end"]].copy()
        if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
            raise RuntimeError(f"Window {spec['window_id']} is too short for window_size={args.window_size}.")

        window_meta = {
            **spec,
            "train_date_start": str(df_train.index.min()),
            "train_date_end": str(df_train.index.max()),
            "test_date_start": str(df_test.index.min()),
            "test_date_end": str(df_test.index.max()),
        }

        for method in methods:
            run_dir = output_root / method / f"window_{spec['window_id']:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            save_json(run_dir / "window_metadata.json", window_meta)
            save_json(run_dir / "run_config.json", {"market": market, "method": method, "params": params, **vars(args)})

            if method == "dual_online_switch":
                summary, _ = run_dual_online(args, market, df_train, df_test, params, run_dir)
            elif method == "dual_independent_switch":
                summary, _ = run_dual_independent(args, market, df_train, df_test, params, run_dir)
            else:
                raise ValueError(f"Unsupported method: {method}")

            row = summary.iloc[0].to_dict()
            row.update(
                {
                    "window_id": spec["window_id"],
                    "train_date_start": window_meta["train_date_start"],
                    "train_date_end": window_meta["train_date_end"],
                    "test_date_start": window_meta["test_date_start"],
                    "test_date_end": window_meta["test_date_end"],
                }
            )
            run_rows.append(row)

    study_runs = pd.DataFrame(run_rows).sort_values(["training_scheme", "window_id"])
    study_runs.to_csv(output_root / "study_runs.csv", index=False)

    agg = (
        study_runs.groupby(["market", "training_scheme"], as_index=False)
        .agg(
            num_windows=("window_id", "count"),
            total_return_pct_mean=("total_return_pct", "mean"),
            total_return_pct_std=("total_return_pct", "std"),
            max_drawdown_pct_mean=("max_drawdown_pct", "mean"),
            max_drawdown_pct_std=("max_drawdown_pct", "std"),
            sharpe_ratio_mean=("sharpe_ratio", "mean"),
            eval_switches_mean=("eval_switches", "mean"),
            eval_con_share_mean=("eval_con_share", "mean"),
        )
    )
    agg.to_csv(output_root / "study_summary.csv", index=False)
    print(agg.to_string(index=False))
    print(f"Saved study -> {output_root}")


if __name__ == "__main__":
    main()

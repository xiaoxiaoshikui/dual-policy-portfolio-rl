"""
Train market-level Gen2 baselines for control experiments.

Methods
-------
- single_ppo: one PPO policy trained on the portfolio environment.
- dual_independent_switch: aggressive and conservative PPO policies trained
  independently, then switched only at evaluation time.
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
from src.agents import RiskPenaltyWrapper, SlidingWindowRiskMeasure
from src.environments import PortfolioMarketEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Gen2 control baselines for market-level portfolio experiments."
    )
    parser.add_argument("--market", choices=sorted(RAW_FILE_BY_MARKET.keys()), required=True)
    parser.add_argument(
        "--method",
        choices=["single_ppo", "dual_independent_switch"],
        required=True,
    )
    parser.add_argument("--data-file", default=None, help="Optional local Excel override.")
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None, help="Comma-separated explicit asset list.")
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-agg", type=int, default=50_000)
    parser.add_argument("--timesteps-con", type=int, default=30_000)
    parser.add_argument(
        "--timesteps-single",
        type=int,
        default=None,
        help="Defaults to timesteps_agg + timesteps_con.",
    )
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--theta-high", type=float, default=0.02)
    parser.add_argument("--theta-low", type=float, default=0.01)
    parser.add_argument("--min-dwell-steps", type=int, default=5)
    parser.add_argument("--lambda-risk", type=float, default=0.5)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--risk-window", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def _copy_history(history: list[dict], episode_id: int) -> list[dict]:
    copied: list[dict] = []
    for item in history:
        row = dict(item)
        row["episode_id"] = int(episode_id)
        weights = row.get("weights")
        if isinstance(weights, np.ndarray):
            row["weights"] = weights.copy()
        copied.append(row)
    return copied


def _maybe_switch_mode(
    mode: str,
    mode_steps: int,
    risk: float,
    theta_high: float,
    theta_low: float,
    min_dwell_steps: int,
) -> tuple[str, int]:
    can_switch = mode_steps >= min_dwell_steps
    next_mode = mode
    next_steps = mode_steps
    if mode == "agg" and can_switch and risk > theta_high:
        next_mode = "con"
        next_steps = 0
    elif mode == "con" and can_switch and risk < theta_low:
        next_mode = "agg"
        next_steps = 0
    return next_mode, next_steps


def evaluate_single_policy(
    model: PPO,
    env: PortfolioMarketEnv,
    n_episodes: int,
    seed: int,
    deterministic: bool = True,
) -> tuple[list[float], list[dict]]:
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    history: list[dict] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done = False
        ep_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            info["mode"] = "agg"
            info["risk"] = None
            ep_reward += float(reward)

        rewards.append(ep_reward)
        history.extend(_copy_history(env.history, episode_id=ep))
    return rewards, history


def evaluate_dual_independent_switch(
    model_agg: PPO,
    model_con: PPO,
    env: PortfolioMarketEnv,
    risk_measure: SlidingWindowRiskMeasure,
    theta_high: float,
    theta_low: float,
    min_dwell_steps: int,
    n_episodes: int,
    seed: int,
    deterministic: bool = True,
) -> tuple[list[float], list[dict]]:
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    history: list[dict] = []

    for ep in range(n_episodes):
        risk_measure.reset()
        mode = "agg"
        mode_steps = 0

        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done = False
        ep_reward = 0.0

        while not done:
            risk_before = risk_measure.compute_risk()
            mode, mode_steps = _maybe_switch_mode(
                mode=mode,
                mode_steps=mode_steps,
                risk=risk_before,
                theta_high=theta_high,
                theta_low=theta_low,
                min_dwell_steps=min_dwell_steps,
            )
            model = model_con if mode == "con" else model_agg

            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)

            risk_measure.update(-float(reward))
            mode_steps += 1
            info["mode"] = mode
            info["risk"] = float(risk_before)
            ep_reward += float(reward)

            if not done:
                mode, mode_steps = _maybe_switch_mode(
                    mode=mode,
                    mode_steps=mode_steps,
                    risk=risk_measure.compute_risk(),
                    theta_high=theta_high,
                    theta_low=theta_low,
                    min_dwell_steps=min_dwell_steps,
                )

        rewards.append(ep_reward)
        history.extend(_copy_history(env.history, episode_id=ep))
    return rewards, history


def make_mode_stats(
    requested_timesteps: int,
    n_steps: int,
    effective_samples: int,
) -> dict:
    update_count = int(np.ceil(effective_samples / max(1, n_steps))) if effective_samples > 0 else 0
    return {
        "requested_timesteps": int(requested_timesteps),
        "segment_count": int(1 if effective_samples > 0 else 0),
        "avg_segment_length": round(float(effective_samples), 4) if effective_samples > 0 else 0.0,
        "median_segment_length": round(float(effective_samples), 4) if effective_samples > 0 else 0.0,
        "min_segment_length": int(effective_samples) if effective_samples > 0 else 0,
        "max_segment_length": int(effective_samples) if effective_samples > 0 else 0,
        "segments_shorter_than_threshold": 0,
        "short_segment_threshold": int(max(2, n_steps)),
        "short_segment_ratio": 0.0,
        "effective_samples": int(effective_samples),
        "sample_coverage_ratio": round(float(effective_samples / max(1, requested_timesteps)), 4)
        if requested_timesteps > 0
        else None,
        "update_count": update_count,
        "avg_update_batch_size": round(float(effective_samples / max(1, update_count)), 4)
        if update_count > 0
        else 0.0,
        "env_steps_per_update": round(float(effective_samples / max(1, update_count)), 4)
        if update_count > 0
        else None,
        "sample_share": None,
    }


def build_training_diagnostics(args: argparse.Namespace, method: str) -> dict:
    if method == "single_ppo":
        single_steps = int(args.timesteps_single or (args.timesteps_agg + args.timesteps_con))
        agg_stats = make_mode_stats(
            requested_timesteps=single_steps,
            n_steps=args.ppo_n_steps,
            effective_samples=single_steps,
        )
        con_stats = make_mode_stats(
            requested_timesteps=0,
            n_steps=args.ppo_n_steps,
            effective_samples=0,
        )
        agg_stats["sample_share"] = 1.0
        con_stats["sample_share"] = 0.0
        imbalance = None
        env_steps = single_steps
    else:
        agg_stats = make_mode_stats(
            requested_timesteps=args.timesteps_agg,
            n_steps=args.ppo_n_steps,
            effective_samples=args.timesteps_agg,
        )
        con_stats = make_mode_stats(
            requested_timesteps=args.timesteps_con,
            n_steps=args.ppo_n_steps,
            effective_samples=args.timesteps_con,
        )
        total = max(1, args.timesteps_agg + args.timesteps_con)
        agg_stats["sample_share"] = round(float(args.timesteps_agg / total), 4)
        con_stats["sample_share"] = round(float(args.timesteps_con / total), 4)
        imbalance = round(
            float(max(args.timesteps_agg, args.timesteps_con) / max(1, min(args.timesteps_agg, args.timesteps_con))),
            4,
        )
        env_steps = int(args.timesteps_agg + args.timesteps_con)

    return {
        "training_scheme": method,
        "seed": int(args.seed),
        "theta_high": float(args.theta_high),
        "theta_low": float(args.theta_low),
        "min_dwell_steps": int(args.min_dwell_steps),
        "lambda_risk": float(args.lambda_risk),
        "env_steps": int(env_steps),
        "episodes": None,
        "modes": {
            "agg": agg_stats,
            "con": con_stats,
        },
        "warnings": [],
        "sample_imbalance_ratio": imbalance,
    }


def main() -> None:
    args = parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be in (0, 1).")
    if args.theta_low >= args.theta_high:
        raise ValueError("--theta-low must be smaller than --theta-high.")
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

    run_name = pd.Timestamp.now().strftime(f"run_%Y%m%d_%H%M%S_{args.method}")
    output_dir = Path(args.output_dir) if args.output_dir else Path("models") / "gen2" / market.lower() / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    split = int(len(panel) * args.train_ratio)
    df_train = panel.iloc[:split].copy()
    df_test = panel.iloc[split:].copy()

    if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
        raise RuntimeError("Not enough rows for the requested window size after the train/test split.")

    trade_fee = MARKET_TRADE_FEES[market]
    metadata = {
        "market": market,
        "method": args.method,
        "data_file": str(args.data_file or RAW_FILE_BY_MARKET[market]),
        "selected_assets": selected_assets,
        "asset_coverage_rows": coverage,
        "num_assets": len(selected_assets),
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "date_start": str(panel.index.min().date()),
        "date_end": str(panel.index.max().date()),
        "trade_fee": trade_fee,
        "window_size": args.window_size,
    }
    save_json(output_dir / "run_config.json", vars(args))
    save_json(output_dir / "market_metadata.json", metadata)

    print("=" * 60)
    print(f"Market: {market}")
    print(f"Method: {args.method}")
    print(f"Assets: {len(selected_assets)}")
    print(f"Selected: {selected_assets}")
    print(f"Rows: train={len(df_train)}, test={len(df_test)}")
    print(f"Trade fee: {trade_fee:.4f}")

    common_ppo_kwargs = {
        "seed": args.seed,
        "n_steps": args.ppo_n_steps,
        "batch_size": args.ppo_batch_size,
        "learning_rate": args.learning_rate,
        "device": args.device,
    }

    env_test = PortfolioMarketEnv(
        df_test,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_test)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
    )

    if args.method == "single_ppo":
        train_env = PortfolioMarketEnv(
            df_train,
            window_size=args.window_size,
            frame_bound=(args.window_size, len(df_train)),
            trade_fee=trade_fee,
            initial_cash=args.initial_cash,
        )
        total_timesteps = int(args.timesteps_single or (args.timesteps_agg + args.timesteps_con))
        model = PPO("MlpPolicy", train_env, verbose=args.verbose, **common_ppo_kwargs)
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        rewards, eval_history_raw = evaluate_single_policy(
            model=model,
            env=env_test,
            n_episodes=args.eval_episodes,
            seed=args.seed,
            deterministic=True,
        )
        model_prefix = output_dir / f"{market.lower()}_single_ppo"
        model.save(str(model_prefix))
        control_config = {
            "method": args.method,
            "total_timesteps": total_timesteps,
        }
        save_json(output_dir / f"{market.lower()}_{args.method}_config.json", control_config)
    else:
        risk_measure_train = SlidingWindowRiskMeasure(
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
            risk_measure=risk_measure_train,
            lambda_risk=args.lambda_risk,
        )

        model_agg = PPO("MlpPolicy", env_agg, verbose=args.verbose, **common_ppo_kwargs)
        model_con = PPO("MlpPolicy", env_con, verbose=args.verbose, **common_ppo_kwargs)
        model_agg.learn(total_timesteps=args.timesteps_agg, progress_bar=False)
        model_con.learn(total_timesteps=args.timesteps_con, progress_bar=False)

        eval_risk_measure = SlidingWindowRiskMeasure(
            confidence_level=args.confidence_level,
            window_size=args.risk_window,
        )
        rewards, eval_history_raw = evaluate_dual_independent_switch(
            model_agg=model_agg,
            model_con=model_con,
            env=env_test,
            risk_measure=eval_risk_measure,
            theta_high=args.theta_high,
            theta_low=args.theta_low,
            min_dwell_steps=args.min_dwell_steps,
            n_episodes=args.eval_episodes,
            seed=args.seed,
            deterministic=True,
        )
        agg_prefix = output_dir / f"{market.lower()}_independent_agg"
        con_prefix = output_dir / f"{market.lower()}_independent_con"
        model_agg.save(str(agg_prefix))
        model_con.save(str(con_prefix))
        control_config = {
            "method": args.method,
            "theta_high": args.theta_high,
            "theta_low": args.theta_low,
            "min_dwell_steps": args.min_dwell_steps,
            "lambda_risk": args.lambda_risk,
            "risk_window": args.risk_window,
        }
        save_json(output_dir / f"{market.lower()}_{args.method}_config.json", control_config)

    training_diagnostics = build_training_diagnostics(args=args, method=args.method)
    save_json(output_dir / "training_diagnostics.json", training_diagnostics)

    eval_history = history_to_frame(eval_history_raw)
    if not eval_history.empty:
        eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)

    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": args.method,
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

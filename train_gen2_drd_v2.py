"""
Train DRD-v2:

- aggressive expert: RAT direct actor
- conservative expert: EIIE direct actor
- gate: realized CVaR + predictive movement signal
- execution: no-trade band + rebalance interval
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.agents.drd_v2_trainer import DRDv2Trainer, ExpertPenalties
from src.environments import PortfolioMarketEnv
from train_gen2 import (
    MARKET_TRADE_FEES,
    RAW_FILE_BY_MARKET,
    calibrate_thresholds_from_panel,
    history_to_frame,
    load_market_panel,
    save_json,
    summarize_eval_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DRD-v2 on one market-level portfolio environment.")
    parser.add_argument("--market", choices=sorted(RAW_FILE_BY_MARKET.keys()), required=True)
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--theta-high", type=float, default=0.03)
    parser.add_argument("--theta-low", type=float, default=0.015)
    parser.add_argument(
        "--auto-calibrate-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Calibrate theta_high/theta_low from train-period downside CVaR quantiles.",
    )
    parser.add_argument("--theta-high-quantile", type=float, default=0.8)
    parser.add_argument("--theta-low-quantile", type=float, default=0.4)
    parser.add_argument("--min-dwell-steps", type=int, default=10)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--risk-window", type=int, default=10)
    parser.add_argument("--prediction-weight", type=float, default=0.03)
    parser.add_argument("--predictor-type", choices=("movement", "regime"), default="movement")
    parser.add_argument("--regime-horizon", type=int, default=15)
    parser.add_argument("--regime-margin", type=float, default=0.001)
    parser.add_argument("--regime-pretrain-updates", type=int, default=120)
    parser.add_argument("--regime-label-mode", choices=("raw_return", "risk_adjusted"), default="raw_return")
    parser.add_argument("--regime-risk-penalty", type=float, default=3.0)
    parser.add_argument(
        "--training-variant",
        choices=("candidate_hard", "full_expert", "soft_gate"),
        default="candidate_hard",
    )
    parser.add_argument("--soft-gate-min-weight", type=float, default=0.2)
    parser.add_argument("--soft-gate-scale", type=float, default=4.0)
    parser.add_argument(
        "--gate-calibrate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After predictor training, binary-search theta_high to hit --gate-con-share-target.",
    )
    parser.add_argument("--gate-con-share-target", type=float, default=0.19)
    parser.add_argument("--gate-calibrate-tolerance", type=float, default=0.02)
    parser.add_argument("--agg-updates", type=int, default=400)
    parser.add_argument("--con-updates", type=int, default=400)
    parser.add_argument("--batch-length", type=int, default=64)
    parser.add_argument("--refresh-interval", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-trade-band", type=float, default=0.02)
    parser.add_argument("--rebalance-interval", type=int, default=5)
    parser.add_argument("--agg-turnover-lambda", type=float, default=0.01)
    parser.add_argument("--agg-cash-drag-lambda", type=float, default=0.02)
    parser.add_argument("--agg-sparsity-lambda", type=float, default=0.0)
    parser.add_argument("--con-turnover-lambda", type=float, default=0.04)
    parser.add_argument("--con-downside-lambda", type=float, default=0.75)
    parser.add_argument("--con-cash-reward-lambda", type=float, default=0.05)
    parser.add_argument("--con-sparsity-lambda", type=float, default=0.0)
    parser.add_argument("--agg-max-leverage", type=float, default=1.0)
    parser.add_argument("--con-max-leverage", type=float, default=1.0)
    parser.add_argument("--agg-borrow-rate", type=float, default=0.0)
    parser.add_argument("--con-borrow-rate", type=float, default=0.0)
    parser.add_argument("--predictor-hidden-size", type=int, default=32)
    parser.add_argument("--predictor-epochs", type=int, default=8)
    parser.add_argument("--predictor-batch-size", type=int, default=256)
    parser.add_argument("--rat-temporal-channels", type=int, default=32)
    parser.add_argument("--rat-asset-embed-dim", type=int, default=32)
    parser.add_argument("--rat-num-heads", type=int, default=4)
    parser.add_argument("--eiie-temporal-channels", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def history_to_frame_extended(history: list[dict]) -> pd.DataFrame:
    df = history_to_frame(history)
    if df.empty:
        return df
    extra_keys = (
        "gate_score",
        "down_prob",
        "predictor_signal",
        "predictor_type",
        "rebalance_interval",
        "no_trade_band",
        "gross_exposure",
        "borrow_cost_rate",
        "max_leverage",
        "borrow_rate",
    )
    for key in extra_keys:
        if key not in df.columns:
            values = [item.get(key) for item in history]
            if any(value is not None for value in values):
                df[key] = values
    return df


def main() -> None:
    args = parse_args()
    market = args.market.upper()
    explicit_assets = [asset.strip() for asset in args.assets.split(",") if asset.strip()] if args.assets else None
    panel, selected_assets, coverage = load_market_panel(
        market=market,
        data_file=args.data_file,
        num_assets=args.num_assets,
        explicit_assets=explicit_assets,
    )

    run_name = pd.Timestamp.now().strftime("run_%Y%m%d_%H%M%S_drd_v2")
    output_dir = Path(args.output_dir) if args.output_dir else Path("models") / "gen2_drd_v2" / market.lower() / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    split = int(len(panel) * args.train_ratio)
    df_train = panel.iloc[:split].copy()
    df_test = panel.iloc[split:].copy()
    if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
        raise RuntimeError("Not enough rows for the requested window size after the train/test split.")

    if not 0 < args.theta_low_quantile < 1 or not 0 < args.theta_high_quantile < 1:
        raise ValueError("--theta-low-quantile and --theta-high-quantile must be in (0, 1).")
    if args.theta_low_quantile >= args.theta_high_quantile:
        raise ValueError("--theta-low-quantile must be smaller than --theta-high-quantile.")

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
    train_env = PortfolioMarketEnv(
        df_train,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_train)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
        no_trade_band=args.no_trade_band,
        rebalance_interval=args.rebalance_interval,
    )
    test_env = PortfolioMarketEnv(
        df_test,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_test)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
        no_trade_band=args.no_trade_band,
        rebalance_interval=args.rebalance_interval,
    )

    trainer = DRDv2Trainer(
        train_env=train_env,
        test_env=test_env,
        device=args.device,
        theta_high=resolved_theta_high,
        theta_low=resolved_theta_low,
        min_dwell_steps=args.min_dwell_steps,
        confidence_level=args.confidence_level,
        risk_window=args.risk_window,
        prediction_weight=args.prediction_weight,
        predictor_type=args.predictor_type,
        regime_horizon=args.regime_horizon,
        regime_margin=args.regime_margin,
        regime_pretrain_updates=args.regime_pretrain_updates,
        regime_label_mode=args.regime_label_mode,
        regime_risk_penalty=args.regime_risk_penalty,
        agg_updates=args.agg_updates,
        con_updates=args.con_updates,
        batch_length=args.batch_length,
        refresh_interval=args.refresh_interval,
        learning_rate=args.learning_rate,
        agg_penalties=ExpertPenalties(
            turnover_lambda=args.agg_turnover_lambda,
            cash_drag_lambda=args.agg_cash_drag_lambda,
            sparsity_lambda=args.agg_sparsity_lambda,
        ),
        con_penalties=ExpertPenalties(
            turnover_lambda=args.con_turnover_lambda,
            downside_lambda=args.con_downside_lambda,
            cash_reward_lambda=args.con_cash_reward_lambda,
            sparsity_lambda=args.con_sparsity_lambda,
        ),
        agg_max_leverage=args.agg_max_leverage,
        con_max_leverage=args.con_max_leverage,
        agg_borrow_rate=args.agg_borrow_rate,
        con_borrow_rate=args.con_borrow_rate,
        predictor_hidden_size=args.predictor_hidden_size,
        predictor_epochs=args.predictor_epochs,
        predictor_batch_size=args.predictor_batch_size,
        rat_temporal_channels=args.rat_temporal_channels,
        rat_asset_embed_dim=args.rat_asset_embed_dim,
        rat_num_heads=args.rat_num_heads,
        eiie_temporal_channels=args.eiie_temporal_channels,
        training_variant=args.training_variant,
        soft_gate_min_weight=args.soft_gate_min_weight,
        soft_gate_scale=args.soft_gate_scale,
        gate_calibrate=args.gate_calibrate,
        gate_con_share_target=args.gate_con_share_target,
        gate_calibrate_tolerance=args.gate_calibrate_tolerance,
        seed=args.seed,
    )

    metadata = {
        "market": market,
        "selected_assets": selected_assets,
        "asset_coverage_rows": coverage,
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "window_size": args.window_size,
        "trade_fee": trade_fee,
        "no_trade_band": args.no_trade_band,
        "rebalance_interval": args.rebalance_interval,
        "agg_max_leverage": args.agg_max_leverage,
        "con_max_leverage": args.con_max_leverage,
        "agg_borrow_rate": args.agg_borrow_rate,
        "con_borrow_rate": args.con_borrow_rate,
        "auto_calibrate_thresholds": bool(args.auto_calibrate_thresholds),
        "resolved_theta_high": round(resolved_theta_high, 6),
        "resolved_theta_low": round(resolved_theta_low, 6),
    }
    requested_config = vars(args).copy()
    run_config = {
        **requested_config,
        "resolved_theta_high": round(resolved_theta_high, 6),
        "resolved_theta_low": round(resolved_theta_low, 6),
    }
    save_json(output_dir / "run_config.json", run_config)
    save_json(output_dir / "market_metadata.json", metadata)
    if threshold_calibration is not None:
        save_json(output_dir / "threshold_calibration.json", threshold_calibration)

    print("=" * 60)
    print(f"Market: {market}")
    print(f"Method: drd_v2")
    print(f"Assets: {len(selected_assets)}")
    print(f"Selected: {selected_assets}")
    print(f"Rows: train={len(df_train)}, test={len(df_test)}")
    print(f"Trade fee: {trade_fee:.4f}")
    print(f"Execution controls: no_trade_band={args.no_trade_band:.4f}, rebalance_interval={args.rebalance_interval}")
    print(
        "Leverage profiles: "
        f"agg_max={args.agg_max_leverage:.2f}, con_max={args.con_max_leverage:.2f}, "
        f"agg_borrow={args.agg_borrow_rate:.5f}, con_borrow={args.con_borrow_rate:.5f}"
    )
    print(f"Training variant: {args.training_variant}")
    print(f"Predictor type: {args.predictor_type}")
    if args.predictor_type == "regime":
        print(
            "Regime labels: "
            f"mode={args.regime_label_mode}, horizon={args.regime_horizon}, "
            f"margin={args.regime_margin:.6f}, risk_penalty={args.regime_risk_penalty:.3f}"
        )
    print(
        "Thresholds: "
        f"theta_high={resolved_theta_high:.6f}, theta_low={resolved_theta_low:.6f}"
        + (" [auto-calibrated]" if threshold_calibration is not None else "")
    )
    print("=" * 60)

    train_stats = trainer.train()
    rewards, eval_history_raw = trainer.evaluate(n_episodes=args.eval_episodes, seed=args.seed)
    trainer.save(output_dir)
    save_json(output_dir / "training_diagnostics.json", train_stats)

    eval_history = history_to_frame_extended(eval_history_raw)
    if not eval_history.empty:
        eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)
    regime_diagnostics = {
        "train_signal_con_share": train_stats.get("train_signal_con_share"),
        "train_signal_agg_share": train_stats.get("train_signal_agg_share"),
        "train_signal_middle_share": train_stats.get("train_signal_middle_share"),
        "con_candidate_share": train_stats.get("con_candidate_share"),
        "agg_candidate_share": train_stats.get("agg_candidate_share"),
        "eval_con_share": eval_summary["eval_con_share"],
        "eval_agg_share": eval_summary["eval_agg_share"],
        "con_share_gap": round(float(eval_summary["eval_con_share"] - float(train_stats.get("train_signal_con_share", 0.0))), 6),
        "agg_share_gap": round(float(eval_summary["eval_agg_share"] - float(train_stats.get("train_signal_agg_share", 0.0))), 6),
        "con_share_ratio_eval_over_train": round(
            float(eval_summary["eval_con_share"] / max(float(train_stats.get("train_signal_con_share", 0.0)), 1e-6)),
            6,
        ),
        "agg_share_ratio_eval_over_train": round(
            float(eval_summary["eval_agg_share"] / max(float(train_stats.get("train_signal_agg_share", 0.0)), 1e-6)),
            6,
        ),
    }
    save_json(output_dir / "regime_diagnostics.json", regime_diagnostics)

    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": "drd_v2",
                "training_variant": args.training_variant,
                "predictor_type": args.predictor_type,
                "regime_label_mode": args.regime_label_mode if args.predictor_type == "regime" else None,
                "seed": int(args.seed),
                "num_assets": len(selected_assets),
                "episodes": len(rewards),
                "mean_reward": round(float(pd.Series(rewards).mean()), 6),
                "std_reward": round(float(pd.Series(rewards).std(ddof=0)), 6),
                "min_reward": round(float(pd.Series(rewards).min()), 6),
                "max_reward": round(float(pd.Series(rewards).max()), 6),
                "final_value": eval_summary["final_value"],
                "total_return_pct": eval_summary["total_return_pct"],
                "max_drawdown_pct": eval_summary["max_drawdown_pct"],
                "sharpe_ratio": eval_summary["sharpe_ratio"],
                "eval_steps": eval_summary["eval_steps"],
                "eval_switches": eval_summary["eval_switches"],
                "eval_agg_share": eval_summary["eval_agg_share"],
                "eval_con_share": eval_summary["eval_con_share"],
                "train_signal_agg_share": train_stats.get("train_signal_agg_share"),
                "train_signal_con_share": train_stats.get("train_signal_con_share"),
                "con_share_gap": regime_diagnostics["con_share_gap"],
                "con_share_ratio_eval_over_train": regime_diagnostics["con_share_ratio_eval_over_train"],
            }
        ]
    )
    summary.to_csv(output_dir / "market_eval.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved artifacts -> {output_dir}")


if __name__ == "__main__":
    main()

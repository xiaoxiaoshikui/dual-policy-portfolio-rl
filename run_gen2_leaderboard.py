"""
Leaderboard-style experiment runner for Gen2 market-level portfolio baselines.

This script is intentionally separate from the earlier study runners so the
current research batches remain reproducible. It compares:

- Ours: drd_v2
- Internal controls: dual_independent_switch, single_ppo
- Literature-style controls: buy_hold_equal, equal_weight_rebalance,
  mean_variance_long_only, single_a2c, single_ddpg
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from train_gen2 import summarize_eval_history


DEFAULT_METHODS = [
    "drd_v2",
    "dual_independent_switch",
    "single_ppo",
    "single_a2c",
    "single_ddpg",
    "buy_hold_equal",
    "equal_weight_rebalance",
    "mean_variance_long_only",
]

STOCHASTIC_METHODS = {
    "drd_v2",
    "dual_online_best",
    "dual_independent_switch",
    "single_ppo",
    "single_a2c",
    "single_ddpg",
    "eiie_style_ppo",
    "rat_style_ppo",
    "sarl_style_ppo",
    "eiie_paper_direct",
    "rat_paper_direct",
    "sarl_paper_ddpg",
}


def parse_csv_list(raw: str | None, cast=str) -> list:
    if not raw:
        return []
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leaderboard experiments for Gen2 market-level portfolio models.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument(
        "--param-file",
        default="experiment_params/leaderboard_market_params_20260412.json",
    )
    parser.add_argument(
        "--drd-v2-param-file",
        default="experiment_params/drd_v2_leaderboard_params_20260413.json",
    )
    parser.add_argument(
        "--basket-file",
        default=None,
        help="Optional JSON mapping market -> explicit asset list.",
    )
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-agg", type=int, default=50_000)
    parser.add_argument("--timesteps-con", type=int, default=30_000)
    parser.add_argument("--timesteps-single", type=int, default=80_000)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_param_map(param_file: str, repo_root: Path) -> dict[str, dict]:
    path = repo_root / param_file
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(market).upper(): dict(values) for market, values in payload.items()}


def load_basket_map(basket_file: str | None, repo_root: Path) -> dict[str, list[str]]:
    if not basket_file:
        return {}
    path = repo_root / basket_file
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(market).upper(): [str(asset) for asset in assets]
        for market, assets in payload.items()
    }


def build_market_args(
    args: argparse.Namespace,
    market: str,
    seed: int,
    basket_map: dict[str, list[str]],
) -> list[str]:
    common = [
        "--market",
        market,
        "--num-assets",
        str(args.num_assets),
        "--window-size",
        str(args.window_size),
        "--train-ratio",
        str(args.train_ratio),
        "--device",
        str(args.device),
        "--eval-episodes",
        str(args.eval_episodes),
        "--seed",
        str(seed),
        "--initial-cash",
        str(args.initial_cash),
    ]
    if args.data_file:
        common.extend(["--data-file", args.data_file])
    market_assets = basket_map.get(market, [])
    if market_assets:
        common.extend(["--assets", ",".join(market_assets)])
    elif args.assets:
        common.extend(["--assets", args.assets])
    return common


def build_common_args(
    args: argparse.Namespace,
    market: str,
    seed: int,
    basket_map: dict[str, list[str]],
) -> list[str]:
    common = [
        *build_market_args(args, market=market, seed=seed, basket_map=basket_map),
        "--timesteps-agg",
        str(args.timesteps_agg),
        "--timesteps-con",
        str(args.timesteps_con),
        "--ppo-n-steps",
        str(args.ppo_n_steps),
        "--ppo-batch-size",
        str(args.ppo_batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--confidence-level",
        str(args.confidence_level),
        "--verbose",
        str(args.verbose),
    ]
    return common


def extend_flags(cmd: list[str], params: dict) -> list[str]:
    for key, value in params.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            cmd.append(flag if value else f"--no-{key.replace('_', '-')}")
        else:
            cmd.extend([flag, str(value)])
    return cmd


def run_command(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def backfill_eval_row(eval_row: dict, run_dir: Path) -> dict:
    required = ["total_return_pct", "max_drawdown_pct", "sharpe_ratio"]
    needs_backfill = any(metric not in eval_row or pd.isna(eval_row.get(metric)) for metric in required)
    if not needs_backfill:
        return eval_row

    eval_history_path = run_dir / "eval_history.csv"
    if not eval_history_path.exists():
        return eval_row

    eval_history = pd.read_csv(eval_history_path)
    if eval_history.empty:
        return eval_row

    summary = summarize_eval_history(eval_history)
    for metric in required:
        if metric not in eval_row or pd.isna(eval_row.get(metric)):
            eval_row[metric] = summary.get(metric)
    for metric in ["eval_steps", "eval_switches", "eval_agg_share", "eval_con_share", "final_value"]:
        if metric not in eval_row or pd.isna(eval_row.get(metric)):
            eval_row[metric] = summary.get(metric)
    return eval_row


def collect_result(run_dir: Path, market: str, seed: int, method: str) -> dict:
    eval_row = pd.read_csv(run_dir / "market_eval.csv").iloc[0].to_dict()
    eval_row = backfill_eval_row(eval_row=eval_row, run_dir=run_dir)
    diagnostics = json.loads((run_dir / "training_diagnostics.json").read_text(encoding="utf-8"))
    result = {
        "market": market,
        "seed": int(seed),
        "training_scheme": str(eval_row["training_scheme"]),
        "tag": method,
        "run_dir": str(run_dir),
        "env_steps": diagnostics.get("env_steps"),
        "warnings": " | ".join(diagnostics.get("warnings", [])),
    }
    result.update(eval_row)
    return result


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "total_return_pct",
        "max_drawdown_pct",
        "sharpe_ratio",
        "mean_reward",
        "eval_switches",
        "eval_con_share",
    ]
    rows = []
    for (market, training_scheme), frame in runs.groupby(["market", "training_scheme"], dropna=False):
        record = {
            "market": market,
            "training_scheme": training_scheme,
            "num_runs": int(len(frame)),
        }
        for metric in metrics:
            series = pd.to_numeric(frame[metric], errors="coerce")
            record[f"{metric}_mean"] = round(float(series.mean()), 6) if series.notna().any() else None
            record[f"{metric}_std"] = round(float(series.std(ddof=0)), 6) if series.notna().any() else None
        rows.append(record)
    return pd.DataFrame(rows)


def rank_summary(summary: pd.DataFrame) -> pd.DataFrame:
    ranked_rows = []
    for market, frame in summary.groupby("market", dropna=False):
        ordered = frame.sort_values(
            by=["total_return_pct_mean", "max_drawdown_pct_mean", "sharpe_ratio_mean"],
            ascending=[False, False, False],
            kind="stable",
        ).reset_index(drop=True)
        ordered.insert(1, "rank", range(1, len(ordered) + 1))
        ranked_rows.append(ordered)
    if not ranked_rows:
        return pd.DataFrame()
    return pd.concat(ranked_rows, ignore_index=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent

    markets = [market.upper() for market in parse_csv_list(args.markets)]
    seeds = [int(seed) for seed in parse_csv_list(args.seeds, cast=int)]
    methods = parse_csv_list(args.methods)
    param_map = load_param_map(args.param_file, repo_root=repo_root)
    drd_v2_param_map = load_param_map(args.drd_v2_param_file, repo_root=repo_root)
    basket_map = load_basket_map(args.basket_file, repo_root=repo_root)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    study_root = (
        Path(args.output_root)
        if args.output_root
        else repo_root / "models" / "gen2" / "studies" / f"leaderboard_{timestamp}"
    )
    study_root.mkdir(parents=True, exist_ok=True)

    (study_root / "study_config.json").write_text(
        json.dumps(
            {
                "markets": markets,
                "seeds": seeds,
                "methods": methods,
                "param_map": param_map,
                "drd_v2_param_map": drd_v2_param_map,
                "basket_map": basket_map,
                "args": vars(args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    results: list[dict] = []

    for market in markets:
        params = param_map[market]
        drd_v2_params = drd_v2_param_map[market]
        for method in methods:
            method_seeds = seeds if method in STOCHASTIC_METHODS else [seeds[0]]
            for seed in method_seeds:
                run_dir = study_root / "runs" / market.lower() / method / f"seed_{seed}"
                eval_path = run_dir / "market_eval.csv"

                if not args.dry_run and eval_path.exists():
                    print(f"SKIP existing -> {run_dir}")
                    results.append(collect_result(run_dir=run_dir, market=market, seed=seed, method=method))
                    continue

                if method == "drd_v2":
                    cmd = [
                        sys.executable,
                        "train_gen2_drd_v2.py",
                        *build_market_args(args, market=market, seed=seed, basket_map=basket_map),
                        "--confidence-level",
                        str(args.confidence_level),
                        "--output-dir",
                        str(run_dir),
                    ]
                    cmd = extend_flags(cmd, drd_v2_params)
                elif method == "dual_online_best":
                    cmd = [
                        sys.executable,
                        "train_gen2.py",
                        *build_common_args(args, market=market, seed=seed, basket_map=basket_map),
                        "--theta-high",
                        str(params["theta_high"]),
                        "--theta-low",
                        str(params["theta_low"]),
                        "--risk-window",
                        str(params["risk_window"]),
                        "--min-dwell-steps",
                        str(params["min_dwell_steps"]),
                        "--lambda-risk",
                        str(params["lambda_risk"]),
                        "--output-dir",
                        str(run_dir),
                    ]
                elif method in {"single_ppo", "dual_independent_switch"}:
                    cmd = [
                        sys.executable,
                        "train_gen2_baseline.py",
                        "--method",
                        method,
                        *build_common_args(args, market=market, seed=seed, basket_map=basket_map),
                        "--timesteps-single",
                        str(args.timesteps_single),
                        "--theta-high",
                        str(params["theta_high"]),
                        "--theta-low",
                        str(params["theta_low"]),
                        "--risk-window",
                        str(params["risk_window"]),
                        "--min-dwell-steps",
                        str(params["min_dwell_steps"]),
                        "--lambda-risk",
                        str(params["lambda_risk"]),
                        "--output-dir",
                        str(run_dir),
                    ]
                elif method in {
                    "single_a2c",
                    "single_ddpg",
                    "buy_hold_equal",
                    "equal_weight_rebalance",
                    "mean_variance_long_only",
                    "eiie_style_ppo",
                    "rat_style_ppo",
                    "sarl_style_ppo",
                    "eiie_paper_direct",
                    "rat_paper_direct",
                    "sarl_paper_ddpg",
                }:
                    cmd = [
                        sys.executable,
                        "train_gen2_lit_baselines.py",
                        "--method",
                        method,
                        "--market",
                        market,
                        "--num-assets",
                        str(args.num_assets),
                        "--window-size",
                        str(args.window_size),
                        "--train-ratio",
                        str(args.train_ratio),
                        "--timesteps-single",
                        str(args.timesteps_single),
                        "--device",
                        str(args.device),
                        "--eval-episodes",
                        str(args.eval_episodes),
                        "--seed",
                        str(seed),
                        "--initial-cash",
                        str(args.initial_cash),
                        "--verbose",
                        str(args.verbose),
                        "--output-dir",
                        str(run_dir),
                    ]
                    if args.data_file:
                        cmd.extend(["--data-file", args.data_file])
                    market_assets = basket_map.get(market, [])
                    if market_assets:
                        cmd.extend(["--assets", ",".join(market_assets)])
                    elif args.assets:
                        cmd.extend(["--assets", args.assets])
                else:
                    raise ValueError(f"Unsupported method: {method}")

                run_command(cmd, cwd=repo_root, dry_run=args.dry_run)
                if not args.dry_run:
                    results.append(collect_result(run_dir=run_dir, market=market, seed=seed, method=method))

    if args.dry_run:
        print(f"Dry run complete. Study root -> {study_root}")
        return

    runs = pd.DataFrame(results)
    runs.to_csv(study_root / "study_runs.csv", index=False)
    summary = summarize_runs(runs)
    summary.to_csv(study_root / "study_summary.csv", index=False)
    rankings = rank_summary(summary)
    rankings.to_csv(study_root / "leaderboard_rankings.csv", index=False)
    best_by_market = rankings.groupby("market", dropna=False).head(1).reset_index(drop=True)
    best_by_market.to_csv(study_root / "best_by_market.csv", index=False)

    print("=" * 60)
    print(runs.to_string(index=False))
    print("=" * 60)
    if not rankings.empty:
        print(rankings.to_string(index=False))
    print(f"Saved leaderboard outputs -> {study_root}")


if __name__ == "__main__":
    main()

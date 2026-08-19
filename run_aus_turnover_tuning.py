"""
Targeted AUS tuning focused on reducing turnover drag.

This study is intentionally narrow:
- keep the model class and training budget fixed
- only adjust gating parameters that can plausibly reduce rebalancing churn
- record turnover/cost diagnostics alongside return and drawdown
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


COMMON_ARGS = [
    "--market",
    "AUS",
    "--num-assets",
    "10",
    "--window-size",
    "20",
    "--train-ratio",
    "0.8",
    "--timesteps-agg",
    "50000",
    "--timesteps-con",
    "30000",
    "--ppo-n-steps",
    "2048",
    "--ppo-batch-size",
    "64",
    "--learning-rate",
    "0.0003",
    "--device",
    "auto",
    "--confidence-level",
    "0.95",
    "--eval-episodes",
    "1",
    "--initial-cash",
    "1.0",
    "--verbose",
    "0",
    "--policy-net-arch",
    "64,64",
]


# Theory-driven candidates for AUS:
# - increase dwell time to suppress fast oscillation
# - lower release threshold to stay defensive longer
# - modestly raise lambda_risk to discourage churn in volatile periods
# - only lightly smooth the risk estimator because overly slow switching
#   already failed on AUS in prior scans
CANDIDATES = [
    ("current_leaderboard", {"theta_high": 0.02, "theta_low": 0.007, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.6}),
    ("late_release", {"theta_high": 0.021, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 12, "lambda_risk": 0.6}),
    ("deep_hold", {"theta_high": 0.021, "theta_low": 0.005, "risk_window": 5, "min_dwell_steps": 16, "lambda_risk": 0.7}),
    ("calm_guard", {"theta_high": 0.021, "theta_low": 0.006, "risk_window": 7, "min_dwell_steps": 14, "lambda_risk": 0.7}),
    ("high_penalty", {"theta_high": 0.02, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 14, "lambda_risk": 0.8}),
    ("smooth_hold", {"theta_high": 0.022, "theta_low": 0.006, "risk_window": 7, "min_dwell_steps": 16, "lambda_risk": 0.8}),
]


SUMMARY_COLUMNS = [
    "tag",
    "total_return_pct",
    "max_drawdown_pct",
    "sharpe_ratio",
    "mean_reward",
    "eval_switches",
    "eval_con_share",
    "avg_turnover",
    "max_turnover",
    "avg_cost_rate",
    "cum_cost_rate",
    "agg_avg_segment_length",
    "con_avg_segment_length",
    "agg_update_count",
    "con_update_count",
    "theta_high",
    "theta_low",
    "risk_window",
    "min_dwell_steps",
    "lambda_risk",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AUS turnover-oriented Gen2 tuning.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: models/gen2/studies/aus_turnover_tuning_<timestamp>",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_metrics(run_dir: Path, params: dict) -> dict:
    eval_row = pd.read_csv(run_dir / "market_eval.csv").iloc[0].to_dict()
    diagnostics = json.loads((run_dir / "training_diagnostics.json").read_text(encoding="utf-8"))
    eval_history = pd.read_csv(run_dir / "eval_history.csv")
    modes = diagnostics.get("modes", {})
    return {
        "tag": run_dir.name,
        "total_return_pct": float(eval_row["total_return_pct"]),
        "max_drawdown_pct": float(eval_row["max_drawdown_pct"]),
        "sharpe_ratio": float(eval_row["sharpe_ratio"]),
        "mean_reward": float(eval_row["mean_reward"]),
        "eval_switches": float(eval_row["eval_switches"]),
        "eval_con_share": float(eval_row["eval_con_share"]),
        "avg_turnover": float(eval_history["turnover"].mean()),
        "max_turnover": float(eval_history["turnover"].max()),
        "avg_cost_rate": float(eval_history["cost_rate"].mean()),
        "cum_cost_rate": float(eval_history["cost_rate"].sum()),
        "agg_avg_segment_length": float(modes.get("agg", {}).get("avg_segment_length", 0.0)),
        "con_avg_segment_length": float(modes.get("con", {}).get("avg_segment_length", 0.0)),
        "agg_update_count": float(modes.get("agg", {}).get("update_count", 0.0)),
        "con_update_count": float(modes.get("con", {}).get("update_count", 0.0)),
        **params,
    }


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_root = (
        Path(args.output_root)
        if args.output_root
        else Path("models") / "gen2" / "studies" / f"aus_turnover_tuning_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    output_root = (repo_root / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    study_meta = {
        "market": "AUS",
        "seed": args.seed,
        "goal": "reduce turnover drag while preserving or improving return",
        "reference_points": {
            "dual_online_leaderboard_mean_return_pct": 10.989,
            "dual_independent_leaderboard_mean_return_pct": 11.344,
            "buy_hold_seed42_return_pct": 37.606,
        },
        "candidates": [{"tag": tag, **params} for tag, params in CANDIDATES],
    }
    (output_root / "study_config.json").write_text(json.dumps(study_meta, indent=2), encoding="utf-8")

    for tag, params in CANDIDATES:
        run_dir = output_root / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        eval_path = run_dir / "market_eval.csv"
        if not eval_path.exists():
            cmd = [
                sys.executable,
                "train_gen2.py",
                *COMMON_ARGS,
                "--seed",
                str(args.seed),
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
            print("RUN", " ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, cwd=str(repo_root), check=True)
        if not args.dry_run and eval_path.exists():
            rows.append(read_metrics(run_dir, params))
            with (output_root / "study_summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

    if rows:
        ranked = pd.DataFrame(rows).sort_values(
            ["total_return_pct", "max_drawdown_pct", "avg_turnover"],
            ascending=[False, False, True],
        )
        ranked.to_csv(output_root / "study_summary_ranked.csv", index=False)
        ranked.head(1).to_csv(output_root / "best_config.csv", index=False)
        print(ranked.to_string(index=False))
        print(f"Saved study -> {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

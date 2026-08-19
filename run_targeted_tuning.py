"""
Run a targeted Gen2 parameter sweep for a fixed seed and collect results.

This is intended for long-running background execution on Windows.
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


SEARCH_SPACE = {
    "AUS": [
        ("base", {"theta_high": 0.02, "theta_low": 0.01, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("stickier_v1", {"theta_high": 0.02, "theta_low": 0.007, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.6}),
        ("stickier_v2", {"theta_high": 0.02, "theta_low": 0.005, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.6}),
        ("stickier_v3", {"theta_high": 0.02, "theta_low": 0.005, "risk_window": 5, "min_dwell_steps": 12, "lambda_risk": 0.7}),
        ("early_guard", {"theta_high": 0.018, "theta_low": 0.005, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.6}),
        ("fast_guard", {"theta_high": 0.02, "theta_low": 0.005, "risk_window": 3, "min_dwell_steps": 10, "lambda_risk": 0.6}),
        ("late_release", {"theta_high": 0.021, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 12, "lambda_risk": 0.6}),
    ],
    "HK": [
        ("base", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 10, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("base_low_release", {"theta_high": 0.018, "theta_low": 0.006, "risk_window": 10, "min_dwell_steps": 10, "lambda_risk": 0.6}),
        ("slightly_earlier", {"theta_high": 0.017, "theta_low": 0.007, "risk_window": 8, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("slightly_later", {"theta_high": 0.019, "theta_low": 0.008, "risk_window": 10, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("tight_window", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 6, "min_dwell_steps": 8, "lambda_risk": 0.6}),
    ],
    "JP": [
        ("base", {"theta_high": 0.02, "theta_low": 0.01, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("more_sensitive", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("guarded_hold", {"theta_high": 0.018, "theta_low": 0.007, "risk_window": 5, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("earlier_guard", {"theta_high": 0.017, "theta_low": 0.007, "risk_window": 5, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("very_sensitive", {"theta_high": 0.016, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 8, "lambda_risk": 0.6}),
    ],
    "SG": [
        ("base", {"theta_high": 0.018, "theta_low": 0.005, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.7}),
        ("more_sensitive", {"theta_high": 0.016, "theta_low": 0.003, "risk_window": 5, "min_dwell_steps": 10, "lambda_risk": 0.7}),
        ("deeper_hold", {"theta_high": 0.016, "theta_low": 0.002, "risk_window": 5, "min_dwell_steps": 12, "lambda_risk": 0.7}),
        ("faster_guard", {"theta_high": 0.015, "theta_low": 0.002, "risk_window": 4, "min_dwell_steps": 10, "lambda_risk": 0.7}),
        ("calmer_guard", {"theta_high": 0.017, "theta_low": 0.004, "risk_window": 6, "min_dwell_steps": 10, "lambda_risk": 0.7}),
    ],
}


SUMMARY_COLUMNS = [
    "market",
    "tag",
    "total_return_pct",
    "max_drawdown_pct",
    "mean_reward",
    "eval_switches",
    "eval_agg_share",
    "agg_avg_segment_length",
    "con_avg_segment_length",
    "theta_high",
    "theta_low",
    "risk_window",
    "min_dwell_steps",
    "lambda_risk",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the targeted seed-42 Gen2 sweep.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        default="models/gen2/studies/targeted_search_20260412_seed42_v2",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_metrics(run_dir: Path, params: dict) -> dict:
    eval_row = pd.read_csv(run_dir / "market_eval.csv").iloc[0].to_dict()
    diagnostics = json.loads((run_dir / "training_diagnostics.json").read_text(encoding="utf-8"))
    modes = diagnostics.get("modes", {})
    return {
        "market": run_dir.parent.name.upper(),
        "tag": run_dir.name,
        "total_return_pct": float(eval_row["total_return_pct"]),
        "max_drawdown_pct": float(eval_row["max_drawdown_pct"]),
        "mean_reward": float(eval_row["mean_reward"]),
        "eval_switches": float(eval_row["eval_switches"]),
        "eval_agg_share": float(eval_row["eval_agg_share"]),
        "agg_avg_segment_length": float(modes.get("agg", {}).get("avg_segment_length", 0.0)),
        "con_avg_segment_length": float(modes.get("con", {}).get("avg_segment_length", 0.0)),
        **params,
    }


def write_summary(summary_path: Path, rows: list[dict]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_root = (repo_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    markets = [item.strip().upper() for item in args.markets.split(",") if item.strip()]
    summary_path = output_root / "study_summary.csv"
    rows: list[dict] = []

    for market in markets:
        for tag, params in SEARCH_SPACE[market]:
            run_dir = output_root / market.lower() / tag
            eval_path = run_dir / "market_eval.csv"
            run_config_path = run_dir / "run_config.json"

            if args.overwrite and run_dir.exists():
                for child in run_dir.iterdir():
                    if child.is_file():
                        child.unlink()

            if eval_path.exists():
                rows.append(read_metrics(run_dir, params))
                print(f"SKIP completed {market} {tag}")
                write_summary(summary_path, rows)
                continue

            if run_config_path.exists() and not eval_path.exists():
                print(f"SKIP partial {market} {tag}")
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "train_gen2.py",
                "--market",
                market,
                "--seed",
                str(args.seed),
                *COMMON_ARGS,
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
            subprocess.run(cmd, cwd=str(repo_root), check=True)
            rows.append(read_metrics(run_dir, params))
            write_summary(summary_path, rows)

    if rows:
        ranked = pd.DataFrame(rows).sort_values(["market", "total_return_pct"], ascending=[True, False])
        ranked.to_csv(output_root / "study_summary_ranked.csv", index=False)
        best = ranked.groupby("market", as_index=False).first()
        best.to_csv(output_root / "best_by_market.csv", index=False)
        print(best.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

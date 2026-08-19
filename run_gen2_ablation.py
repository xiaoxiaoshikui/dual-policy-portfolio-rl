"""
Focused ablations for Gen2 online switching.

This runner is intentionally small and theory-driven:
- HK: isolate gating threshold/window/dwell effects.
- JP: isolate release-rule behavior around the current sensitive setting.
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


ABLATIONS = {
    "HK": [
        ("base", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 10, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("earlier_entry", {"theta_high": 0.017, "theta_low": 0.008, "risk_window": 10, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("lower_release", {"theta_high": 0.018, "theta_low": 0.006, "risk_window": 10, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("shorter_window", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 6, "min_dwell_steps": 8, "lambda_risk": 0.6}),
        ("longer_dwell", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 10, "min_dwell_steps": 12, "lambda_risk": 0.6}),
    ],
    "JP": [
        ("base", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("lower_release_1", {"theta_high": 0.018, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("lower_release_2", {"theta_high": 0.018, "theta_low": 0.004, "risk_window": 5, "min_dwell_steps": 5, "lambda_risk": 0.5}),
        ("longer_dwell", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 5, "min_dwell_steps": 8, "lambda_risk": 0.5}),
        ("lower_release_plus_dwell", {"theta_high": 0.018, "theta_low": 0.006, "risk_window": 5, "min_dwell_steps": 8, "lambda_risk": 0.5}),
        ("slightly_smoother", {"theta_high": 0.018, "theta_low": 0.008, "risk_window": 7, "min_dwell_steps": 5, "lambda_risk": 0.5}),
    ],
}


SUMMARY_COLUMNS = [
    "market",
    "tag",
    "total_return_pct",
    "max_drawdown_pct",
    "sharpe_ratio",
    "mean_reward",
    "eval_switches",
    "eval_con_share",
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
    parser = argparse.ArgumentParser(description="Run focused Gen2 online-switch ablations.")
    parser.add_argument("--market", choices=["HK", "JP"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: models/gen2/studies/ablation_<market>_<timestamp>",
    )
    return parser.parse_args()


def read_metrics(run_dir: Path, params: dict) -> dict:
    eval_row = pd.read_csv(run_dir / "market_eval.csv").iloc[0].to_dict()
    diagnostics = json.loads((run_dir / "training_diagnostics.json").read_text(encoding="utf-8"))
    modes = diagnostics.get("modes", {})
    return {
        "market": eval_row["market"],
        "tag": run_dir.name,
        "total_return_pct": float(eval_row["total_return_pct"]),
        "max_drawdown_pct": float(eval_row["max_drawdown_pct"]),
        "sharpe_ratio": float(eval_row["sharpe_ratio"]),
        "mean_reward": float(eval_row["mean_reward"]),
        "eval_switches": float(eval_row["eval_switches"]),
        "eval_con_share": float(eval_row["eval_con_share"]),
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
        else Path("models") / "gen2" / "studies" / f"ablation_{args.market.lower()}_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    output_root = (repo_root / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for tag, params in ABLATIONS[args.market]:
        run_dir = output_root / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        eval_path = run_dir / "market_eval.csv"
        if not eval_path.exists():
            cmd = [
                sys.executable,
                "train_gen2.py",
                "--market",
                args.market,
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
        with (output_root / "study_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    ranked = pd.DataFrame(rows).sort_values("total_return_pct", ascending=False)
    ranked.to_csv(output_root / "study_summary_ranked.csv", index=False)
    ranked.head(1).to_csv(output_root / "best_config.csv", index=False)
    print(ranked.to_string(index=False))
    print(f"Saved ablation -> {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Aggregate completed Gen2 runs and measure how training diagnostics relate to outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = [
    "agg_effective_samples",
    "con_effective_samples",
    "agg_avg_segment_length",
    "con_avg_segment_length",
    "agg_update_count",
    "con_update_count",
    "sample_imbalance_ratio",
    "eval_switches",
    "eval_con_share",
    "env_steps",
]

TARGETS = [
    "total_return_pct",
    "max_drawdown_pct",
    "mean_reward",
    "sharpe_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Gen2 diagnostics vs outcomes.")
    parser.add_argument("--search-root", default="models/gen2/studies")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: models/gen2/analyses/diagnostics_<timestamp>",
    )
    return parser.parse_args()


def find_run_dirs(search_root: Path) -> list[Path]:
    return sorted(
        {
            path.parent
            for path in search_root.rglob("market_eval.csv")
            if (path.parent / "training_diagnostics.json").exists()
        }
    )


def study_name(search_root: Path, run_dir: Path) -> str:
    try:
        rel = run_dir.relative_to(search_root)
        return rel.parts[0]
    except Exception:
        return "unknown"


def load_run_row(search_root: Path, run_dir: Path) -> dict | None:
    eval_path = run_dir / "market_eval.csv"
    diag_path = run_dir / "training_diagnostics.json"
    try:
        eval_row = pd.read_csv(eval_path).iloc[0].to_dict()
        diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    modes = diagnostics.get("modes", {})
    row = {
        "study_name": study_name(search_root, run_dir),
        "run_dir": str(run_dir),
        "market": eval_row.get("market"),
        "training_scheme": eval_row.get("training_scheme", diagnostics.get("training_scheme")),
        "seed": eval_row.get("seed", diagnostics.get("seed")),
        "total_return_pct": pd.to_numeric(eval_row.get("total_return_pct"), errors="coerce"),
        "max_drawdown_pct": pd.to_numeric(eval_row.get("max_drawdown_pct"), errors="coerce"),
        "mean_reward": pd.to_numeric(eval_row.get("mean_reward"), errors="coerce"),
        "sharpe_ratio": pd.to_numeric(eval_row.get("sharpe_ratio"), errors="coerce"),
        "eval_switches": pd.to_numeric(eval_row.get("eval_switches"), errors="coerce"),
        "eval_con_share": pd.to_numeric(eval_row.get("eval_con_share"), errors="coerce"),
        "env_steps": pd.to_numeric(diagnostics.get("env_steps"), errors="coerce"),
        "sample_imbalance_ratio": pd.to_numeric(diagnostics.get("sample_imbalance_ratio"), errors="coerce"),
        "agg_effective_samples": pd.to_numeric(modes.get("agg", {}).get("effective_samples"), errors="coerce"),
        "con_effective_samples": pd.to_numeric(modes.get("con", {}).get("effective_samples"), errors="coerce"),
        "agg_avg_segment_length": pd.to_numeric(modes.get("agg", {}).get("avg_segment_length"), errors="coerce"),
        "con_avg_segment_length": pd.to_numeric(modes.get("con", {}).get("avg_segment_length"), errors="coerce"),
        "agg_update_count": pd.to_numeric(modes.get("agg", {}).get("update_count"), errors="coerce"),
        "con_update_count": pd.to_numeric(modes.get("con", {}).get("update_count"), errors="coerce"),
    }
    return row


def compute_correlations(df: pd.DataFrame, group_name: str) -> list[dict]:
    rows: list[dict] = []
    for metric in METRICS:
        for target in TARGETS:
            pair = df[[metric, target]].dropna()
            if len(pair) < 3 or pair[metric].nunique() < 2 or pair[target].nunique() < 2:
                corr = np.nan
            else:
                corr = float(pair[metric].corr(pair[target]))
            rows.append(
                {
                    "group": group_name,
                    "metric": metric,
                    "target": target,
                    "num_points": int(len(pair)),
                    "pearson_corr": corr,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    search_root = Path(args.search_root)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("models") / "gen2" / "analyses" / f"diagnostics_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = find_run_dirs(search_root)
    rows = [row for row in (load_run_row(search_root, run_dir) for run_dir in run_dirs) if row]
    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "run_level_metrics.csv", index=False)

    online = runs[runs["training_scheme"] == "dual_online_switch"].copy()
    corr_rows = compute_correlations(online, "all_online")
    for market, group in online.groupby("market"):
        corr_rows.extend(compute_correlations(group, f"market:{market}"))
    correlations = pd.DataFrame(corr_rows)
    correlations.to_csv(output_dir / "correlation_summary.csv", index=False)

    summary = (
        online.groupby("market", as_index=False)
        .agg(
            num_runs=("run_dir", "count"),
            total_return_pct_mean=("total_return_pct", "mean"),
            total_return_pct_std=("total_return_pct", "std"),
            con_avg_segment_length_mean=("con_avg_segment_length", "mean"),
            eval_switches_mean=("eval_switches", "mean"),
        )
    )
    summary.to_csv(output_dir / "market_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved analysis -> {output_dir}")


if __name__ == "__main__":
    main()

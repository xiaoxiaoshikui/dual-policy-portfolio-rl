"""
Stage-based market-specific tuner for Gen2 dual-policy portfolio models.

The tuner is intentionally practical rather than exhaustive:
1. coarse_search: run a market-specific candidate grid on one or more seeds
2. refine_topk: rerun the best coarse candidates on a larger seed set

This keeps compute under control while still supporting grid-like search.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


DEFAULT_SEARCH_SPEC = {
    "AUS": {
        "theta_high": [0.02, 0.021, 0.022],
        "theta_low": [0.007, 0.006, 0.005],
        "risk_window": [5, 7],
        "min_dwell_steps": [10, 14, 16],
        "lambda_risk": [0.6, 0.7, 0.8],
    },
    "HK": {
        "theta_high": [0.017, 0.018, 0.019],
        "theta_low": [0.008, 0.007, 0.006],
        "risk_window": [8, 10],
        "min_dwell_steps": [8, 10, 12],
        "lambda_risk": [0.6, 0.7],
    },
    "JP": {
        "theta_high": [0.018, 0.019, 0.02],
        "theta_low": [0.008, 0.007, 0.006],
        "risk_window": [5, 7, 9],
        "min_dwell_steps": [5, 8, 10],
        "lambda_risk": [0.5, 0.6],
    },
    "SG": {
        "theta_high": [0.016, 0.017, 0.018],
        "theta_low": [0.004, 0.003, 0.002],
        "risk_window": [5, 6, 7],
        "min_dwell_steps": [10, 12, 14],
        "lambda_risk": [0.7, 0.8],
    },
}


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


def parse_csv_list(raw: str | None, cast=str) -> list:
    if not raw:
        return []
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-based parameter tuner for Gen2.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--stage", choices=["coarse_search", "refine_topk"], default="coarse_search")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--search-spec", default=None, help="Optional JSON override for per-market search grids.")
    parser.add_argument("--top-k", type=int, default=5, help="Used by refine_topk.")
    parser.add_argument(
        "--coarse-summary",
        default=None,
        help="Path to a previous coarse_search study_summary.csv; required by refine_topk unless inferable.",
    )
    parser.add_argument(
        "--objective",
        choices=["return_only", "balanced", "risk_first", "turnover_aware"],
        default="balanced",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: models/gen2/studies/tuner_<stage>_<timestamp>",
    )
    parser.add_argument("--max-candidates-per-market", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_search_spec(path: str | None, repo_root: Path) -> dict[str, dict[str, list]]:
    spec = {market: dict(values) for market, values in DEFAULT_SEARCH_SPEC.items()}
    if not path:
        return spec
    payload = json.loads((repo_root / path).read_text(encoding="utf-8"))
    for market, values in payload.items():
        spec[market.upper()] = {k: list(v) for k, v in values.items()}
    return spec


def build_grid(spec: dict[str, list]) -> list[dict]:
    keys = ["theta_high", "theta_low", "risk_window", "min_dwell_steps", "lambda_risk"]
    combos = []
    for values in itertools.product(*(spec[key] for key in keys)):
        params = dict(zip(keys, values))
        if float(params["theta_low"]) >= float(params["theta_high"]):
            continue
        combos.append(
            {
                "theta_high": float(params["theta_high"]),
                "theta_low": float(params["theta_low"]),
                "risk_window": int(params["risk_window"]),
                "min_dwell_steps": int(params["min_dwell_steps"]),
                "lambda_risk": float(params["lambda_risk"]),
            }
        )
    return combos


def candidate_tag(params: dict) -> str:
    return (
        f"th{params['theta_high']:.3f}"
        f"_tl{params['theta_low']:.3f}"
        f"_rw{params['risk_window']}"
        f"_dw{params['min_dwell_steps']}"
        f"_lr{params['lambda_risk']:.2f}"
    ).replace(".", "p")


def run_command(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def collect_result(run_dir: Path, market: str, seed: int, tag: str, params: dict) -> dict:
    eval_row = pd.read_csv(run_dir / "market_eval.csv").iloc[0].to_dict()
    diagnostics = json.loads((run_dir / "training_diagnostics.json").read_text(encoding="utf-8"))
    eval_history = pd.read_csv(run_dir / "eval_history.csv")
    result = {
        "market": market,
        "seed": seed,
        "tag": tag,
        "run_dir": str(run_dir),
        "training_scheme": eval_row["training_scheme"],
        "env_steps": diagnostics.get("env_steps"),
        "avg_turnover": float(eval_history["turnover"].mean()),
        "avg_cost_rate": float(eval_history["cost_rate"].mean()),
        "cum_cost_rate": float(eval_history["cost_rate"].sum()),
        "warnings": " | ".join(diagnostics.get("warnings", [])),
        **params,
    }
    result.update(eval_row)
    return result


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "total_return_pct",
        "max_drawdown_pct",
        "sharpe_ratio",
        "mean_reward",
        "eval_switches",
        "eval_con_share",
        "avg_turnover",
        "avg_cost_rate",
        "cum_cost_rate",
    ]
    rows = []
    group_cols = [
        "market",
        "tag",
        "theta_high",
        "theta_low",
        "risk_window",
        "min_dwell_steps",
        "lambda_risk",
    ]
    for keys, frame in runs.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["num_runs"] = int(len(frame))
        for metric in metric_cols:
            series = pd.to_numeric(frame[metric], errors="coerce")
            row[f"{metric}_mean"] = round(float(series.mean()), 6) if series.notna().any() else None
            row[f"{metric}_std"] = round(float(series.std(ddof=0)), 6) if series.notna().any() else None
        rows.append(row)
    return pd.DataFrame(rows)


def score_summary(summary: pd.DataFrame, objective: str) -> pd.DataFrame:
    scored = summary.copy()
    if scored.empty:
        scored["score"] = []
        return scored

    if objective == "return_only":
        scored["score"] = scored["total_return_pct_mean"]
    elif objective == "risk_first":
        scored["score"] = (
            scored["total_return_pct_mean"]
            + 0.5 * scored["max_drawdown_pct_mean"]
            + 4.0 * scored["sharpe_ratio_mean"].fillna(0.0)
        )
    elif objective == "turnover_aware":
        scored["score"] = (
            scored["total_return_pct_mean"]
            + 0.3 * scored["max_drawdown_pct_mean"]
            + 5.0 * scored["sharpe_ratio_mean"].fillna(0.0)
            - 20.0 * scored["avg_turnover_mean"].fillna(0.0)
        )
    else:
        scored["score"] = (
            scored["total_return_pct_mean"]
            + 0.35 * scored["max_drawdown_pct_mean"]
            + 5.0 * scored["sharpe_ratio_mean"].fillna(0.0)
            - 10.0 * scored["avg_turnover_mean"].fillna(0.0)
        )
    return scored


def pick_topk_from_coarse(
    coarse_summary_path: Path,
    markets: list[str],
    top_k: int,
    objective: str,
) -> dict[str, list[dict]]:
    summary = pd.read_csv(coarse_summary_path)
    scored = score_summary(summary, objective=objective)
    selected: dict[str, list[dict]] = {}
    for market in markets:
        frame = scored[scored["market"] == market].sort_values("score", ascending=False).head(top_k)
        selected[market] = [
            {
                "theta_high": float(row["theta_high"]),
                "theta_low": float(row["theta_low"]),
                "risk_window": int(row["risk_window"]),
                "min_dwell_steps": int(row["min_dwell_steps"]),
                "lambda_risk": float(row["lambda_risk"]),
            }
            for _, row in frame.iterrows()
        ]
    return selected


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    markets = [m.upper() for m in parse_csv_list(args.markets)]
    seeds = [int(s) for s in parse_csv_list(args.seeds, cast=int)]
    search_spec = load_search_spec(args.search_spec, repo_root=repo_root)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    study_root = (
        Path(args.output_root)
        if args.output_root
        else repo_root / "models" / "gen2" / "studies" / f"tuner_{args.stage}_{timestamp}"
    )
    study_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "coarse_search":
        candidate_map = {market: build_grid(search_spec[market]) for market in markets}
        if args.max_candidates_per_market is not None:
            candidate_map = {
                market: candidates[: args.max_candidates_per_market]
                for market, candidates in candidate_map.items()
            }
    else:
        coarse_path = Path(args.coarse_summary) if args.coarse_summary else study_root.parent / "study_summary.csv"
        if not coarse_path.exists():
            raise FileNotFoundError(
                "refine_topk requires --coarse-summary pointing to a previous coarse_search study_summary.csv"
            )
        candidate_map = pick_topk_from_coarse(
            coarse_summary_path=coarse_path,
            markets=markets,
            top_k=args.top_k,
            objective=args.objective,
        )

    config_payload = {
        "stage": args.stage,
        "markets": markets,
        "seeds": seeds,
        "objective": args.objective,
        "candidate_map": {
            market: [
                {"tag": candidate_tag(params), **params}
                for params in params_list
            ]
            for market, params_list in candidate_map.items()
        },
        "args": vars(args),
    }
    (study_root / "study_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    results: list[dict] = []
    for market in markets:
        for params in candidate_map[market]:
            tag = candidate_tag(params)
            for seed in seeds:
                run_dir = study_root / "runs" / market.lower() / tag / f"seed_{seed}"
                eval_path = run_dir / "market_eval.csv"
                if not args.dry_run and eval_path.exists():
                    print(f"SKIP existing -> {run_dir}")
                    results.append(collect_result(run_dir=run_dir, market=market, seed=seed, tag=tag, params=params))
                    continue
                cmd = [
                    sys.executable,
                    "train_gen2.py",
                    "--market",
                    market,
                    "--seed",
                    str(seed),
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
                run_command(cmd, cwd=repo_root, dry_run=args.dry_run)
                if not args.dry_run:
                    results.append(collect_result(run_dir=run_dir, market=market, seed=seed, tag=tag, params=params))
                    pd.DataFrame(results).to_csv(study_root / "study_runs.csv", index=False)

    if args.dry_run:
        print(f"Dry run complete. Study root -> {study_root}")
        return

    runs = pd.DataFrame(results)
    runs.to_csv(study_root / "study_runs.csv", index=False)
    summary = summarize_runs(runs)
    summary.to_csv(study_root / "study_summary.csv", index=False)

    scored = score_summary(summary, objective=args.objective)
    scored = scored.sort_values(["market", "score"], ascending=[True, False])
    scored.to_csv(study_root / "study_summary_scored.csv", index=False)
    best = scored.groupby("market", as_index=False).first()
    best.to_csv(study_root / "best_by_market.csv", index=False)

    print("=" * 60)
    print(best.to_string(index=False))
    print(f"Saved tuner outputs -> {study_root}")


if __name__ == "__main__":
    main()

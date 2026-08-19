"""
Experiment runner for Gen2 market-level studies.

Supported studies
-----------------
- multi_seed: repeat the tuned online-switch training with multiple random seeds
- threshold_scan: light threshold sweep around each market's current base params
- baseline_compare: compare online switching against control baselines
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


DEFAULT_MARKET_PARAMS = {
    "AUS": {
        "theta_high": 0.02,
        "theta_low": 0.01,
        "risk_window": 5,
        "min_dwell_steps": 5,
        "lambda_risk": 0.5,
    },
    "HK": {
        "theta_high": 0.018,
        "theta_low": 0.008,
        "risk_window": 10,
        "min_dwell_steps": 8,
        "lambda_risk": 0.6,
    },
    "JP": {
        "theta_high": 0.02,
        "theta_low": 0.01,
        "risk_window": 5,
        "min_dwell_steps": 5,
        "lambda_risk": 0.5,
    },
    "SG": {
        "theta_high": 0.018,
        "theta_low": 0.005,
        "risk_window": 5,
        "min_dwell_steps": 10,
        "lambda_risk": 0.7,
    },
}


def parse_csv_list(raw: str | None, cast=str) -> list:
    if not raw:
        return []
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run structured Gen2 experiment studies.")
    parser.add_argument(
        "--study",
        choices=["multi_seed", "threshold_scan", "baseline_compare"],
        required=True,
    )
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument(
        "--methods",
        default="dual_online,single_ppo,dual_independent_switch",
        help="Used by baseline_compare.",
    )
    parser.add_argument(
        "--param-file",
        default="models/gen2/tuning_search/20260412_tuning_search/best_params.json",
        help="Optional JSON file with per-market threshold params.",
    )
    parser.add_argument("--scan-profile", choices=["light"], default="light")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-agg", type=int, default=50_000)
    parser.add_argument("--timesteps-con", type=int, default=30_000)
    parser.add_argument("--timesteps-single", type=int, default=None)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Default: models/gen2/studies/<study>_<timestamp>",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_param_map(param_file: str | None, repo_root: Path) -> dict[str, dict]:
    param_map = {market: dict(values) for market, values in DEFAULT_MARKET_PARAMS.items()}
    if not param_file:
        return param_map

    path = repo_root / param_file
    if not path.exists():
        return param_map

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        for item in payload:
            market = str(item["market"]).upper()
            param_map[market] = {
                "theta_high": float(item["theta_high"]),
                "theta_low": float(item["theta_low"]),
                "risk_window": int(item["risk_window"]),
                "min_dwell_steps": int(item["min_dwell_steps"]),
                "lambda_risk": float(item["lambda_risk"]),
            }
    elif isinstance(payload, dict):
        for market, item in payload.items():
            market_key = market.upper()
            param_map[market_key] = {
                "theta_high": float(item["theta_high"]),
                "theta_low": float(item["theta_low"]),
                "risk_window": int(item["risk_window"]),
                "min_dwell_steps": int(item["min_dwell_steps"]),
                "lambda_risk": float(item["lambda_risk"]),
            }
    return param_map


def build_light_scan_configs(base: dict) -> list[tuple[str, dict]]:
    def clean(config: dict) -> dict:
        cfg = dict(config)
        cfg["theta_high"] = float(max(cfg["theta_high"], 0.0011))
        cfg["theta_low"] = float(max(min(cfg["theta_low"], cfg["theta_high"] - 0.0001), 0.0001))
        cfg["risk_window"] = int(max(cfg["risk_window"], 2))
        cfg["min_dwell_steps"] = int(max(cfg["min_dwell_steps"], 0))
        cfg["lambda_risk"] = float(max(cfg["lambda_risk"], 0.0))
        return cfg

    configs = [
        ("base", clean(base)),
        (
            "more_sensitive",
            clean(
                {
                    **base,
                    "theta_high": base["theta_high"] - 0.002,
                    "theta_low": base["theta_low"] - 0.002,
                }
            ),
        ),
        (
            "smoother",
            clean(
                {
                    **base,
                    "risk_window": base["risk_window"] + 5,
                    "min_dwell_steps": base["min_dwell_steps"] + 3,
                }
            ),
        ),
        (
            "stickier_conservative",
            clean(
                {
                    **base,
                    "theta_low": base["theta_low"] - 0.003,
                    "min_dwell_steps": base["min_dwell_steps"] + 5,
                    "lambda_risk": base["lambda_risk"] + 0.1,
                }
            ),
        ),
    ]
    return configs


def build_common_args(
    args: argparse.Namespace,
    market: str,
    seed: int,
    include_single_timesteps: bool = False,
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
        "--device",
        str(args.device),
        "--confidence-level",
        str(args.confidence_level),
        "--eval-episodes",
        str(args.eval_episodes),
        "--seed",
        str(seed),
        "--initial-cash",
        str(args.initial_cash),
        "--verbose",
        str(args.verbose),
    ]
    if args.data_file:
        common.extend(["--data-file", args.data_file])
    if args.assets:
        common.extend(["--assets", args.assets])
    if include_single_timesteps and args.timesteps_single is not None:
        common.extend(["--timesteps-single", str(args.timesteps_single)])
    return common


def run_command(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True)


def collect_run_result(run_dir: Path, study: str, market: str, seed: int, tag: str) -> dict:
    eval_path = run_dir / "market_eval.csv"
    diag_path = run_dir / "training_diagnostics.json"
    run_cfg_path = run_dir / "run_config.json"

    row = pd.read_csv(eval_path).iloc[0].to_dict()
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))

    result = {
        "study": study,
        "market": market,
        "seed": int(seed),
        "tag": tag,
        "run_dir": str(run_dir),
        "warnings": " | ".join(diagnostics.get("warnings", [])),
        "env_steps": diagnostics.get("env_steps"),
        "theta_high": run_cfg.get("theta_high"),
        "theta_low": run_cfg.get("theta_low"),
        "risk_window": run_cfg.get("risk_window"),
        "min_dwell_steps": run_cfg.get("min_dwell_steps"),
        "lambda_risk": run_cfg.get("lambda_risk"),
    }
    result.update(row)
    return result


def summarize_runs(study: str, runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs

    group_cols = ["market", "training_scheme"]
    if study == "threshold_scan":
        group_cols.append("tag")

    metrics = [
        "total_return_pct",
        "max_drawdown_pct",
        "mean_reward",
        "eval_switches",
        "eval_agg_share",
        "eval_con_share",
    ]

    rows = []
    for keys, frame in runs.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_cols, keys))
        record["num_runs"] = int(len(frame))
        for metric in metrics:
            series = pd.to_numeric(frame[metric], errors="coerce")
            record[f"{metric}_mean"] = round(float(series.mean()), 6) if series.notna().any() else None
            record[f"{metric}_std"] = round(float(series.std(ddof=0)), 6) if series.notna().any() else None
        rows.append(record)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent

    markets = [market.upper() for market in parse_csv_list(args.markets)]
    seeds = [int(seed) for seed in parse_csv_list(args.seeds, cast=int)]
    methods = parse_csv_list(args.methods)
    param_map = load_param_map(args.param_file, repo_root=repo_root)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    study_root = (
        Path(args.output_root)
        if args.output_root
        else repo_root / "models" / "gen2" / "studies" / f"{args.study}_{timestamp}"
    )
    study_root.mkdir(parents=True, exist_ok=True)

    save_payload = {
        "study": args.study,
        "markets": markets,
        "seeds": seeds,
        "methods": methods,
        "param_file": args.param_file,
        "param_map": param_map,
        "args": vars(args),
    }
    (study_root / "study_config.json").write_text(
        json.dumps(save_payload, indent=2),
        encoding="utf-8",
    )

    results: list[dict] = []
    common_script_args = []

    if args.study == "multi_seed":
        for market in markets:
            params = param_map[market]
            for seed in seeds:
                run_dir = study_root / "runs" / market.lower() / f"seed_{seed}"
                cmd = [
                    sys.executable,
                    "train_gen2.py",
                    *build_common_args(args, market=market, seed=seed),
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
                    results.append(
                        collect_run_result(
                            run_dir=run_dir,
                            study=args.study,
                            market=market,
                            seed=seed,
                            tag="base",
                        )
                    )

    elif args.study == "threshold_scan":
        if len(seeds) != 1:
            raise ValueError("threshold_scan expects exactly one seed.")
        seed = seeds[0]
        for market in markets:
            base = param_map[market]
            for tag, params in build_light_scan_configs(base):
                run_dir = study_root / "runs" / market.lower() / tag
                cmd = [
                    sys.executable,
                    "train_gen2.py",
                    *build_common_args(args, market=market, seed=seed),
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
                    results.append(
                        collect_run_result(
                            run_dir=run_dir,
                            study=args.study,
                            market=market,
                            seed=seed,
                            tag=tag,
                        )
                    )

    else:
        for market in markets:
            params = param_map[market]
            for seed in seeds:
                for method in methods:
                    run_dir = study_root / "runs" / market.lower() / method / f"seed_{seed}"
                    if method == "dual_online":
                        cmd = [
                            sys.executable,
                            "train_gen2.py",
                            *build_common_args(args, market=market, seed=seed),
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
                            *build_common_args(
                                args,
                                market=market,
                                seed=seed,
                                include_single_timesteps=(method == "single_ppo"),
                            ),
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
                    else:
                        raise ValueError(f"Unsupported method: {method}")

                    run_command(cmd, cwd=repo_root, dry_run=args.dry_run)
                    if not args.dry_run:
                        results.append(
                            collect_run_result(
                                run_dir=run_dir,
                                study=args.study,
                                market=market,
                                seed=seed,
                                tag=method,
                            )
                        )

    if args.dry_run:
        print(f"Dry run complete. Study root -> {study_root}")
        return

    runs = pd.DataFrame(results)
    runs.to_csv(study_root / "study_runs.csv", index=False)
    summary = summarize_runs(args.study, runs)
    summary.to_csv(study_root / "study_summary.csv", index=False)

    print("=" * 60)
    print(runs.to_string(index=False))
    print("=" * 60)
    if not summary.empty:
        print(summary.to_string(index=False))
    print(f"Saved study outputs -> {study_root}")


if __name__ == "__main__":
    main()

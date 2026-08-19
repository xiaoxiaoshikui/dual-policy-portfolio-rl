from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Targeted JP DRD-v2 tuner.")
    parser.add_argument("--basket-file", default="experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json")
    parser.add_argument("--base-param-file", default="experiment_params/drd_v2_leaderboard_params_20260413.json")
    parser.add_argument("--output-root", default="models/gen2/studies/jp_drd_v2_tuner_20260414")
    parser.add_argument("--coarse-seed", type=int, default=42)
    parser.add_argument("--refine-seeds", default="42,43,44,45,46")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_command(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True)


def candidate_name(cfg: dict) -> str:
    return (
        f"thq{cfg['theta_high_quantile']:.2f}_"
        f"tlq{cfg['theta_low_quantile']:.2f}_"
        f"pw{cfg['prediction_weight']:.3f}_"
        f"ntb{cfg['no_trade_band']:.3f}"
    ).replace(".", "p")


def read_eval(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    output_root = (repo_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    baskets = load_json(repo_root / args.basket_file)
    base_params = load_json(repo_root / args.base_param_file)["JP"]
    assets = baskets["JP"]

    coarse_root = output_root / "coarse"
    refine_root = output_root / "refine"

    high_quants = [0.78, 0.80, 0.82, 0.84]
    low_quants = [0.35, 0.40]
    pred_weights = [0.020, 0.025, 0.030]
    no_trade_bands = [0.010, 0.015]

    candidates: list[dict] = []
    for thq, tlq, pw, ntb in itertools.product(high_quants, low_quants, pred_weights, no_trade_bands):
        cfg = dict(base_params)
        cfg.update(
            {
                "theta_high_quantile": thq,
                "theta_low_quantile": tlq,
                "prediction_weight": pw,
                "no_trade_band": ntb,
            }
        )
        candidates.append(cfg)

    coarse_rows: list[dict] = []
    for cfg in candidates:
        name = candidate_name(cfg)
        param_file = coarse_root / f"{name}.json"
        write_json(param_file, {"JP": cfg})
        study_root = coarse_root / name
        cmd = [
            sys.executable,
            "run_gen2_drd_v2_batch.py",
            "--markets",
            "JP",
            "--seeds",
            str(args.coarse_seed),
            "--param-file",
            str(param_file.relative_to(repo_root)),
            "--basket-file",
            args.basket_file,
            "--output-root",
            str(study_root.relative_to(repo_root)),
        ]
        run_command(cmd, repo_root, args.dry_run)
        if args.dry_run:
            continue
        eval_path = study_root / "runs" / "jp" / f"seed_{args.coarse_seed}" / "market_eval.csv"
        row = read_eval(eval_path)
        coarse_rows.append(
            {
                "candidate": name,
                "theta_high_quantile": cfg["theta_high_quantile"],
                "theta_low_quantile": cfg["theta_low_quantile"],
                "prediction_weight": cfg["prediction_weight"],
                "no_trade_band": cfg["no_trade_band"],
                "total_return_pct": float(row["total_return_pct"]),
                "max_drawdown_pct": float(row["max_drawdown_pct"]),
                "sharpe_ratio": float(row["sharpe_ratio"]),
            }
        )

    if args.dry_run:
        return

    coarse_rows.sort(key=lambda item: (item["total_return_pct"], item["sharpe_ratio"]), reverse=True)
    coarse_csv = output_root / "coarse_results.csv"
    with coarse_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(coarse_rows[0].keys()))
        writer.writeheader()
        writer.writerows(coarse_rows)

    refine_rows: list[dict] = []
    refine_seeds = [seed.strip() for seed in args.refine_seeds.split(",") if seed.strip()]
    for coarse_item in coarse_rows[: args.top_k]:
        name = coarse_item["candidate"]
        cfg = {
            "theta_high_quantile": coarse_item["theta_high_quantile"],
            "theta_low_quantile": coarse_item["theta_low_quantile"],
            "prediction_weight": coarse_item["prediction_weight"],
            "no_trade_band": coarse_item["no_trade_band"],
        }
        full_cfg = dict(base_params)
        full_cfg.update(cfg)
        param_file = refine_root / f"{name}.json"
        write_json(param_file, {"JP": full_cfg})
        study_root = refine_root / name
        cmd = [
            sys.executable,
            "run_gen2_drd_v2_batch.py",
            "--markets",
            "JP",
            "--seeds",
            ",".join(refine_seeds),
            "--param-file",
            str(param_file.relative_to(repo_root)),
            "--basket-file",
            args.basket_file,
            "--output-root",
            str(study_root.relative_to(repo_root)),
        ]
        run_command(cmd, repo_root, args.dry_run)

        seed_returns: list[float] = []
        seed_mdds: list[float] = []
        seed_sharpes: list[float] = []
        for seed in refine_seeds:
            eval_path = study_root / "runs" / "jp" / f"seed_{seed}" / "market_eval.csv"
            row = read_eval(eval_path)
            seed_returns.append(float(row["total_return_pct"]))
            seed_mdds.append(float(row["max_drawdown_pct"]))
            seed_sharpes.append(float(row["sharpe_ratio"]))
        refine_rows.append(
            {
                "candidate": name,
                "theta_high_quantile": full_cfg["theta_high_quantile"],
                "theta_low_quantile": full_cfg["theta_low_quantile"],
                "prediction_weight": full_cfg["prediction_weight"],
                "no_trade_band": full_cfg["no_trade_band"],
                "mean_return_pct": sum(seed_returns) / len(seed_returns),
                "mean_mdd_pct": sum(seed_mdds) / len(seed_mdds),
                "mean_sharpe": sum(seed_sharpes) / len(seed_sharpes),
                "return_std_pct": (
                    sum((value - (sum(seed_returns) / len(seed_returns))) ** 2 for value in seed_returns) / len(seed_returns)
                )
                ** 0.5,
            }
        )

    refine_rows.sort(key=lambda item: (item["mean_return_pct"], item["mean_sharpe"]), reverse=True)
    refine_csv = output_root / "refine_results.csv"
    with refine_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(refine_rows[0].keys()))
        writer.writeheader()
        writer.writerows(refine_rows)

    best_json = output_root / "best_candidate.json"
    write_json(best_json, refine_rows[0])
    print(f"Best candidate written to {best_json}")


if __name__ == "__main__":
    main()

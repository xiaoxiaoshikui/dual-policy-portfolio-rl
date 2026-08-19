from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DRD-v2 batches across markets.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--param-file", default="experiment_params/drd_v2_leaderboard_params_20260413.json")
    parser.add_argument("--basket-file", default="experiment_params/leaderboard_market_baskets_20260413.json")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    markets = [market.upper() for market in parse_csv(args.markets)]
    seeds = [int(seed) for seed in parse_csv(args.seeds)]
    params = json.loads((repo_root / args.param_file).read_text(encoding="utf-8"))
    baskets = json.loads((repo_root / args.basket_file).read_text(encoding="utf-8"))

    study_root = Path(args.output_root) if args.output_root else repo_root / "models" / "gen2" / "studies" / "drd_v2_batch"
    study_root.mkdir(parents=True, exist_ok=True)

    for market in markets:
        market_params = dict(params[market])
        assets = baskets[market]
        for seed in seeds:
            run_dir = study_root / "runs" / market.lower() / f"seed_{seed}"
            cmd = [
                sys.executable,
                "train_gen2_drd_v2.py",
                "--market",
                market,
                "--seed",
                str(seed),
                "--assets",
                ",".join(assets),
                "--output-dir",
                str(run_dir),
            ]
            for key, value in market_params.items():
                flag = f"--{key.replace('_', '-')}"
                if isinstance(value, bool):
                    cmd.append(flag if value else f"--no-{key.replace('_', '-')}")
                else:
                    cmd.extend([flag, str(value)])
            run_command(cmd, cwd=repo_root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

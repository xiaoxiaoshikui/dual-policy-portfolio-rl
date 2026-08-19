"""
Build fixed market baskets using training-period liquidity with a sector cap.

Protocol
--------
1. Use only the training split to estimate average dollar volume.
2. Filter out assets with weak training-period coverage.
3. Select highest-liquidity names subject to max names per sector.
4. If the strict sector cap cannot fill the basket, relax it incrementally.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from train_gen2 import RAW_FILE_BY_MARKET


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train-period liquid baskets with sector caps.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--max-per-sector", type=int, default=2)
    parser.add_argument("--min-train-coverage", type=float, default=0.95)
    parser.add_argument(
        "--sector-file",
        default="experiment_params/market_sector_map_20260413.json",
    )
    parser.add_argument(
        "--output-json",
        default="experiment_params/leaderboard_train_liquid_sectorcap_baskets_20260413.json",
    )
    parser.add_argument(
        "--output-report",
        default="experiment_params/leaderboard_train_liquid_sectorcap_report_20260413.csv",
    )
    return parser.parse_args()


def parse_markets(raw: str) -> list[str]:
    return [item.strip().upper() for item in raw.split(",") if item.strip()]


def load_sector_map(path: Path) -> dict[str, dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(market).upper(): {str(asset): str(sector) for asset, sector in mapping.items()}
        for market, mapping in payload.items()
    }


def load_panel(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, header=[0, 1], index_col=0)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() in {".pkl", ".pickle"}:
        df = pd.read_pickle(path)
    else:
        raise ValueError(f"Unsupported market file format: {path.suffix}")
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()
    return df


def select_market_basket(
    market: str,
    df: pd.DataFrame,
    sector_map: dict[str, str],
    train_ratio: float,
    num_assets: int,
    max_per_sector: int,
    min_train_coverage: float,
) -> tuple[list[str], pd.DataFrame]:
    close = df.xs("Close", axis=1, level=1)
    volume = df.xs("Volume", axis=1, level=1)
    split = int(len(df) * train_ratio)
    close_train = close.iloc[:split].copy()
    volume_train = volume.iloc[:split].copy()
    train_len = len(close_train)

    coverage = close_train.notna().sum().astype(int)
    coverage_ratio = coverage / max(1, train_len)
    avg_dollar_volume = (close_train * volume_train).mean(skipna=True).astype(float)

    rows = []
    for asset in close.columns:
        rows.append(
            {
                "market": market,
                "asset": asset,
                "sector": sector_map.get(asset, "Unknown"),
                "train_coverage": int(coverage.get(asset, 0)),
                "train_coverage_ratio": round(float(coverage_ratio.get(asset, 0.0)), 6),
                "avg_dollar_volume": float(avg_dollar_volume.get(asset, 0.0)),
            }
        )
    ranking = pd.DataFrame(rows).sort_values(
        by=["avg_dollar_volume", "train_coverage_ratio", "asset"],
        ascending=[False, False, True],
        kind="stable",
    )

    eligible = ranking[ranking["train_coverage_ratio"] >= float(min_train_coverage)].reset_index(drop=True)
    if len(eligible) < num_assets:
        eligible = ranking.reset_index(drop=True)

    chosen: list[str] = []
    sector_counts: Counter[str] = Counter()
    current_cap = int(max_per_sector)
    remaining = eligible.copy()

    while len(chosen) < num_assets and not remaining.empty:
        progress = False
        for _, row in remaining.iterrows():
            asset = str(row["asset"])
            sector = str(row["sector"])
            if sector_counts[sector] >= current_cap:
                continue
            chosen.append(asset)
            sector_counts[sector] += 1
            progress = True
            if len(chosen) >= num_assets:
                break
        remaining = remaining[~remaining["asset"].isin(chosen)].reset_index(drop=True)
        if len(chosen) >= num_assets:
            break
        if not progress:
            current_cap += 1

    if len(chosen) < num_assets:
        raise RuntimeError(f"{market}: unable to fill basket to {num_assets} assets.")

    ranking["selected"] = ranking["asset"].isin(chosen)
    ranking["selection_order"] = ranking["asset"].map({asset: i + 1 for i, asset in enumerate(chosen)})
    ranking["sector_cap_used"] = current_cap
    return chosen, ranking


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    sector_map = load_sector_map(repo_root / args.sector_file)
    baskets: dict[str, list[str]] = {}
    reports: list[pd.DataFrame] = []

    for market in parse_markets(args.markets):
        df = load_panel(repo_root / RAW_FILE_BY_MARKET[market])
        chosen, ranking = select_market_basket(
            market=market,
            df=df,
            sector_map=sector_map[market],
            train_ratio=args.train_ratio,
            num_assets=args.num_assets,
            max_per_sector=args.max_per_sector,
            min_train_coverage=args.min_train_coverage,
        )
        baskets[market] = chosen
        reports.append(ranking)

    output_json = repo_root / args.output_json
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(baskets, indent=2), encoding="utf-8")

    report_df = pd.concat(reports, ignore_index=True)
    report_path = repo_root / args.output_report
    report_df.to_csv(report_path, index=False)

    print(json.dumps(baskets, indent=2))
    print(f"Saved basket JSON -> {output_json}")
    print(f"Saved basket report -> {report_path}")


if __name__ == "__main__":
    main()

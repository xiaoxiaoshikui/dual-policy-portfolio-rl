"""
Event study for Gen2 gating behavior using saved eval_history.csv files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HORIZONS = [5, 10, 20]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Gen2 gating events.")
    parser.add_argument("--search-root", default="models/gen2/studies")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: models/gen2/analyses/gating_<timestamp>",
    )
    return parser.parse_args()


def find_eval_dirs(search_root: Path) -> list[Path]:
    return sorted(
        {
            path.parent
            for path in search_root.rglob("eval_history.csv")
            if (path.parent / "market_eval.csv").exists()
        }
    )


def add_forward_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["episode_id", "date"]).copy()
    for horizon in HORIZONS:
        fut_ret = []
        fut_reward = []
        fut_vol = []
        for _, group in frame.groupby("episode_id", sort=False):
            values = group["portfolio_value"].astype(float).to_numpy()
            rewards = group["reward"].astype(float).to_numpy()
            n = len(group)
            ret_arr = np.full(n, np.nan)
            reward_arr = np.full(n, np.nan)
            vol_arr = np.full(n, np.nan)
            for idx in range(n):
                end = idx + horizon
                if end < n:
                    future_rewards = rewards[idx + 1 : end + 1]
                    reward_arr[idx] = float(np.sum(future_rewards))
                    vol_arr[idx] = float(np.std(future_rewards))
                    ret_arr[idx] = float(values[end] / values[idx] - 1.0)
            fut_ret.extend(ret_arr.tolist())
            fut_reward.extend(reward_arr.tolist())
            fut_vol.extend(vol_arr.tolist())
        frame[f"future_return_pct_{horizon}"] = np.array(fut_ret, dtype=float) * 100.0
        frame[f"future_reward_sum_{horizon}"] = np.array(fut_reward, dtype=float)
        frame[f"future_vol_{horizon}"] = np.array(fut_vol, dtype=float)
    return frame


def main() -> None:
    args = parse_args()
    search_root = Path(args.search_root)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("models") / "gen2" / "analyses" / f"gating_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    event_rows: list[pd.DataFrame] = []
    baseline_rows: list[pd.DataFrame] = []
    for run_dir in find_eval_dirs(search_root):
        eval_path = run_dir / "eval_history.csv"
        summary_path = run_dir / "market_eval.csv"
        try:
            eval_summary = pd.read_csv(summary_path).iloc[0].to_dict()
            history = pd.read_csv(eval_path)
        except Exception:
            continue

        if "mode" not in history.columns or history["mode"].nunique() < 2:
            continue

        history["date"] = pd.to_datetime(history["date"], errors="coerce")
        history = history.dropna(subset=["date"]).copy()
        if history.empty:
            continue

        history = add_forward_metrics(history)
        history["prev_mode"] = history.groupby("episode_id")["mode"].shift(1)
        history["event_type"] = np.where(
            (history["prev_mode"] == "agg") & (history["mode"] == "con"),
            "agg_to_con",
            np.where(
                (history["prev_mode"] == "con") & (history["mode"] == "agg"),
                "con_to_agg",
                None,
            ),
        )
        common = {
            "run_dir": str(run_dir),
            "market": eval_summary.get("market"),
            "training_scheme": eval_summary.get("training_scheme"),
        }

        baseline = history.copy()
        for key, value in common.items():
            baseline[key] = value
        baseline_rows.append(baseline)

        events = history[history["event_type"].notna()].copy()
        if events.empty:
            continue
        for key, value in common.items():
            events[key] = value
        event_rows.append(events)

    all_steps = pd.concat(baseline_rows, ignore_index=True) if baseline_rows else pd.DataFrame()
    events = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    if not all_steps.empty:
        all_steps.to_csv(output_dir / "step_level_metrics.csv", index=False)
    if not events.empty:
        events.to_csv(output_dir / "event_level_metrics.csv", index=False)

    summary_rows: list[dict] = []
    if not events.empty:
        for (market, training_scheme, event_type), group in events.groupby(["market", "training_scheme", "event_type"]):
            ref = all_steps[
                (all_steps["market"] == market)
                & (all_steps["training_scheme"] == training_scheme)
            ]
            row = {
                "market": market,
                "training_scheme": training_scheme,
                "event_type": event_type,
                "num_events": int(len(group)),
                "mean_risk": pd.to_numeric(group.get("risk"), errors="coerce").mean(),
            }
            for horizon in HORIZONS:
                event_mean = pd.to_numeric(group[f"future_return_pct_{horizon}"], errors="coerce").mean()
                ref_mean = pd.to_numeric(ref[f"future_return_pct_{horizon}"], errors="coerce").mean()
                vol_mean = pd.to_numeric(group[f"future_vol_{horizon}"], errors="coerce").mean()
                row[f"future_return_pct_{horizon}_mean"] = event_mean
                row[f"future_return_pct_{horizon}_delta_vs_all"] = event_mean - ref_mean
                row[f"future_vol_{horizon}_mean"] = vol_mean
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "event_summary.csv", index=False)
    if not summary.empty:
        print(summary.to_string(index=False))
    print(f"Saved analysis -> {output_dir}")


if __name__ == "__main__":
    main()

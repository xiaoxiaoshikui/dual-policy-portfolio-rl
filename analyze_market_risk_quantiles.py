from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_gen2 import RAW_FILE_BY_MARKET, load_market_panel


def parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def rolling_cvar(losses: np.ndarray, window_size: int, confidence_level: float) -> np.ndarray:
    values: list[float] = []
    for end in range(1, len(losses) + 1):
        start = max(0, end - window_size)
        window = np.sort(losses[start:end])[::-1]
        n_tail = max(1, int((1.0 - confidence_level) * len(window)))
        values.append(float(window[:n_tail].mean()))
    return np.asarray(values, dtype=np.float32)


def describe_quantiles(series: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    return {f"p{int(q * 100):02d}": round(float(np.quantile(series, q)), 6) for q in quantiles}


def estimate_mode_share(signal: np.ndarray, theta_high: float, theta_low: float, min_dwell_steps: int) -> dict[str, float]:
    mode = "agg"
    mode_steps = 0
    con_steps = 0
    switches = 0

    for score in signal:
        can_switch = mode_steps >= min_dwell_steps
        if mode == "agg" and can_switch and score > theta_high:
            mode = "con"
            mode_steps = 0
            switches += 1
        elif mode == "con" and can_switch and score < theta_low:
            mode = "agg"
            mode_steps = 0
            switches += 1
        if mode == "con":
            con_steps += 1
        mode_steps += 1

    total = max(1, len(signal))
    return {
        "estimated_con_share": round(float(con_steps / total), 6),
        "estimated_switches": int(switches),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose market-level rolling CVaR distributions and suggest thresholds.")
    parser.add_argument("--markets", default="AUS,HK,JP,SG")
    parser.add_argument("--basket-file", default="experiment_params/leaderboard_market_baskets_20260413.json")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--risk-windows", default="5,10,20")
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--theta-high-quantile", type=float, default=0.8)
    parser.add_argument("--theta-low-quantile", type=float, default=0.4)
    parser.add_argument("--min-dwell-steps", type=int, default=10)
    parser.add_argument("--output-dir", default="models/gen2/analyses/market_risk_quantiles_20260413")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    basket_map = json.loads((repo_root / args.basket_file).read_text(encoding="utf-8"))
    markets = [market.upper() for market in parse_csv_list(args.markets)]
    risk_windows = [int(x) for x in parse_csv_list(args.risk_windows)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    signal_rows: list[dict] = []

    for market in markets:
        explicit_assets = basket_map.get(market)
        if not explicit_assets:
            raise ValueError(f"No basket defined for market {market} in {args.basket_file}")

        panel, selected_assets, coverage = load_market_panel(
            market=market,
            data_file=None,
            num_assets=len(explicit_assets),
            explicit_assets=list(explicit_assets),
        )
        split = int(len(panel) * args.train_ratio)
        df_train = panel.iloc[:split].copy()

        close = df_train.xs("Close", axis=1, level=1).loc[:, selected_assets]
        returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")
        if returns.empty:
            raise RuntimeError(f"{market}: not enough rows to compute return diagnostics.")

        equal_weight_ret = returns.mean(axis=1).to_numpy(dtype=np.float32)
        reward = np.log(np.clip(1.0 + equal_weight_ret, 1e-8, None))
        downside_losses = np.maximum(0.0, -reward).astype(np.float32)

        for risk_window in risk_windows:
            signal = rolling_cvar(downside_losses, risk_window, args.confidence_level)
            q = describe_quantiles(signal, [0.25, args.theta_low_quantile, 0.5, 0.75, args.theta_high_quantile, 0.95])
            theta_high = float(np.quantile(signal, args.theta_high_quantile))
            theta_low = float(np.quantile(signal, args.theta_low_quantile))
            regime = estimate_mode_share(
                signal=signal,
                theta_high=theta_high,
                theta_low=theta_low,
                min_dwell_steps=args.min_dwell_steps,
            )
            summary_rows.append(
                {
                    "market": market,
                    "num_assets": len(selected_assets),
                    "train_rows": len(df_train),
                    "risk_window": risk_window,
                    "confidence_level": args.confidence_level,
                    "theta_high_quantile": args.theta_high_quantile,
                    "theta_low_quantile": args.theta_low_quantile,
                    "suggested_theta_high": round(theta_high, 6),
                    "suggested_theta_low": round(theta_low, 6),
                    "min_dwell_steps": args.min_dwell_steps,
                    **q,
                    **regime,
                }
            )
            signal_rows.extend(
                {
                    "market": market,
                    "date": str(date.date()),
                    "risk_window": risk_window,
                    "equal_weight_return": round(float(ret), 8),
                    "reward": round(float(r), 8),
                    "downside_loss": round(float(loss), 8),
                    "rolling_cvar": round(float(sig), 8),
                }
                for date, ret, r, loss, sig in zip(returns.index, equal_weight_ret, reward, downside_losses, signal)
            )

    summary = pd.DataFrame(summary_rows)
    signals = pd.DataFrame(signal_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    signals.to_csv(output_dir / "signals.csv", index=False)
    (output_dir / "summary.json").write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"Saved outputs -> {output_dir}")


if __name__ == "__main__":
    main()

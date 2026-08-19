"""
Command-line entrypoint for retraining the refactored Gen1 dual-PPO agent.

Example:
    python train_gen1.py --market AUS --max-stocks 2 --timesteps-agg 5000 --timesteps-con 3000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from data.download_data import TICKERS
from src.agents import DualPPOTrainer, RiskPenaltyWrapper, SlidingWindowRiskMeasure
from src.environments import AUSEnv, HKEnv, JPEnv, SGEnv


ENV_BY_MARKET = {
    "AUS": AUSEnv,
    "HK": HKEnv,
    "JP": JPEnv,
    "SG": SGEnv,
}

RAW_FILE_BY_MARKET = {
    "AUS": Path("data/raw/aus_top20_ohlcv.xlsx"),
    "HK": Path("data/raw/hk_top20_ohlcv.xlsx"),
    "JP": Path("data/raw/jp_top20_ohlcv.xlsx"),
    "SG": Path("data/raw/sg_top20_ohlcv.xlsx"),
}

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the refactored Gen1 DualPPO agent for one market."
    )
    parser.add_argument("--market", choices=sorted(TICKERS.keys()), required=True)
    parser.add_argument(
        "--data-source",
        choices=["local", "yfinance"],
        default="local",
        help="Use local Excel data by default; yfinance remains available as a fallback.",
    )
    parser.add_argument(
        "--data-file",
        default=None,
        help="Optional local Excel override. Expected format: MultiIndex columns (stock, field).",
    )
    parser.add_argument("--start", default="2010-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2023-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-agg", type=int, default=50_000)
    parser.add_argument("--timesteps-con", type=int, default=30_000)
    parser.add_argument("--ppo-n-steps", type=int, default=2048)
    parser.add_argument("--ppo-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto", help="PPO device: auto, cpu, cuda, ...")
    parser.add_argument("--theta-high", type=float, default=0.05)
    parser.add_argument("--theta-low", type=float, default=0.01)
    parser.add_argument("--min-dwell-steps", type=int, default=5)
    parser.add_argument("--lambda-risk", type=float, default=0.5)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--risk-window", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-stocks",
        type=int,
        default=None,
        help="Limit training to the first N stocks for smoke runs.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: models/gen1/<market>/run_<timestamp>",
    )
    return parser.parse_args()


def download_market_data(
    market: str,
    start: str,
    end: str,
    window_size: int,
    max_stocks: int | None,
) -> dict[str, pd.DataFrame]:
    ticker_map = TICKERS[market]
    if max_stocks is not None:
        selected_items = list(ticker_map.items())[:max_stocks]
        ticker_map = dict(selected_items)

    symbols = list(ticker_map.values())
    print(f"Downloading {len(symbols)} tickers for {market} ({start} -> {end}) ...")

    raw = yf.download(
        tickers=symbols,
        start=start,
        end=end,
        auto_adjust=True,
        progress=True,
    )
    if raw.empty:
        raise RuntimeError("No data returned by yfinance.")

    stock_data: dict[str, pd.DataFrame] = {}
    for name, sym in ticker_map.items():
        try:
            if len(symbols) == 1:
                df = raw[OHLCV].copy()
            else:
                df = raw.xs(sym, axis=1, level=1)[OHLCV].copy()
            df = df.dropna()
            if len(df) > window_size * 2:
                stock_data[name] = df
                print(f"  OK   {name:30s} ({sym}): {len(df)} rows")
            else:
                print(f"  SKIP {name:30s} ({sym}): only {len(df)} rows")
        except Exception as exc:
            print(f"  SKIP {name:30s} ({sym}): {exc}")

    if not stock_data:
        raise RuntimeError("No usable stocks after cleaning.")
    return stock_data


def load_local_market_data(
    market: str,
    window_size: int,
    max_stocks: int | None,
    data_file: str | None,
) -> dict[str, pd.DataFrame]:
    path = Path(data_file) if data_file else RAW_FILE_BY_MARKET[market]
    if not path.exists():
        raise FileNotFoundError(f"Local data file not found: {path}")

    print(f"Loading local data for {market} from {path} ...")
    # First try the new refactored dataset format:
    #   columns = MultiIndex(stock, field), index = Date
    try:
        modern = pd.read_excel(path, header=[0, 1], index_col=0)
        if isinstance(modern.columns, pd.MultiIndex):
            modern.index = pd.to_datetime(modern.index, errors="coerce")
            modern = modern[modern.index.notna()]
            stock_names = list(dict.fromkeys(modern.columns.get_level_values(0)))
            if max_stocks is not None:
                stock_names = stock_names[:max_stocks]

            stock_data: dict[str, pd.DataFrame] = {}
            for name in stock_names:
                try:
                    df = modern[name][OHLCV].copy()
                    df.index = pd.to_datetime(df.index, errors="coerce")
                    df = df[df.index.notna()].dropna().sort_index()
                    if len(df) > window_size * 2:
                        stock_data[name] = df
                        print(f"  OK   {name:30s}: {len(df)} rows")
                    else:
                        print(f"  SKIP {name:30s}: only {len(df)} rows")
                except Exception:
                    continue

            if stock_data:
                return stock_data
    except Exception:
        pass

    # Fallback to the legacy Bloomberg-style export format.
    raw = pd.read_excel(path, header=None)
    stock_fields: dict[str, dict[str, int]] = {}

    # The historical Excel files use a wide export format:
    #   row 3: stock names repeated across columns
    #   row 6: user-facing field names (Date/Open/Close/High/Low/VWAP)
    #   row 7+: actual observations
    for col_idx in range(raw.shape[1]):
        stock_name = raw.iat[3, col_idx]
        field_name = raw.iat[6, col_idx]
        if pd.isna(stock_name) or pd.isna(field_name):
            continue
        stock_name = str(stock_name).strip()
        field_name = str(field_name).strip()
        stock_fields.setdefault(stock_name, {})[field_name] = col_idx

    stock_names = list(stock_fields)
    if max_stocks is not None:
        stock_names = stock_names[:max_stocks]

    stock_data: dict[str, pd.DataFrame] = {}
    for name in stock_names:
        try:
            field_map = stock_fields[name]
            required_fields = ["Date", "Open", "Close", "High", "Low"]
            missing_fields = [field for field in required_fields if field not in field_map]
            if missing_fields:
                raise ValueError(f"missing fields: {missing_fields}")

            ordered_fields = [field for field in ["Date", "Open", "Close", "High", "Low", "VWAP"] if field in field_map]
            block = raw.iloc[7:, [field_map[field] for field in ordered_fields]].copy()
            block.columns = ordered_fields

            block["Date"] = pd.to_datetime(block["Date"], errors="coerce")
            numeric_fields = [field for field in ordered_fields if field != "Date"]
            for field in numeric_fields:
                block[field] = pd.to_numeric(block[field], errors="coerce")

            df = (
                block.dropna(subset=["Date", "Open", "Close", "High", "Low"])
                .set_index("Date")
                .sort_index()
            )
            if len(df) > window_size * 2:
                stock_data[name] = df
                print(f"  OK   {name:30s}: {len(df)} rows")
            else:
                print(f"  SKIP {name:30s}: only {len(df)} rows")
        except Exception as exc:
            print(f"  SKIP {name:30s}: {exc}")

    if not stock_data:
        raise RuntimeError("No usable stocks found in local dataset.")
    return stock_data


def save_run_config(output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)


def main() -> None:
    args = parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be in (0, 1).")
    if args.theta_low >= args.theta_high:
        raise ValueError("--theta-low must be smaller than --theta-high.")
    if args.min_dwell_steps < 0:
        raise ValueError("--min-dwell-steps must be >= 0.")

    market = args.market.upper()
    env_cls = ENV_BY_MARKET[market]

    run_name = pd.Timestamp.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path("models") / "gen1" / market.lower() / run_name
    save_run_config(output_dir, args)

    if args.data_source == "local":
        stock_data = load_local_market_data(
            market=market,
            window_size=args.window_size,
            max_stocks=args.max_stocks,
            data_file=args.data_file,
        )
    else:
        stock_data = download_market_data(
            market=market,
            start=args.start,
            end=args.end,
            window_size=args.window_size,
            max_stocks=args.max_stocks,
        )

    rows: list[dict[str, float | int | str]] = []

    for name, df in stock_data.items():
        safe_name = name.replace(" ", "_").replace("/", "-")
        print("\n" + "=" * 60)
        print(f"Training: {name} ({len(df)} rows)")

        split = int(len(df) * args.train_ratio)
        df_train = df.iloc[:split].copy()
        df_test = df.iloc[split:].copy()
        print(f"  train={len(df_train)}, test={len(df_test)}")

        if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
            print("  SKIP: insufficient rows after split")
            continue

        try:
            risk_measure = SlidingWindowRiskMeasure(
                confidence_level=args.confidence_level,
                window_size=args.risk_window,
            )

            env_agg = env_cls(
                df_train,
                window_size=args.window_size,
                frame_bound=(args.window_size, len(df_train)),
            )
            env_con_base = env_cls(
                df_train,
                window_size=args.window_size,
                frame_bound=(args.window_size, len(df_train)),
            )
            env_con = RiskPenaltyWrapper(
                env_con_base,
                risk_measure=risk_measure,
                lambda_risk=args.lambda_risk,
            )

            trainer = DualPPOTrainer(
                env_agg=env_agg,
                env_con=env_con,
                risk_measure=risk_measure,
                theta_high=args.theta_high,
                theta_low=args.theta_low,
                min_dwell_steps=args.min_dwell_steps,
                ppo_kwargs={
                    "seed": args.seed,
                    "n_steps": args.ppo_n_steps,
                    "batch_size": args.ppo_batch_size,
                    "learning_rate": args.learning_rate,
                    "device": args.device,
                },
            )
            trainer.train(
                total_timesteps_agg=args.timesteps_agg,
                total_timesteps_con=args.timesteps_con,
            )

            env_test = env_cls(
                df_test,
                window_size=args.window_size,
                frame_bound=(args.window_size, len(df_test)),
            )
            rewards = trainer.test(
                env_test,
                n_episodes=args.eval_episodes,
                seed=args.seed,
                deterministic=True,
            )

            save_path = output_dir / safe_name
            trainer.save(str(save_path))

            rows.append(
                {
                    "stock": name,
                    "episodes": len(rewards),
                    "mean_reward": round(float(np.mean(rewards)), 6),
                    "std_reward": round(float(np.std(rewards)), 6),
                    "min_reward": round(float(np.min(rewards)), 6),
                    "max_reward": round(float(np.max(rewards)), 6),
                }
            )
            print(f"  Saved -> {save_path}")
        except Exception as exc:
            print(f"  ERROR training {name}: {exc}")

    print("\n" + "=" * 60)
    if not rows:
        raise RuntimeError("Training finished but no stocks completed successfully.")

    df_results = pd.DataFrame(rows).sort_values("mean_reward", ascending=False)
    results_path = output_dir / f"{market.lower()}_test_rewards.csv"
    df_results.to_csv(results_path, index=False)
    print(df_results.to_string(index=False))
    print(f"\nSaved results -> {results_path}")
    print(f"Run artifacts -> {output_dir}")


if __name__ == "__main__":
    main()

"""
Download hourly OHLCV data for CRYPTO_H1 via Binance public klines API.

Usage:
    python data/download_crypto_hourly.py
    python data/download_crypto_hourly.py --start 2018-01-01 --end 2026-04-15
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests


BINANCE_ENDPOINT = "https://api.binance.com/api/v3/klines"
INTERVAL = "1h"
LIMIT = 1000
OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

SYMBOLS = {
    "BTC CRYPTO": "BTCUSDT",
    "ETH CRYPTO": "ETHUSDT",
    "BNB CRYPTO": "BNBUSDT",
    "XRP CRYPTO": "XRPUSDT",
    "ADA CRYPTO": "ADAUSDT",
    "DOGE CRYPTO": "DOGEUSDT",
    "LTC CRYPTO": "LTCUSDT",
    "BCH CRYPTO": "BCHUSDT",
    "XLM CRYPTO": "XLMUSDT",
    "ETC CRYPTO": "ETCUSDT",
    "XMR CRYPTO": "XMRUSDT",
    "DASH CRYPTO": "DASHUSDT",
    "EOS CRYPTO": "EOSUSDT",
    "TRX CRYPTO": "TRXUSDT",
    "XTZ CRYPTO": "XTZUSDT",
    "LINK CRYPTO": "LINKUSDT",
    "ATOM CRYPTO": "ATOMUSDT",
    "SOL CRYPTO": "SOLUSDT",
    "AVAX CRYPTO": "AVAXUSDT",
    "NEO CRYPTO": "NEOUSDT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download CRYPTO_H1 hourly OHLCV data from Binance.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-04-15")
    parser.add_argument("--out", default="data/raw/crypto_top20_ohlcv_h1.parquet")
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument("--assets", default=None, help="Comma-separated subset of asset labels to download.")
    return parser.parse_args()


def to_ms(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp() * 1000)


def fetch_symbol(symbol: str, start_ms: int, end_ms: int, sleep_seconds: float) -> pd.DataFrame:
    rows: list[list] = []
    cursor = start_ms

    while cursor < end_ms:
        response = requests.get(
            BINANCE_ENDPOINT,
            params={
                "symbol": symbol,
                "interval": INTERVAL,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": LIMIT,
            },
            timeout=30,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        next_cursor = last_open + 60 * 60 * 1000
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(sleep_seconds)

    if not rows:
        raise RuntimeError(f"No Binance klines returned for {symbol}.")

    df = pd.DataFrame(
        {
            "Open": [float(item[1]) for item in rows],
            "High": [float(item[2]) for item in rows],
            "Low": [float(item[3]) for item in rows],
            "Close": [float(item[4]) for item in rows],
            "Volume": [float(item[5]) for item in rows],
        },
        index=pd.to_datetime([int(item[0]) for item in rows], unit="ms", utc=True).tz_convert("UTC").tz_localize(None),
    )
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df.index.name = "DateTime"
    return df


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_ms = to_ms(args.start)
    end_ms = to_ms(args.end)

    requested_assets = None
    if args.assets:
        requested_assets = [item.strip() for item in args.assets.split(",") if item.strip()]
        missing = [asset for asset in requested_assets if asset not in SYMBOLS]
        if missing:
            raise ValueError(f"Unknown crypto assets: {missing}")

    selected = {asset: symbol for asset, symbol in SYMBOLS.items() if requested_assets is None or asset in requested_assets}

    frames = {}
    print(f"[CRYPTO_H1] Downloading {len(selected)} symbols ({args.start} -> {args.end})")
    for asset, symbol in selected.items():
        try:
            df = fetch_symbol(symbol, start_ms=start_ms, end_ms=end_ms, sleep_seconds=args.sleep_seconds)
        except Exception as exc:
            print(f"  WARNING: {symbol} ({asset}) failed: {exc}")
            continue
        df.columns = pd.MultiIndex.from_product([[asset], OHLCV_COLS])
        frames[asset] = df
        print(f"  OK: {symbol} ({asset}) -> {len(df)} rows")

    if not frames:
        raise RuntimeError("No crypto hourly data downloaded.")

    result = pd.concat(frames.values(), axis=1).sort_index()
    result.index.name = "DateTime"
    result.to_parquet(out_path)
    print(f"Saved -> {out_path} ({len(result)} rows, {len(frames)} assets)")


if __name__ == "__main__":
    main()

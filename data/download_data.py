"""
Download OHLCV data for AUS / HK / JP / SG / CRYPTO markets via Yahoo Finance.

Requirements:
    pip install openpyxl pandas requests

Usage:
    python download_data.py                        # download all markets
    python download_data.py --market AUS           # download one market
    python download_data.py --start 2010-01-01 --end 2023-12-31
"""

import argparse
import os
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Ticker mappings  (Bloomberg ticker  ->  Yahoo Finance ticker)
# ---------------------------------------------------------------------------

TICKERS = {
    "AUS": {
        "ANZ AU Equity":  "ANZ.AX",
        "BHP AU Equity":  "BHP.AX",
        "CBA AU Equity":  "CBA.AX",
        "CSL AU Equity":  "CSL.AX",
        "FMG AU Equity":  "FMG.AX",
        "GMG AU Equity":  "GMG.AX",
        "IGO AU Equity":  "IGO.AX",
        "MQG AU Equity":  "MQG.AX",
        "NAB AU Equity":  "NAB.AX",
        "ORG AU Equity":  "ORG.AX",
        "RIO AU Equity":  "RIO.AX",
        "SVW AU Equity":  "SGH.AX",
        "TLS AU Equity":  "TLS.AX",
        "WBC AU Equity":  "WBC.AX",
        "WDS AU Equity":  "WDS.AX",
        "WES AU Equity":  "WES.AX",
        "WOW AU Equity":  "WOW.AX",
        "TCL AU Equity":  "TCL.AX",
        "COL AU Equity":  "COL.AX",
        "MIN AU Equity":  "MIN.AX",
    },
    "HK": {
        "700 HK Equity":  "0700.HK",   # Tencent
        "941 HK Equity":  "0941.HK",   # China Mobile
        "939 HK Equity":  "0939.HK",   # CCB
        "1398 HK Equity": "1398.HK",   # ICBC
        "388 HK Equity":  "0388.HK",   # HKEX
        "3988 HK Equity": "3988.HK",   # BOC
        "2318 HK Equity": "2318.HK",   # Ping An
        "1211 HK Equity": "1211.HK",   # BYD
        "883 HK Equity":  "0883.HK",   # CNOOC
        "981 HK Equity":  "0981.HK",   # SMIC
        "5 HK Equity":    "0005.HK",   # HSBC
        "2 HK Equity":    "0002.HK",   # CLP
        "1 HK Equity":    "0001.HK",   # CKH
        "12 HK Equity":   "0012.HK",   # Henderson Land
        "16 HK Equity":   "0016.HK",   # Sun Hung Kai
        "17 HK Equity":   "0017.HK",   # New World Dev
        "19 HK Equity":   "0019.HK",   # Swire Pacific
        "2388 HK Equity": "2388.HK",   # BOC Hong Kong
        "3 HK Equity":    "0003.HK",   # HK & China Gas
        "66 HK Equity":   "0066.HK",   # MTR
    },
    "JP": {
        "7203 JP Equity": "7203.T",    # Toyota
        "9984 JP Equity": "9984.T",    # SoftBank Group
        "9983 JP Equity": "9983.T",    # Fast Retailing
        "6758 JP Equity": "6758.T",    # Sony
        "8035 JP Equity": "8035.T",    # Tokyo Electron
        "6861 JP Equity": "6861.T",    # Keyence
        "8306 JP Equity": "8306.T",    # Mitsubishi UFJ
        "8316 JP Equity": "8316.T",    # Sumitomo Mitsui
        "6367 JP Equity": "6367.T",    # Daikin
        "9107 JP Equity": "9107.T",    # Kawasaki Kisen
        "6857 JP Equity": "6857.T",    # Advantest
        "7974 JP Equity": "7974.T",    # Nintendo
        "6920 JP Equity": "6920.T",    # Lasertec
        "4063 JP Equity": "4063.T",    # Shin-Etsu Chemical
        "6146 JP Equity": "6146.T",    # Disco
        "6254 JP Equity": "6254.T",    # Nagase & Co
        "6723 JP Equity": "6723.T",    # Renesas
        "7003 JP Equity": "7003.T",    # Mitsui Engineering
        "8058 JP Equity": "8058.T",    # Mitsubishi Corp
        "7735 JP Equity": "7735.T",    # Screen Holdings
        "1570 JP Equity": "1570.T",    # Nikkei 225 Leveraged ETF
    },
    "SG": {
        "DBS SP Equity":    "D05.SI",   # DBS Group
        "UOB SP Equity":    "U11.SI",   # United Overseas Bank
        "OCBC SP Equity":   "O39.SI",   # OCBC
        "SIA SP Equity":    "C6L.SI",   # Singapore Airlines
        "SGX SP Equity":    "S68.SI",   # Singapore Exchange
        "SATS SP Equity":   "S58.SI",   # SATS
        "KEP SP Equity":    "BN4.SI",   # Keppel Corp
        "STE SP Equity":    "S63.SI",   # ST Engineering
        "CIT SP Equity":    "C09.SI",   # City Developments
        "CLI SP Equity":    "9CI.SI",   # CapitaLand Investment
        "GENS SP Equity":   "G13.SI",   # Genting Singapore
        "JCNC SP Equity":   "C07.SI",   # Jardine Cycle & Carriage
        "SCI SP Equity":    "U96.SI",   # Sembcorp Industries
        "ST SP Equity":     "Z74.SI",   # Singtel
        "UOL SP Equity":    "U14.SI",   # UOL Group
        "WIL SP Equity":    "F34.SI",   # Wilmar International
        "YZJSGD SP Equity": "BS6.SI",   # Yangzijiang Shipbuilding
        "THBEV SP Equity":  "Y92.SI",   # Thai Beverage
        "STM SP Equity":    "S85.SI",   # Straits Trading
    },
    "CRYPTO": {
        "BTC CRYPTO":   "BTC-USD",
        "ETH CRYPTO":   "ETH-USD",
        "BNB CRYPTO":   "BNB-USD",
        "XRP CRYPTO":   "XRP-USD",
        "ADA CRYPTO":   "ADA-USD",
        "DOGE CRYPTO":  "DOGE-USD",
        "LTC CRYPTO":   "LTC-USD",
        "BCH CRYPTO":   "BCH-USD",
        "XLM CRYPTO":   "XLM-USD",
        "ETC CRYPTO":   "ETC-USD",
        "XMR CRYPTO":   "XMR-USD",
        "DASH CRYPTO":  "DASH-USD",
        "EOS CRYPTO":   "EOS-USD",
        "TRX CRYPTO":   "TRX-USD",
        "XTZ CRYPTO":   "XTZ-USD",
        "LINK CRYPTO":  "LINK-USD",
        "ATOM CRYPTO":  "ATOM-USD",
        "SOL CRYPTO":   "SOL-USD",
        "AVAX CRYPTO":  "AVAX-USD",
        "NEO CRYPTO":   "NEO-USD",
    },
}

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
USER_AGENT = "Mozilla/5.0"


def _to_unix_seconds(date_str: str) -> int:
    return int(pd.Timestamp(date_str).timestamp())


def fetch_symbol_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch one symbol from Yahoo Finance chart API.

    The endpoint exposes raw OHLC and adjusted close. We derive adjusted
    OHLC using the ratio:
        factor = adjclose / close
    so the output is comparable to yfinance(auto_adjust=True).
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {
        "period1": _to_unix_seconds(start),
        "period2": _to_unix_seconds(end),
        "interval": "1d",
        "includeAdjustedClose": "true",
        "events": "div,splits",
    }
    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    chart = payload.get("chart", {})
    error = chart.get("error")
    if error:
        raise RuntimeError(f"Yahoo API error for {symbol}: {error}")

    result = chart.get("result")
    if not result:
        raise RuntimeError(f"No chart result for {symbol}")

    result0 = result[0]
    timestamps = result0.get("timestamp") or []
    quote = (result0.get("indicators", {}).get("quote") or [{}])[0]
    adjclose_block = (result0.get("indicators", {}).get("adjclose") or [{}])[0]
    timezone_name = result0.get("meta", {}).get("exchangeTimezoneName", "UTC")

    if not timestamps:
        raise RuntimeError(f"No timestamps returned for {symbol}")

    index = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert(timezone_name)
        .tz_localize(None)
    )
    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        },
        index=index,
    )

    adjclose = adjclose_block.get("adjclose")
    if adjclose is not None:
        close = pd.to_numeric(df["Close"], errors="coerce")
        adjclose_series = pd.Series(adjclose, index=df.index, dtype="float64")
        factor = adjclose_series.div(close.replace(0, pd.NA))
        factor = factor.replace([pd.NA, float("inf"), float("-inf")], pd.NA)

        for col in ["Open", "High", "Low", "Close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce") * factor

    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df[OHLCV_COLS].dropna(how="all")
    df.index.name = "Date"
    return df


def download_market(market: str, start: str, end: str, output_dir: str) -> None:
    """Download and save OHLCV data for one market as a multi-column Excel file."""
    ticker_map = TICKERS[market]
    print(f"\n[{market}] Downloading {len(ticker_map)} tickers ({start} to {end}) ...")

    frames = {}
    for name, sym in ticker_map.items():
        try:
            stock_df = fetch_symbol_ohlcv(sym, start=start, end=end)
        except Exception as exc:
            print(f"  WARNING: {sym} ({name}) failed: {exc}")
            continue
        if stock_df.empty:
            print(f"  WARNING: {sym} ({name}) returned no rows, skipping.")
            continue
        stock_df.columns = pd.MultiIndex.from_product([[name], OHLCV_COLS])
        frames[name] = stock_df
        print(f"  OK: {sym} ({name}) -> {len(stock_df)} rows")

    if not frames:
        print(f"  ERROR: no valid data for {market}.")
        return

    result = pd.concat(frames.values(), axis=1)
    result.index.name = "Date"

    out_path = os.path.join(output_dir, f"{market.lower()}_top20_ohlcv.xlsx")
    result.to_excel(out_path)
    print(f"  Saved -> {out_path}  ({len(result)} rows, {len(frames)} stocks)")


def main():
    parser = argparse.ArgumentParser(description="Download market OHLCV data from Yahoo Finance.")
    parser.add_argument("--market", choices=list(TICKERS.keys()) + ["ALL"], default="ALL",
                        help="Market to download (default: ALL)")
    parser.add_argument("--start", default="2010-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end",   default="2023-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "raw"),
                        help="Output directory (default: data/raw/)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    markets = list(TICKERS.keys()) if args.market == "ALL" else [args.market]
    for market in markets:
        download_market(market, args.start, args.end, args.outdir)

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()

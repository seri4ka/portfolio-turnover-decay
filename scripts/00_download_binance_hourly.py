"""Download hourly cryptocurrency OHLCV data from the public Binance Spot API.

This script is provided to make the empirical-data reconstruction pipeline transparent.
It downloads raw kline/candlestick data and stores one CSV file per symbol under
``data/raw/binance_hourly``. It can also build simple close/volume panels under
``data/processed`` for downstream experiments.

Example
-------
python scripts/00_download_binance_hourly.py \
    --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT XRPUSDT ADAUSDT DOGEUSDT AVAXUSDT LINKUSDT LTCUSDT \
    --start 2021-01-01 \
    --end 2024-06-30 \
    --make-panels

Notes
-----
- The endpoint used here is Binance Spot public klines:
  https://api.binance.com/api/v3/klines
- No API key is required.
- Binance availability can depend on the user's jurisdiction and network.
- Raw data are downloaded from Binance at runtime and are not redistributed with the
  manuscript repository.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests import Session
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
]
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]
NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]


@dataclass(frozen=True)
class DownloadConfig:
    symbols: list[str]
    start_ms: int
    end_ms: int
    interval: str
    out_dir: Path
    processed_dir: Path
    base_url: str
    limit: int
    sleep: float
    timeout: float
    max_retries: int
    overwrite: bool
    make_panels: bool


def parse_utc_ms(value: str) -> int:
    """Parse a date/datetime string into UTC milliseconds."""
    value = value.strip()
    if len(value) == 10:
        dt = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
    else:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
    return int(dt.timestamp() * 1000)


def request_klines(
    session: Session,
    *,
    base_url: str,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    timeout: float,
    max_retries: int,
) -> list[list]:
    """Request one page of Binance klines with simple retry logic."""
    url = f"{base_url.rstrip('/')}/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    }
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code in {418, 429}:
                # Rate limit / temporary ban. Respect Retry-After when present.
                wait = float(response.headers.get("Retry-After", min(60, 2**attempt)))
                time.sleep(wait)
                continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and "code" in payload:
                raise RuntimeError(f"Binance API error for {symbol}: {payload}")
            return payload
        except Exception as exc:  # noqa: BLE001 - CLI script should report all errors clearly.
            last_error = exc
            time.sleep(min(30.0, 1.5**attempt))
    raise RuntimeError(f"Failed to download {symbol} after {max_retries} attempts: {last_error}")


def klines_to_frame(rows: list[list], symbol: str) -> pd.DataFrame:
    """Convert Binance kline rows to a typed DataFrame."""
    if not rows:
        return pd.DataFrame(columns=["symbol", *KLINE_COLUMNS, "open_datetime", "close_datetime"])
    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    df.insert(0, "symbol", symbol)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce").astype("int64")
    df["open_datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_datetime"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    # Drop the Binance placeholder column; it is not useful for the experiments.
    df = df.drop(columns=["ignore"])
    return df


def download_symbol(config: DownloadConfig, session: Session, symbol: str) -> Path:
    """Download all klines for one symbol and save them to CSV."""
    out_path = config.out_dir / f"{symbol}_{config.interval}.csv"
    if out_path.exists() and not config.overwrite:
        return out_path

    all_rows: list[list] = []
    cursor = config.start_ms
    # The loop advances by last open_time + 1 ms; Binance returns klines sorted ascending.
    while cursor < config.end_ms:
        rows = request_klines(
            session,
            base_url=config.base_url,
            symbol=symbol,
            interval=config.interval,
            start_ms=cursor,
            end_ms=config.end_ms,
            limit=config.limit,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )
        if not rows:
            break
        all_rows.extend(rows)
        last_open_time = int(rows[-1][0])
        next_cursor = last_open_time + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(config.sleep)

    df = klines_to_frame(all_rows, symbol)
    if not df.empty:
        df = df.drop_duplicates(subset=["symbol", "open_time"]).sort_values("open_time")
        df = df[(df["open_time"] >= config.start_ms) & (df["open_time"] < config.end_ms)]
    df.to_csv(out_path, index=False)
    return out_path


def build_panels(raw_paths: Iterable[Path], processed_dir: Path, interval: str) -> None:
    """Build close and volume panels from per-symbol raw CSV files."""
    close_series = []
    volume_series = []
    for path in raw_paths:
        df = pd.read_csv(path, parse_dates=["open_datetime", "close_datetime"])
        if df.empty:
            continue
        symbol = str(df["symbol"].iloc[0])
        indexed = df.set_index("open_datetime").sort_index()
        close_series.append(indexed["close"].rename(symbol))
        volume_series.append(indexed["volume"].rename(symbol))

    processed_dir.mkdir(parents=True, exist_ok=True)
    if close_series:
        close_panel = pd.concat(close_series, axis=1).sort_index()
        close_panel.to_csv(processed_dir / f"binance_{interval}_close_panel.csv")
    if volume_series:
        volume_panel = pd.concat(volume_series, axis=1).sort_index()
        volume_panel.to_csv(processed_dir / f"binance_{interval}_volume_panel.csv")


def write_manifest(paths: list[Path], config: DownloadConfig) -> None:
    """Write a manifest with basic data-coverage diagnostics."""
    rows = []
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            rows.append({"file": str(path.relative_to(ROOT)), "symbol": path.name.split("_")[0], "rows": 0})
            continue
        rows.append(
            {
                "file": str(path.relative_to(ROOT)),
                "symbol": str(df["symbol"].iloc[0]),
                "rows": int(len(df)),
                "first_open_datetime": str(df["open_datetime"].iloc[0]),
                "last_open_datetime": str(df["open_datetime"].iloc[-1]),
                "interval": config.interval,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(config.out_dir / f"download_manifest_{config.interval}.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download hourly OHLCV data from Binance Spot API.")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="Trading pairs to download.")
    parser.add_argument("--start", default="2021-01-01", help="UTC start date/datetime, e.g. 2021-01-01.")
    parser.add_argument("--end", default="2024-06-30", help="UTC end date/datetime, exclusive.")
    parser.add_argument("--interval", default="1h", help="Binance kline interval, default: 1h.")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "raw" / "binance_hourly"), help="Output directory.")
    parser.add_argument("--processed-dir", default=str(ROOT / "data" / "processed"), help="Panel output directory.")
    parser.add_argument("--base-url", default="https://api.binance.com", help="Binance API base URL.")
    parser.add_argument("--limit", type=int, default=1000, help="Klines per request, max 1000 for Binance Spot.")
    parser.add_argument("--sleep", type=float, default=0.20, help="Sleep seconds between API calls.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=5, help="Maximum retries per request.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing per-symbol CSV files.")
    parser.add_argument("--make-panels", action="store_true", help="Create close and volume panels in data/processed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DownloadConfig(
        symbols=[s.upper() for s in args.symbols],
        start_ms=parse_utc_ms(args.start),
        end_ms=parse_utc_ms(args.end),
        interval=args.interval,
        out_dir=Path(args.out_dir),
        processed_dir=Path(args.processed_dir),
        base_url=args.base_url,
        limit=min(int(args.limit), 1000),
        sleep=float(args.sleep),
        timeout=float(args.timeout),
        max_retries=int(args.max_retries),
        overwrite=bool(args.overwrite),
        make_panels=bool(args.make_panels),
    )
    if config.end_ms <= config.start_ms:
        raise ValueError("--end must be later than --start")
    config.out_dir.mkdir(parents=True, exist_ok=True)

    downloaded_paths: list[Path] = []
    with requests.Session() as session:
        for symbol in tqdm(config.symbols, desc="Downloading Binance klines"):
            try:
                path = download_symbol(config, session, symbol)
                downloaded_paths.append(path)
            except Exception as exc:  # noqa: BLE001 - continue to next symbol but report clearly.
                print(f"[WARN] {symbol}: {exc}")

    write_manifest(downloaded_paths, config)
    if config.make_panels:
        build_panels(downloaded_paths, config.processed_dir, config.interval)

    print(f"Downloaded/checked {len(downloaded_paths)} symbols.")
    print(f"Raw files: {config.out_dir}")
    if config.make_panels:
        print(f"Panels: {config.processed_dir}")


if __name__ == "__main__":
    main()

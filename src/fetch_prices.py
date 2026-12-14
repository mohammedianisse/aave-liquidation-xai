#!/usr/bin/env python3
"""Daily USD prices for the Aave assets -> prices_daily.csv   (columns: date, asset, price_usd)

Source: DefiLlama coins API (free, no key). NOT TESTED from my side (my sandbox cannot reach it):
if it fails it prints the raw response so we can fix the parsing quickly.

  python fetch_prices.py --tokens tokens.csv --start 2023-01-01 --end 2026-11-01 --out prices_daily.csv
"""
import argparse, sys, time
import pandas as pd, requests

API = "https://coins.llama.fi/chart/{coin}"


def fetch_one(addr, start_ts, span, session):
    r = session.get(API.format(coin=f"ethereum:{addr}"), params={"start": start_ts, "span": span, "period": "1d"}, timeout=60)
    r.raise_for_status(); js = r.json()
    try:
        return [(pd.to_datetime(p["timestamp"], unit="s").normalize(), p["price"]) for p in js["coins"][f"ethereum:{addr}"]["prices"]]
    except Exception:
        print(f"unexpected response for {addr}: {str(js)[:400]}", file=sys.stderr); return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True); ap.add_argument("--start", default="2023-01-01"); ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="prices_daily.csv"); ap.add_argument("--chunk-days", type=int, default=90)
    a = ap.parse_args()
    toks = pd.read_csv(a.tokens); s = requests.Session(); rows = []
    days = pd.date_range(a.start, a.end, freq=f"{a.chunk_days}D")
    for addr, sym in zip(toks.asset.str.lower(), toks.symbol):
        got = 0
        for d0 in days:
            for attempt in range(3):
                try:
                    pts = fetch_one(addr, int(d0.timestamp()), a.chunk_days, s); break
                except Exception as e:
                    print(f"  retry {addr} {d0.date()}: {e}", file=sys.stderr); time.sleep(2 * (attempt + 1)); pts = []
            rows += [(d, addr, p) for d, p in pts]; got += len(pts); time.sleep(0.3)
        print(f"{sym:<8} {addr}  {got} daily prices")
    df = pd.DataFrame(rows, columns=["date", "asset", "price_usd"]).drop_duplicates(["date", "asset"]).sort_values(["asset", "date"])
    df.to_csv(a.out, index=False); print(f"saved {len(df)} rows to {a.out}")
    miss = set(toks.asset.str.lower()) - set(df.asset)
    if miss: print("NO PRICES for:", ", ".join(sorted(miss)), "(add them by hand or via CoinGecko)")


if __name__ == "__main__":
    main()

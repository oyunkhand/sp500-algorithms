"""Downloads the public data and builds the daily panel of S&P 500 members, including companies that later failed or left the index."""
import pickle, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from . import fundamentals


def load(cache="data", start="2003-01-02"):
    """Returns a dict of DataFrames, days x companies: ret, member, dollar_volume, the company accounts of fundamentals.FIELDS, and etf (days x ETFs)."""
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/Johnbrick123/sp500-data/releases/download/data/"
    for f in ("prices.parquet", "membership_intervals.parquet"):
        if not (cache / f).exists():
            print("downloading", f, flush=True); urllib.request.urlretrieve(url + f, cache / (f + ".part")); (cache / (f + ".part")).rename(cache / f)
    if not (cache / "panel.pkl").exists():
        m = pd.read_parquet(cache / "membership_intervals.parquet"); m["end"] = m["end"].fillna(pd.Timestamp("2100-01-01")); m = m[m.end > start]
        names = sorted(m.ticker.unique()); sect = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "TLT", "GLD"]
        px = pd.read_parquet(cache / "prices.parquet", columns=["date", "ticker", "close", "volume", "adj_close", "stock_splits"], filters=[("date", ">=", pd.Timestamp(start)), ("ticker", "in", names + sect)])
        P = px.pivot(index="date", columns="ticker", values="adj_close"); days = P["SPY"].dropna().index; P = P.loc[days]
        dv = px.assign(v=px.close * px.volume).pivot(index="date", columns="ticker", values="v").reindex(days); dv = dv.where(dv > 0)
        ret = P.pct_change(fill_method=None); have = [c for c in names if c in P.columns]
        mem = pd.DataFrame(False, index=days, columns=have)
        for t, a, b in zip(m.ticker, m.start, m.end):
            if t in mem.columns: mem.loc[(days >= a) & (days < b), t] = True
        mem &= P[have].notna()
        etf = ret[[c for c in sect if c in ret.columns]]
        full = dict(ret=ret[have].astype("float32"), member=mem, dollar_volume=dv.reindex(columns=have).astype("float32"), etf=etf)
        sp = {}
        for d, t, r in px.loc[(px.stock_splits > 0) & (px.stock_splits != 1), ["date", "ticker", "stock_splits"]].itertuples(index=False): sp.setdefault(t, []).append((int(days.searchsorted(d)), float(r)))
        sp = {t: [x for x in v if x[0] < len(days)] for t, v in sp.items()}
        close = px.pivot(index="date", columns="ticker", values="close").reindex(index=days, columns=have); X = fundamentals.panels(cache, days, have, close, sp, full["dollar_volume"]); full.update(X)
        fundamentals.coverage(X, mem).round(3).to_csv(cache / "accounts.csv")
        with open(cache / "panel.pkl", "wb") as f: pickle.dump(full, f)
    with open(cache / "panel.pkl", "rb") as f: d = pickle.load(f)
    d["member"] = d["member"].fillna(False).astype(bool); return d

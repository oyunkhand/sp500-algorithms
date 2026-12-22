"""Company accounts as they were first filed with the SEC, turned into daily panels without look-ahead.
Source: github.com/loosygoosie/sec-dataset, derived from the SEC's companyfacts files. cik_map.csv links each price label to its SEC numbers, predecessors included."""
import concurrent.futures as cf, json, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

URL = "https://raw.githubusercontent.com/loosygoosie/sec-dataset/main/data/companies/{}.json"
FLOWS = ["net_income", "operating_cash_flow", "capex", "revenue", "operating_income", "total_assets", "total_debt", "buybacks", "dividends_paid"]
FIELDS = FLOWS + ["shares", "market_cap"]
START, STALE = "2010-07-01", 460        # accounts cover few companies before START; a filing expires after STALE days


def download(cache):
    cache = Path(cache) / "sec"; cache.mkdir(parents=True, exist_ok=True); m = mapping(); todo = [c for c in sorted(set(m.cik)) if not (cache / f"{c}.json").exists()]
    def get(c):
        for k in range(4):
            try:
                b = urllib.request.urlopen(URL.format(c), timeout=60).read(); json.loads(b); (cache / f"{c}.json").write_bytes(b); return None
            except Exception as e: err = e; time.sleep(1 + 2 * k)
        return f"{c}: {err}"
    if todo: print(f"downloading the filings of {len(todo)} companies", flush=True)
    with cf.ThreadPoolExecutor(8) as p: bad = [x for x in p.map(get, todo) if x]
    if bad: raise RuntimeError(f"{len(bad)} company files could not be downloaded, run again. First: {bad[0]}")
    return cache


def mapping(): return pd.read_csv(Path(__file__).with_name("cik_map.csv"), dtype=str)


def events(rows, item):
    """First-filed values of one item as (filed, period_end, value). A filing about an older year never replaces a newer year."""
    key = {"shares": "shares_diluted"}.get(item, item); out = []
    for r in rows:
        v, f, p = r.get(key + "_as_filed"), r.get(key + "_as_filed_filed"), r.get("period_end")
        if v is None and item == "net_income" and None not in (r.get("pretax_income_as_filed"), r.get("income_tax_as_filed")): v, f = r["pretax_income_as_filed"] - r["income_tax_as_filed"], r.get("income_tax_as_filed_filed")
        if v is None and item in ("buybacks", "dividends_paid") and r.get("operating_cash_flow_as_filed") is not None: v, f = 0.0, r.get("operating_cash_flow_as_filed_filed")
        if v is None or not f or not p or not 0 <= (pd.Timestamp(f) - pd.Timestamp(p)).days <= 400: continue
        out.append((pd.Timestamp(f), pd.Timestamp(p), float(v)))
    keep, newest = [], pd.Timestamp(0)
    for f, p, v in sorted(out):
        if p > newest: keep.append((f, p, v)); newest = p
    return keep


def daily(ev, days):
    """Each value counts from the first trading day after its filing date."""
    y = np.full(len(days), np.nan)
    for f, _, v in ev:
        a, b = days.searchsorted(f, side="right"), days.searchsorted(f + pd.Timedelta(days=STALE), side="right"); y[a:b] = v
        if a < len(days): y[b:] = np.nan
    return y


def market_cap(ev, days, close, splits, dv):
    """Close times first-filed diluted shares. The price files are split-adjusted, so later splits are undone and splits since the filing are applied."""
    y = np.full(len(days), np.nan); c = pd.Series(close, days).ffill(limit=5).values; med = pd.Series(dv, days).rolling(60, min_periods=20).median().ffill(limit=60).values
    S = [(i, s) for i, s in splits if i > 0]; undo = np.ones(len(days))
    for i, s in S:
        jump = c[i] / c[i - 1] if c[i - 1] > 0 else np.nan
        if np.isfinite(jump) and abs(np.log(jump)) < abs(np.log(jump * s)): undo[:i] *= s          # price does not jump at the split: adjusted
    for f, _, sh in ev:
        a, b = days.searchsorted(f, side="right"), days.searchsorted(f + pd.Timedelta(days=STALE), side="right")
        if a >= len(days): continue
        k = np.ones(len(days))
        for i, s in S:
            if i >= a and (s >= 1.4 or s <= 0.75): k[i:] *= s                                         # small ratios are spin-offs, not splits
        cap = c * undo * k * sh; t = med[a] / cap[a] if cap[a] > 0 else np.nan
        y[a:] = np.nan
        if sh > 0 and not (np.isfinite(t) and not 2e-4 < t < 0.2): y[a:b] = cap[a:b]                   # shares filed in the wrong unit give impossible turnover
    return y


def panels(cache, days, names, close, splits, dv):
    """dict of days x companies frames. close and dv are frames, splits is {label: [(row, ratio), ...]}."""
    folder = download(cache); chain = mapping().groupby("label").cik.apply(list); X = {f: np.full((len(days), len(names)), np.nan, "float32") for f in FIELDS}
    for j, t in enumerate(names):
        if t not in chain: continue
        rows = [r for c in chain[t] for r in json.loads((folder / f"{c}.json").read_text())["annual"]]
        for f in FLOWS + ["shares"]: X[f][:, j] = daily(events(rows, f), days)
        X["market_cap"][:, j] = market_cap(events(rows, "shares"), days, close[t].values, splits.get(t, []), dv[t].values)
    return {f: pd.DataFrame(x, index=days, columns=names) for f, x in X.items()}


def coverage(X, member):
    """Share of company-days in the index with accounts, by year, for companies still in the index and for those that have left."""
    left = ~member.iloc[-1]; have = X["net_income"].notna() & member; y = member.index.year
    return pd.DataFrame({"all": have.groupby(y).sum().sum(axis=1) / member.groupby(y).sum().sum(axis=1), "left_index": have.loc[:, left].groupby(y).sum().sum(axis=1) / member.loc[:, left].groupby(y).sum().sum(axis=1),
                         "market_cap": (X["market_cap"].notna() & member).groupby(y).sum().sum(axis=1) / member.groupby(y).sum().sum(axis=1)})

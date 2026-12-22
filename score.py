"""Scores algorithm files in every period.   python score.py algorithms/minimum_variance.py [more files] [--audit]"""
import argparse, runpy
import pandas as pd
from backtest import data, engine as E

PERIODS = {"design 2010-2018": ("2010-07-01", "2018-12-31"), "validation 2019-2022": ("2019-01-01", "2022-12-31"), "final 2023 on": ("2023-01-01", None), "all": ("2010-07-01", None)}

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--audit", action="store_true", help="recompute past weights without later data and stop at any difference"); a = p.parse_args()
    d = data.load(); X = E.passive(d); idx = d["ret"].index; pd.set_option("display.width", 200)
    for f in a.files:
        m = runpy.run_path(f); w, r, _ = E.run(m, d)
        if a.audit: E.audit(m["weights"], m["PARAMS"], d, w, 0)
        rows = {k: E.metrics(r[(s := idx.slice_indexer(x, y))], X[s]) | {"spy_sharpe": E.sharpe(X[s][:, 0])} for k, (x, y) in PERIODS.items()}
        print(f"\n{f}" + ("   look-ahead audit passed" if a.audit else "")); print(pd.DataFrame(rows).T.round(3).to_string())

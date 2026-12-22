"""How good does the best of these algorithms look in markets where nothing can be predicted?
python placebo.py algorithms/minimum_variance.py algorithms/lasso.py --worlds 20"""
import argparse, runpy
import numpy as np, pandas as pd
from backtest import data, engine as E

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--worlds", type=int, default=20); a = p.parse_args()
    d = {k: v.loc[:"2022-12-31"] for k, v in data.load().items()}; s = d["ret"].index.slice_indexer("2010-07-01", "2018-12-31"); M = {f: runpy.run_path(f) for f in a.files}
    score = lambda q: {f: E.alpha(E.run(m, q)[1][s], E.passive(q)[s])[1] for f, m in M.items()}
    real = score(d); print("real data, best alpha t:", round(max(real.values()), 2), max(real, key=real.get)); best = []
    for k in range(a.worlds): x = score(E.placebo(d, k)); best.append(max(x.values())); print(f"placebo market {k}: best alpha t {best[-1]:.2f}  {max(x, key=x.get)}", flush=True)
    print(f"placebo mean {np.mean(best):.2f}, 95% bar {np.quantile(best, 0.95):.2f}")

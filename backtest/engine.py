"""Backtest engine: house rules, trading costs, scoring, look-ahead audit and placebo markets.

Contract of an algorithm file: PARAMS = {name: number} and weights(d, p), which returns a DataFrame of target weights,
days x assets, where row t uses data up to the close of day t."""
import math
import numpy as np, pandas as pd

COST, BORROW = 5e-4, 0.005 / 252         # per dollar traded; per day on shorts


def tidy(w, d):
    """Applies the house rules: known assets, index members only, gross exposure up to 2, net exposure from -1 to 1."""
    if not isinstance(w, pd.DataFrame) or not w.index.equals(d["ret"].index): raise ValueError("weights() must return a DataFrame with the same daily index as the data")
    unknown = set(w.columns) - set(d["ret"].columns) - set(d["etf"].columns)
    if unknown: raise ValueError(f"unknown assets {sorted(unknown)[:5]}")
    w = w.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0); s = [c for c in w.columns if c in d["member"].columns]
    if s: w[s] = w[s].where(d["member"][s], 0.0)
    e = [c for c in w.columns if c in d["etf"].columns]
    if e: w[e] = w[e].where(d["etf"][e].notna(), 0.0)
    k = pd.concat([w.abs().sum(axis=1) / 2, w.sum(axis=1).abs()], axis=1).max(axis=1).clip(lower=1.0); return w.div(k, axis=0)


def backtest(w, d):
    """Signal at close t, trade at close t+1, first return on day t+2."""
    R = pd.concat([d["ret"][[c for c in w.columns if c in d["ret"].columns]], d["etf"][[c for c in w.columns if c in d["etf"].columns]]], axis=1)[w.columns].fillna(0.0).values.astype(float)
    H = np.vstack([np.zeros((2, w.shape[1])), w.values[:-2]]); turn = np.abs(np.diff(H, axis=0, prepend=np.zeros((1, H.shape[1])))).sum(1)
    return (H * R).sum(1) - COST * turn - BORROW * np.clip(-H, 0, None).sum(1), turn, H.sum(1)


def ols_hac(y, X, lags=10):
    """OLS with an intercept and Newey-West errors. Returns dict(beta, t, r2); index 0 is the intercept."""
    y = np.asarray(y, float); X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    A = np.column_stack([np.ones(len(y)), X]); s = A.std(0); s[0] = 1; B = A / s; inv = np.linalg.inv(B.T @ B); b = inv @ B.T @ y; e = y - B @ b; u = B * e[:, None]
    S = u.T @ u
    for l in range(1, lags + 1): G = u[l:].T @ u[:-l]; S += (1 - l / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(inv @ S @ inv))
    return dict(beta=b / s, t=b / se, r2=float(1 - e @ e / ((y - y.mean()) @ (y - y.mean()))))


def passive(d): return d["etf"][["SPY", "TLT", "GLD"]].fillna(0.0).values.astype(float)     # what buy-and-hold already offers


def alpha(r, X): f = ols_hac(r, X, 10); return float(f["beta"][0] * 252), float(f["t"][0])


def sharpe(r): return float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0


def audit(weights, p, d, full, start):
    """Recomputes past days without later data. Any difference means the algorithm looked ahead."""
    n = len(full); rng = np.random.default_rng(0)
    for c in sorted(rng.integers(max(start, int(n * 0.4)), n - 5, 3)):
        w = tidy(weights({k: v.iloc[:c + 1].copy() for k, v in d.items()}, dict(p)), {k: v.iloc[:c + 1] for k, v in d.items()}).iloc[-1]; a = full.iloc[c]
        if float((w.reindex(a.index).fillna(0) - a).abs().max()) > 1e-4: raise ValueError(f"LOOK-AHEAD: the weights of {full.index[c].date()} change when later data are removed")


def placebo(d, seed):
    """A world with the same volatility, correlations, accounts and buy-and-hold returns, in which nothing predicts returns:
    each day's surprises, of the market and of every stock together, keep or flip their sign at random."""
    rng = np.random.default_rng(seed); s = rng.choice([-1.0, 1.0], len(d["ret"])); E = d["etf"].astype(float); mu = E.mean(); new = mu + (E - mu).mul(s, axis=0); m = E["SPY"].fillna(0.0).values
    R = d["ret"].values.astype(float); ok = np.isfinite(R); X = np.where(ok, R, 0.0); c = m - m.mean(); b = (X * c[:, None]).sum(0) / np.maximum((ok * (c ** 2)[:, None]).sum(0), 1e-12)
    P = np.outer(new["SPY"].fillna(0.0).values, b) + s[:, None] * (X - np.outer(m, b)); P = np.where(ok, np.clip(P, -0.9, None), np.nan); q = dict(d); q["etf"] = new; q["ret"] = pd.DataFrame(P, d["ret"].index, d["ret"].columns).astype("float32")
    if "market_cap" in d: q["market_cap"] = (d["market_cap"] * np.exp(np.cumsum(np.log1p(np.where(ok, P, 0.0)) - np.log1p(np.where(ok, np.clip(R, -0.9, None), 0.0)), axis=0))).astype("float32")
    return q


def run(module, d):
    """Weights under the house rules, daily returns after costs and turnover of one algorithm."""
    w = tidy(module["weights"]({k: v.copy() for k, v in d.items()}, dict(module["PARAMS"])), d); r, turn, _ = backtest(w, d); return w, r, turn


def metrics(r, X):
    v = np.cumprod(1 + r); a, t = alpha(r, X)
    return dict(annual_return=float(r.mean() * 252), volatility=float(r.std() * 252 ** 0.5), sharpe=sharpe(r), max_drawdown=float((v / np.maximum.accumulate(np.r_[1.0, v])[1:] - 1).min()), alpha=a, alpha_t=t)

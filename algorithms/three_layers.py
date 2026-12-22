"""Three layers: accounts choose the companies, correlation spreads the weights, average stock variance sets the size.
Same contract as the lab: PARAMS and weights(d, p). Research code, not investment advice."""
import numpy as np, pandas as pd
PARAMS = {"frac": 0.2, "every": 21, "lag": 252, "max_assets": 5.0}
USE_CORRELATION, USE_VARIANCE, RAW_CORRELATION = True, True, False


def score(d, p):
    n = int(p["lag"]); k = lambda x: x.where(d["member"]).rank(axis=1, pct=True); ret = np.log1p(d["ret"]).rolling(n, min_periods=int(n * 0.9)).sum()
    issue = -(np.log(d["market_cap"] / d["market_cap"].shift(n)) - ret)
    cash = ((d["operating_cash_flow"] - d["capex"]) / d["market_cap"]).where(d["total_assets"] < p["max_assets"] * d["market_cap"])
    s = ((k(issue) + k(cash)) / 2).where(d["member"]).replace([np.inf, -np.inf], np.nan); s[s.count(axis=1) < 100] = np.nan; return s


def spread_out(R, m):
    """Weight of each stock = 1 / (sum of its positive correlations with the others in the same leg), after removing the market."""
    ok = np.isfinite(R).mean(0) > 0.9; X = np.nan_to_num(R)
    if not RAW_CORRELATION: b = X.T @ (m - m.mean()) / ((m - m.mean()) ** 2).sum(); X = X - np.outer(m, b)
    X = X - X.mean(0); sd = X.std(0); sd[sd == 0] = np.inf; Z = X / sd; C = np.clip(Z.T @ Z / len(Z), 0, 1); np.fill_diagonal(C, 1.0)
    w = 1 / C.sum(1); w[~ok] = np.median(w[ok]) if ok.any() else 1.0; return w / w.sum()


def weights(d, p):
    s = score(d, p); r = s.rank(axis=1, pct=True).values; R = d["ret"].values.astype(float); m = d["etf"]["SPY"].fillna(0).values.astype(float); W = np.zeros(R.shape); n, last = int(p["lag"]), np.zeros(R.shape[1])
    for t in range(len(R)):
        if t % int(p["every"]) == 0:
            last = np.zeros(R.shape[1])
            for sign, leg in ((1, r[t] > 1 - p["frac"]), (-1, r[t] <= p["frac"])):
                j = np.flatnonzero(leg)
                if len(j) and t >= n: last[j] = sign * (spread_out(R[t - n + 1:t + 1][:, j], m[t - n + 1:t + 1]) if USE_CORRELATION else np.full(len(j), 1 / len(j)))
        W[t] = last
    w = pd.DataFrame(W, d["ret"].index, d["ret"].columns)
    if USE_VARIANCE:
        v = np.sqrt((d["ret"].where(d["member"]) ** 2).mean(axis=1).rolling(21).mean()); size = (v.rolling(756, min_periods=252).median() / v).clip(upper=1.0)
        size = size.where(np.arange(len(size)) % 5 == 0).ffill().fillna(1.0); w = w.mul(size, axis=0)
    return w

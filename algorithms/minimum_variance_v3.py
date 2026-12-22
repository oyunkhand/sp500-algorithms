"""minimum_variance++. Minimum-variance portfolio among companies that are above the median on the mean of two ranks, free cash flow yield and low share issuance, hedged with SPY.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings
from sklearn.covariance import LedoitWolf
warnings.filterwarnings("ignore")
PARAMS = {"every": 21, "window": 252, "cap": 0.02}

def weights(d, p):
    X = d["ret"].astype(float).values; M = d["member"].values; m = d["etf"]["SPY"].fillna(0).astype(float).values; n = int(p["window"]); W = np.zeros((len(X), X.shape[1] + 1)); last = np.zeros(X.shape[1] + 1)
    k = lambda x: x.where(d["member"]).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True); grow = np.log1p(d["ret"].astype(float)).rolling(252, min_periods=226).sum() - np.log(d["market_cap"] / d["market_cap"].shift(252)); Q = k(k((d["operating_cash_flow"] - d["capex"]) / d["market_cap"]) + k(grow)).fillna(0).values
    for t in range(len(X)):
        if t % int(p["every"]) == 0 and t >= n:
            Z = X[t - n + 1:t + 1]; j = np.flatnonzero(M[t] & (np.isfinite(Z).mean(0) > 0.95) & (Q[t] > 0.5)); Z = np.nan_to_num(Z[:, j])
            if len(j) < 100: continue
            C = LedoitWolf().fit(Z).covariance_; w = np.full(len(j), 1 / len(j)); step = 1 / np.linalg.eigvalsh(C)[-1]
            for _ in range(200): w = np.clip(w - step * (C @ w - w @ C @ w), 0, p["cap"]); w /= w.sum()
            q = m[t - n + 1:t + 1]; b = (Z @ w) @ (q - q.mean()) / ((q - q.mean()) ** 2).sum(); last = np.zeros(X.shape[1] + 1); last[j] = w; last[-1] = -min(max(b, 0), 1)
        W[t] = last
    return pd.DataFrame(W, d["ret"].index, list(d["ret"].columns) + ["SPY"])

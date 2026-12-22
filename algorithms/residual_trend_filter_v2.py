"""residual_trend_filter+. The drift filter with a slower gain and ranks inside volatility groups.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 21, "gain": 0.005}

def book(S, T, d, frac):
    M = d["member"].values[T]; S = np.where(M & np.isfinite(S), S, np.nan); W = np.zeros(S.shape)
    for k in range(len(T)):
        j = np.flatnonzero(np.isfinite(S[k]))
        if len(j) < 100: continue
        o = j[np.argsort(S[k, j], kind="stable")]; n = max(int(len(j) * frac), 1); W[k, o[-n:]] = 1 / n; W[k, o[:n]] = -1 / n
    w = np.zeros(d["ret"].shape); row = np.searchsorted(T, np.arange(len(w)), side="right") - 1; w = W[row]
    return pd.DataFrame(w, d["ret"].index, d["ret"].columns)

def weights(d, p):
    r = np.log1p(d["ret"].astype(float)); L = r.fillna(0).cumsum().values; M = d["member"].values; T = np.arange(0, len(L), int(p["every"])); S = np.full((len(T), L.shape[1]), np.nan)
    X = d["ret"].astype(float); m = d["etf"]["SPY"].fillna(0).astype(float); b = X.rolling(252, min_periods=200).cov(m).div(m.rolling(252).var(), axis=0).shift(1); E = (X - b.mul(m, axis=0)).values; v = np.full(E.shape[1], np.nan); x = np.zeros(E.shape[1]); n = np.zeros(E.shape[1]); g = p["gain"]
    sd = pd.DataFrame(E).rolling(126, min_periods=100).std().values; k = 0
    for t in range(len(E)):
        e = E[t]; ok = np.isfinite(e) & np.isfinite(sd[t]) & (np.nan_to_num(sd[t]) > 0); z = np.where(ok, np.clip(np.where(ok, e, 0) / np.where(ok, sd[t], 1), -4, 4), 0); x = np.where(ok, x + g * (z - x), x); n = n + ok
        if t % int(p["every"]) == 0: S[k] = np.where(ok & (n > 126), x, np.nan); k += 1
    vol = d["ret"].astype(float).rolling(252, min_periods=200).std().where(d["member"]).rank(axis=1, pct=True).values[T]; g = np.ceil(np.nan_to_num(vol, nan=0.5) * 5)
    for q in range(1, 6): i = np.where(g == q, S, np.nan); i = pd.DataFrame(i).rank(axis=1, pct=True).values; S = np.where(g == q, i, S)
    return book(S, T, d, p["frac"])

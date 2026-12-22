"""market_regimes. A three-state Gaussian mixture on market volatility and trend. In each state it follows one-month momentum or one-month reversal, whichever paid in the same state in the past.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings
from sklearn.mixture import GaussianMixture
warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 21, "states": 3}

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
    e = d["etf"]["SPY"].fillna(0).astype(float); Z = np.c_[np.log(e.rolling(21).std().values + 1e-6), e.rolling(126).sum().values][T]; h = int(p["every"]); past_ret = np.full(S.shape, np.nan); past_ret[2:] = L[T[2:]] - L[T[2:] - 21]
    rk = pd.DataFrame(np.where(M[T], past_ret, np.nan)).rank(axis=1, pct=True).values - 0.5; pay = np.full(len(T), np.nan)
    for k in range(len(T)):
        if T[k] + 1 + h < len(L): f = np.where(M[T[k]], L[T[k] + 1 + h] - L[T[k] + 1], np.nan); f = f - np.nanmean(f) if M[T[k]].any() else f; pay[k] = np.nansum(np.nan_to_num(rk[k]) * np.nan_to_num(f))
    for k in range(36, len(T)):
        if (k - 36) % 12 == 0: mu, sd = Z[7:k].mean(0), Z[7:k].std(0); g = GaussianMixture(int(p["states"]), random_state=0, reg_covar=1e-2).fit((Z[7:k] - mu) / sd)
        s = g.predict((Z[7:k + 1] - mu) / sd); ok = np.array([T[m] + 1 + h <= T[k] for m in range(7, k + 1)]); same = (s == s[-1]) & ok; S[k] = rk[k] * (np.sign(np.nanmean(pay[7:k + 1][same])) if same.sum() >= 5 else 0) + 0.0
        if not np.any(np.nan_to_num(S[k])): S[k] = np.nan
    return book(S, T, d, p["frac"])

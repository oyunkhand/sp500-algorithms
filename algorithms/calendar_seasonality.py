"""calendar_seasonality. Ranks stocks by their average return in the same calendar month of the past five years.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 21, "years": 5}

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
    for k, t in enumerate(T):
        a = [t + 2 - 252 * y for y in range(1, int(p["years"]) + 1)]
        if min(a) < 0: continue
        S[k] = sum(L[i + 20] - L[i - 1] if i > 0 else L[i + 20] for i in a)
    return book(S, T, d, p["frac"])

"""cluster_momentum. Groups stocks into 20 clusters by the correlation of their returns, then buys stocks of the clusters with the best past 6 months and shorts those of the worst.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings
from sklearn.cluster import KMeans
warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 21, "clusters": 20, "past": 126}

def book(S, T, d, frac):
    M = d["member"].values[T]; S = np.where(M & np.isfinite(S), S, np.nan); W = np.zeros(S.shape)
    for k in range(len(T)):
        j = np.flatnonzero(np.isfinite(S[k]))
        if len(j) < 100: continue
        o = j[np.argsort(S[k, j], kind="stable")]; n = max(int(len(j) * frac), 1); W[k, o[-n:]] = 1 / n; W[k, o[:n]] = -1 / n
    w = np.zeros(d["ret"].shape); row = np.searchsorted(T, np.arange(len(w)), side="right") - 1; w = W[row]
    return pd.DataFrame(w, d["ret"].index, d["ret"].columns)

def weights(d, p):
    r = np.log1p(d["ret"].astype(float)); L = r.fillna(0).cumsum().values; M = d["member"].values; T = np.arange(0, len(L), int(p["every"])); S = np.full((len(T), L.shape[1]), np.nan); lab = None
    X = d["ret"].astype(float).values; m = d["etf"]["SPY"].fillna(0).values
    for k, t in enumerate(T):
        if t < 252: continue
        if k % 6 == 0 or lab is None:
            Z = X[t - 251:t + 1]; j = np.flatnonzero(M[t] & (np.isfinite(Z).mean(0) > 0.95)); Z = np.nan_to_num(Z[:, j]); q = m[t - 251:t + 1]; Z = Z - np.outer(q, Z.T @ q / (q @ q)); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); g = KMeans(int(p["clusters"]), n_init=2, random_state=0).fit_predict(Z.T); lab = np.full(L.shape[1], -1); lab[j] = g
        mom = L[t] - L[t - int(p["past"])]
        for c in range(int(p["clusters"])):
            i = np.flatnonzero((lab == c) & M[t])
            if len(i): S[k, i] = mom[i].mean() + 1e-6 * mom[i]
    return book(S, T, d, p["frac"])

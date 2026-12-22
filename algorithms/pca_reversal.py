"""pca_reversal. Statistical arbitrage: removes 10 principal components from the past year's returns and bets against each stock's 5-day residual move. Traded weekly.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 5, "factors": 10, "window": 252, "move": 5}

def book(S, T, d, frac):
    M = d["member"].values[T]; S = np.where(M & np.isfinite(S), S, np.nan); W = np.zeros(S.shape)
    for k in range(len(T)):
        j = np.flatnonzero(np.isfinite(S[k]))
        if len(j) < 100: continue
        o = j[np.argsort(S[k, j], kind="stable")]; n = max(int(len(j) * frac), 1); W[k, o[-n:]] = 1 / n; W[k, o[:n]] = -1 / n
    w = np.zeros(d["ret"].shape); row = np.searchsorted(T, np.arange(len(w)), side="right") - 1; w = W[row]
    return pd.DataFrame(w, d["ret"].index, d["ret"].columns)

def weights(d, p):
    M = d["member"].values; X = d["ret"].astype(float).values; T = np.arange(0, len(X), int(p["every"])); S = np.full((len(T), X.shape[1]), np.nan); n = int(p["window"])
    for k, t in enumerate(T):
        if t < n: continue
        Z = X[t - n + 1:t + 1]; j = np.flatnonzero(M[t] & (np.isfinite(Z).mean(0) > 0.95)); Z = np.nan_to_num(Z[:, j]); sd = Z.std(0) + 1e-9; Q = (Z - Z.mean(0)) / sd
        lam, U = np.linalg.eigh(Q @ Q.T); U = U[:, -int(p["factors"]):]; E = Q - U @ (U.T @ Q); S[k, j] = -E[-int(p["move"]):].sum(0) / (E.std(0) + 1e-9)
    return book(S, T, d, p["frac"])

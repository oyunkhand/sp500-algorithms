"""blend 27. Three quarters or so in the minimum-variance book of cash-rich companies, the rest in the latent-factor book: the mean of the risk-balanced blend and the minimum-variance book.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings
from sklearn.covariance import LedoitWolf
warnings.filterwarnings("ignore")

def first(d, p):
    X = d["ret"].astype(float).values; M = d["member"].values; m = d["etf"]["SPY"].fillna(0).astype(float).values; n = int(p["window"]); W = np.zeros((len(X), X.shape[1] + 1)); last = np.zeros(X.shape[1] + 1)
    Q = ((d["operating_cash_flow"] - d["capex"]) / d["market_cap"]).where(d["member"]).rank(axis=1, pct=True).fillna(0).values
    for t in range(len(X)):
        if t % int(p["every"]) == 0 and t >= n:
            Z = X[t - n + 1:t + 1]; j = np.flatnonzero(M[t] & (np.isfinite(Z).mean(0) > 0.95) & (Q[t] > 0.5)); Z = np.nan_to_num(Z[:, j])
            if len(j) < 100: continue
            C = LedoitWolf().fit(Z).covariance_; w = np.full(len(j), 1 / len(j)); step = 1 / np.linalg.eigvalsh(C)[-1]
            for _ in range(200): w = np.clip(w - step * (C @ w - w @ C @ w), 0, 0.02); w /= w.sum()
            q = m[t - n + 1:t + 1]; b = (Z @ w) @ (q - q.mean()) / ((q - q.mean()) ** 2).sum(); last = np.zeros(X.shape[1] + 1); last[j] = w; last[-1] = -min(max(b, 0), 1)
        W[t] = last
    return pd.DataFrame(W, d["ret"].index, list(d["ret"].columns) + ["SPY"])

import numpy as np, pandas as pd, warnings
from sklearn.cross_decomposition import PLSRegression
warnings.filterwarnings("ignore")

def book(S, T, d, frac):
    M = d["member"].values[T]; S = np.where(M & np.isfinite(S), S, np.nan); W = np.zeros(S.shape)
    for k in range(len(T)):
        j = np.flatnonzero(np.isfinite(S[k]))
        if len(j) < 100: continue
        o = j[np.argsort(S[k, j], kind="stable")]; n = max(int(len(j) * frac), 1); W[k, o[-n:]] = 1 / n; W[k, o[:n]] = -1 / n
    w = np.zeros(d["ret"].shape); row = np.searchsorted(T, np.arange(len(w)), side="right") - 1; w = W[row]
    return pd.DataFrame(w, d["ret"].index, d["ret"].columns)

def features(d, T):
    r = np.log1p(d["ret"].astype(float)); L = r.fillna(0).cumsum().values; M = d["member"].values[T]; R = d["ret"].astype(float)
    def past(a, b):
        x = np.full((len(T), L.shape[1]), np.nan); ok = T >= a; x[ok] = L[T[ok] - b] - L[T[ok] - a]; return x
    g = lambda k: d[k].values.astype(float); at = lambda x: x[T]; old = lambda x: np.where((T >= 252)[:, None], x[np.maximum(T - 252, 0)], np.nan)
    cap, ta, ocf, ni = g("market_cap"), g("total_assets"), g("operating_cash_flow"), g("net_income"); X = [past(252, 21), past(126, 21), past(21, 0), past(5, 0), past(1260, 252)]
    X += [at(R.rolling(n, min_periods=int(n * 0.8)).std().values) for n in (21, 252)] + [at(R.rolling(21, min_periods=15).max().values), at(np.log(d["dollar_volume"].astype(float)).rolling(63, min_periods=30).mean().values)]
    X += [at((ocf - g("capex")) / cap), at(ni / cap), at((g("buybacks") + g("dividends_paid")) / cap), at(g("operating_income") / ta), at((ocf - ni) / ta), at(ta) / old(ta), at(np.log(cap)) - old(np.log(cap)) - past(252, 0), at(np.log(cap)), at(g("capex") / ta), at(g("revenue") / cap)]
    F = np.stack([pd.DataFrame(np.where(M & np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).values - 0.5 for x in X], 2); return np.nan_to_num(F), M

def target(d, T, M, hold):
    L = np.log1p(d["ret"].astype(float)).fillna(0).cumsum().values; Y = np.full(M.shape, np.nan); done = T + 1 + hold < len(L)
    Y[done] = L[T[done] + 1 + hold] - L[T[done] + 1]; return pd.DataFrame(np.where(M, Y, np.nan)).rank(axis=1, pct=True).values - 0.5

def walk(d, p, fit, months=120, cap_rows=60000):
    hold = int(p["horizon"]); T = np.arange(0, len(d["ret"]), int(p["every"])); F, M = features(d, T); F = F[:, :, 9:]; M = M & (np.abs(F).sum(2) > 0); Y = target(d, T, M, hold); S = np.full(M.shape, np.nan); model = None
    for k in range(len(T)):
        if k >= 36 and (k - 36) % 12 == 0:
            past = [m for m in range(max(14, k - months), k) if T[m] + 1 + hold <= T[k]]; ok = M[past] & np.isfinite(Y[past]); X, y = F[past][ok], Y[past][ok]
            if len(y) > cap_rows: j = np.sort(np.random.default_rng(k).choice(len(y), cap_rows, replace=False)); X, y = X[j], y[j]
            if len(y) > 5000: model = fit(X, y)
        if model is not None and M[k].any(): S[k, M[k]] = model(F[k][M[k]])
    S = np.nanmean(np.stack([S, np.r_[S[:1] * np.nan, S[:-1]], np.r_[S[:2] * np.nan, S[:-2]]]), 0); return np.where(M, S, np.nan), T

def second(d, p):
    def fit(X, y): m = PLSRegression(int(p["factors"])).fit(X, y); return lambda x: m.predict(x).ravel()
    S, T = walk(d, p, fit)
    return book(S, T, d, p["frac"])

PARAMS = {"frac": 0.2, "every": 21, "horizon": 63, "factors": 3, "window": 252}

def balanced(d, p):
    a, b = first(d, p), second(d, p); r = d["ret"].fillna(0).astype(float); r["SPY"] = d["etf"]["SPY"].fillna(0); vol = lambda w: (w.shift(2) * r[list(w.columns)]).sum(axis=1).rolling(252, min_periods=126).std()
    u, v = 1 / vol(a).replace(0, np.nan), 1 / vol(b).replace(0, np.nan); x = u.fillna(0) / (u.fillna(0) + v.fillna(0)).replace(0, np.nan); x = x.where(np.arange(len(x)) % int(p["every"]) == 0).ffill().fillna(0.5)
    return a.mul(x, axis=0).add(b.mul(1 - x, axis=0), fill_value=0.0)

def weights(d, p):
    a, b = balanced(d, p), first(d, p); return a.mul(0.5).add(b.mul(0.5), fill_value=0.0)

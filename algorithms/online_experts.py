"""online_experts. Treats the 19 signals as experts and updates their weights every month by exponentiated gains.
Research code, not investment advice."""
import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
PARAMS = {"frac": 0.2, "every": 21, "rate": 20.0, "memory": 0.97}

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
    hold = int(p["every"]); T = np.arange(0, len(d["ret"]), hold); F, M = features(d, T); Y = target(d, T, M, hold); S = np.full(M.shape, np.nan); model = None
    for k in range(len(T)):
        if k >= 36 and (k - 36) % 12 == 0:
            past = [m for m in range(max(14, k - months), k) if T[m] + 1 + hold <= T[k]]; ok = M[past] & np.isfinite(Y[past]); X, y = F[past][ok], Y[past][ok]
            if len(y) > cap_rows: j = np.sort(np.random.default_rng(k).choice(len(y), cap_rows, replace=False)); X, y = X[j], y[j]
            model = fit(X, y)
        if model is not None and M[k].any(): S[k, M[k]] = model(F[k][M[k]])
    return S, T

def weights(d, p):
    h = int(p["every"]); T = np.arange(0, len(d["ret"]), h); F, M = features(d, T); Y = target(d, T, M, h); S = np.full(M.shape, np.nan); score = np.zeros(F.shape[2] * 2); seen = 14
    for k in range(36, len(T)):
        while seen < k and T[seen] + 1 + h <= T[k]:
            g = np.nansum(F[seen] * np.nan_to_num(Y[seen])[:, None], 0) / max(M[seen].sum(), 1); score = p["memory"] * score + np.r_[g, -g]; seen += 1
        q = np.exp(p["rate"] * (score - score.max())); q /= q.sum(); S[k] = F[k] @ (q[:F.shape[2]] - q[F.shape[2]:])
    return book(S, T, d, p["frac"])

import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).parents[1]))
from backtest import engine as E, fundamentals as F


def panel(n=1500, k=8, seed=0):
    g = np.random.default_rng(seed); ix = pd.bdate_range("2008-01-02", periods=n); m = g.normal(0.0004, 0.01, n); c = [f"S{i}" for i in range(k)]
    return dict(ret=pd.DataFrame(m[:, None] + g.normal(0, 0.01, (n, k)), ix, c), member=pd.DataFrame(True, ix, c), etf=pd.DataFrame({"SPY": m, "TLT": g.normal(0, 0.005, n), "GLD": g.normal(0, 0.008, n)}, ix))


def test_weights_earn_only_from_the_second_day_after_the_signal():
    d = panel(); w = pd.DataFrame(0.0, d["ret"].index, ["S0"]); w.iloc[100] = 1.0; r, _, _ = E.backtest(w, d)
    assert np.flatnonzero(np.abs(r) > 1e-3 * E.COST).tolist() == [102, 103] and r[102] == pytest.approx(d["ret"]["S0"].iloc[102] - E.COST)


def test_audit_catches_look_ahead():
    d = panel(); past = lambda d, p: (d["ret"].rolling(20).mean() > 0) / 8.0; future = lambda d, p: (d["ret"].shift(-1).fillna(0) > 0) / 8.0
    E.audit(past, {}, d, E.tidy(past(d, {}), d), 0)
    with pytest.raises(ValueError, match="LOOK-AHEAD"): E.audit(future, {}, d, E.tidy(future(d, {}), d), 0)


def test_house_rules_limit_exposure_and_drop_non_members():
    d = panel(); d["member"].loc[:, "S0"] = False; w = E.tidy(pd.DataFrame(1.0, d["ret"].index, d["ret"].columns), d); assert (w["S0"] == 0).all() and w.sum(axis=1).max() <= 1 + 1e-9


def test_placebo_market_has_no_signal():
    d = panel(3000); w = np.sign(d["ret"].shift(-2)).fillna(0) / 6; ts = [E.alpha(E.backtest(w, q)[0], E.passive(q))[1] for q in (E.placebo(d, s) for s in range(20))]
    assert E.alpha(E.backtest(w, d)[0], E.passive(d))[1] > 20 and abs(np.mean(ts)) < 6


def test_accounts_use_the_first_filing_and_appear_the_day_after():
    rows = [dict(period_end="2011-12-31", net_income=99, net_income_as_filed=10, net_income_as_filed_filed="2012-02-15"), dict(period_end="2010-12-31", net_income_as_filed=5, net_income_as_filed_filed="2013-02-15")]
    ev = F.events(rows, "net_income"); days = pd.bdate_range("2012-01-02", "2013-12-31"); y = pd.Series(F.daily(ev, days), days); assert [v for _, _, v in ev] == [10] and np.isnan(y["2012-02-15"]) and y["2012-02-16"] == 10


def test_market_cap_survives_a_split():
    days = pd.bdate_range("2012-01-02", periods=300); ev = [(days[70], days[30], 1e6)]; dv = np.full(300, 1e6)
    for close in (np.full(300, 50.0), np.r_[np.full(150, 100.0), np.full(150, 50.0)]): assert np.allclose(F.market_cap(ev, days, close, [(150, 2.0)], dv)[71:], 1e8)

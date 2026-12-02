"""Real-time forecast comparison with the Cadre Harmonise (CH), Table S33:
do price signals add to what the CH already says?  A nested, real-time,
out-of-sample forecast comparison at the region (admin1) level.

Target
------
y_{r,t+h-1} = logit of the region's rCSI prevalence (share of households
with crisis-level coping, HFID), h = 1..4 months ahead of the forecast date.
The outcome, not an IPC phase, defines food stress: the comparison asks which
information predicts measured household coping best.

Forecast date and information set
---------------------------------
A forecast for months t, t+1, t+2, t+3 is made at the end of month t-1.
Only information available then is used:
  * price signals dated t (the MDN's one-month-ahead density, built from
    data up to t-1) -- region-pooled, from script 26;
  * Path A dated t (rolling-anchor exceedance, same timing);
  * the last observed rCSI, month t-1 (persistence);
  * CH: the most recent CH analysis published by the end of month t-1
    (March cycle published at the end of March, November cycle at the end
    of November).  For each target month we use the cycle's figure for the
    period covering that month -- the projection if the target month is in
    the projected period, the current-period figure if it is in the current
    period -- and otherwise the cycle's most recent figure.  Region value =
    population in phases 3-5 / population, summed over the region's
    admin2 units.
Fixed effects: region intercepts and calendar-month effects (estimable in
real time); no year-month effects, which are not known in advance.

Models (nested)
---------------
  M0  region + calendar month
  M1  M0 + last observed rCSI
  M2  M1 + CH
  M3  M1 + Path A
  M4  M1 + density signals (U, H, D, kappa)
  M5  M2 + density signals
Estimated by OLS on an expanding window: for each forecast date, the model
is fitted on all region-months whose target was observed by that date, and
the forecast is made for the next h months.  First forecast date: 12 months
after the first outcome month.

Evaluation
----------
  * Mean squared error of the logit prevalence, and of the prevalence itself.
  * Diebold-Mariano tests of equal accuracy, for M1 vs M0, M2 vs M1,
    M3 vs M1, M4 vs M1, M5 vs M2 (do signals add to CH?) and M4 vs M2.
    The loss differential is averaged over regions within each target month
    and the mean tested with a Newey-West variance (lag h), the standard
    DM statistic with the Harvey-Leybourne-Newbold small-sample correction.
  * Crisis months: prevalence at or above the 80th percentile of all
    region-months (70th and 90th as robustness).  Each model raises an
    alert in the region-months with the highest predicted prevalence, at the
    same alert rate as the crisis base rate (matched alert rate), so hit
    rates are comparable across models; AUC of the predictions as well.

Output: outputs/intermediate/realtime_forecast_{scores,dm,events,predictions}.csv
Run:    uv run python scripts/analysis/28_realtime_forecast_comparison.py  (after script 26)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.metrics import roc_auc_score

from sahel_signals.config import load_config
from sahel_signals.data.load_hfid import _normalize_admin_name
from sahel_signals.regional import region as R

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
H_MAX = 4
BURN_IN = 12
CH_PUBLISHED = {"Jan-May": 3, "Sep-Dec": 11, "Jun-Aug": 6}   # month of publication
CH_PERIOD = {"Jan-May": (1, 5), "Jun-Aug": (6, 8), "Sep-Dec": (9, 12)}
COUNTRY = {"Burkina Faso": "Burkina", "Mali": "Mali", "Niger": "Niger"}
MODELS = {
    "M0": [],
    "M1": ["y_last"],
    "M2": ["y_last", "ch"],
    "M3": ["y_last", "path_a"],
    "M4": ["y_last"] + SIG,
    "M5": ["y_last", "ch"] + SIG,
}
COMPARE = [("M1", "M0"), ("M2", "M1"), ("M3", "M1"), ("M4", "M1"), ("M5", "M2"), ("M4", "M2")]


# ----------------------------------------------------------------------
# Cadre Harmonise in real time
# ----------------------------------------------------------------------
# Cadre Harmonise spellings that differ from HFID / the market regions
# (needed so that every market region, e.g. Plateau-Central, is matched).
CH_ALIAS = {("Burkina", "PLATEAU CENTRAL"): "PLATEAU-CENTRAL",
            ("Burkina", "HAUTS-BASSINS"): "HAUT-BASSINS"}


def ch_cycles(cfg) -> pd.DataFrame:
    """One row per (region, cycle, period): share of the population in
    phases 3-5, with the date the cycle was published and the months it
    covers."""
    x = pd.read_excel(Path(cfg.root) / "data/raw/cadre_harmonise/cadre_harmonise_caf_ipc.xlsx")
    x = x[x["adm0_name"].isin(COUNTRY)].copy()
    x["Country"] = x["adm0_name"].map(COUNTRY)
    x["region"] = [CH_ALIAS.get((c, a), R.ADMIN1_ALIAS.get((c, a), a)) for c, a in
                   zip(x["Country"], x["adm1_name"].astype(str).apply(_normalize_admin_name))]
    x = x.dropna(subset=["population", "phase35"])
    # every region monitored by a market must have CH rows
    have = set(zip(x["Country"], x["region"]))
    mu = R.market_units(cfg)
    missing = sorted(set(zip(mu["Country"], mu["region"])) - have)
    if missing:
        raise ValueError(f"regions with markets but no Cadre Harmonise rows: {missing}")
    g = (x.groupby(["Country", "region", "exercise_year", "exercise_label", "chtype",
                    "reference_year", "reference_label"])[["phase35", "population"]].sum()
           .reset_index())
    g["ch"] = g["phase35"] / g["population"]
    g["published"] = pd.to_datetime(dict(year=g["exercise_year"],
                                         month=g["exercise_label"].map(CH_PUBLISHED), day=1))
    lo = g["reference_label"].map(lambda s: CH_PERIOD[s][0])
    hi = g["reference_label"].map(lambda s: CH_PERIOD[s][1])
    g["p_start"] = pd.to_datetime(dict(year=g["reference_year"], month=lo, day=1))
    g["p_end"] = pd.to_datetime(dict(year=g["reference_year"], month=hi, day=1))
    return g


def ch_latest_value(last: pd.DataFrame, target: pd.Timestamp) -> float:
    """CH share 3-5 for ``target`` from the latest cycle ``last`` (its rows
    for one region).  Rule: if ``target`` falls in the current or the
    projected period of the cycle, that period's figure; otherwise the
    cycle's CURRENT-period figure (the situation the cycle reports), not its
    lean-season projection."""
    cover = last[(last["p_start"] <= target) & (last["p_end"] >= target)]
    if not cover.empty:
        return float(cover["ch"].iloc[0])
    cur = last[last["chtype"].str.lower() == "current"]
    if not cur.empty:
        return float(cur["ch"].iloc[0])
    return float(last.sort_values("p_end")["ch"].iloc[-1])


def ch_feature(ch: pd.DataFrame, country, region, origin: pd.Timestamp, target: pd.Timestamp):
    """CH share 3-5 for ``target`` known at the end of month ``origin``
    (the latest cycle published by then; fallback rule in
    ``ch_latest_value``)."""
    c = ch[(ch["Country"] == country) & (ch["region"] == region) & (ch["published"] <= origin)]
    if c.empty:
        return np.nan
    last = c[c["published"] == c["published"].max()]
    return ch_latest_value(last, target)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def panel(cfg, sig: pd.DataFrame) -> pd.DataFrame:
    """One row per (region, target month, h): predictors known at the
    forecast date origin = target - h, and the realised outcome."""
    o = R.region_outcomes(cfg)
    o["Date"] = o["ym"].dt.to_timestamp()
    o["y"] = R.logit(o["rcsi_mean"])
    o = o.dropna(subset=["y"])
    s = sig.copy(); s["Date"] = pd.to_datetime(s["Date"])
    s = s[["Country", "region", "Date"] + SIG + ["path_a"]]
    ch = ch_cycles(cfg)
    yl = o[["Country", "region", "Date", "y"]].rename(columns={"y": "y_last", "Date": "origin"})
    rows = []
    for h in range(1, H_MAX + 1):
        d = o[["Country", "region", "Date", "y", "rcsi_mean"]].copy()
        d["h"] = h
        d["origin"] = d["Date"] - pd.DateOffset(months=h)           # end of this month
        d["sig_date"] = d["origin"] + pd.DateOffset(months=1)       # signal dated origin + 1
        d = d.merge(s.rename(columns={"Date": "sig_date"}), on=["Country", "region", "sig_date"], how="left")
        d = d.merge(yl, on=["Country", "region", "origin"], how="left")
        rows.append(d)
    p = pd.concat(rows, ignore_index=True)
    p["ch"] = [ch_feature(ch, c, r, og, tg) for c, r, og, tg in
               zip(p["Country"], p["region"], p["origin"], p["Date"])]
    p["region_id"] = p["Country"] + "::" + p["region"]
    p["cal"] = p["Date"].dt.month
    return p


# ----------------------------------------------------------------------
# Real-time estimation
# ----------------------------------------------------------------------
def design(d, regs, regions):
    X = [pd.get_dummies(pd.Categorical(d["region_id"], categories=regions), drop_first=False).to_numpy(float)]
    X.append(pd.get_dummies(pd.Categorical(d["cal"], categories=range(1, 13)), drop_first=True).to_numpy(float))
    if regs:
        X.append(d[regs].to_numpy(float))
    return np.column_stack(X)


def forecasts(p: pd.DataFrame) -> pd.DataFrame:
    need = sorted({c for v in MODELS.values() for c in v})
    p = p.dropna(subset=["y"] + need).copy()          # common sample for all models
    regions = sorted(p["region_id"].unique())
    first = p["Date"].min() + pd.DateOffset(months=BURN_IN)
    origins = sorted(p.loc[p["origin"] >= first, "origin"].unique())
    out = []
    for h in range(1, H_MAX + 1):
        ph = p[p["h"] == h]
        for og in origins:
            train = ph[ph["Date"] <= og]                   # targets observed by the forecast date
            test = ph[ph["origin"] == og]
            if test.empty or len(train) < 50:
                continue
            pred = test[["Country", "region", "region_id", "Date", "origin", "h", "y", "rcsi_mean"]].copy()
            for m, regs in MODELS.items():
                Xt = design(train, regs, regions)
                b = np.linalg.lstsq(Xt, train["y"].to_numpy(float), rcond=None)[0]
                pred[m] = design(test, regs, regions) @ b
            out.append(pred)
    return pd.concat(out, ignore_index=True)


def dm_test(f: pd.DataFrame, a: str, b: str, h: int):
    """Diebold-Mariano with HLN correction on the region-averaged loss
    differential (squared error of the logit), H1: model a more accurate."""
    d = f.assign(dl=(f[a] - f["y"]) ** 2 - (f[b] - f["y"]) ** 2).groupby("Date")["dl"].mean()
    T = len(d); dbar = d.mean(); e = d - dbar
    lag = h
    g0 = np.mean(e ** 2)
    s = g0 + 2 * sum((1 - j / (lag + 1)) * np.mean(e[j:].to_numpy() * e[:-j].to_numpy()) for j in range(1, lag + 1))
    dm = dbar / np.sqrt(s / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    return dict(model=a, vs=b, h=h, mean_loss_diff=float(dbar), dm=float(stat),
                p_one_sided=float(st.t.cdf(stat, T - 1)), T=T)


def events(f: pd.DataFrame, q: float):
    thr = f["rcsi_mean"].quantile(q)
    ev = (f["rcsi_mean"] >= thr).to_numpy()
    rate = ev.mean()
    rows = []
    for m in MODELS:
        s = f[m].to_numpy()
        cut = np.quantile(s, 1 - rate)
        al = s >= cut
        rows.append(dict(quantile=q, threshold=float(thr), base_rate=float(rate), model=m,
                         hit_rate=float(al[ev].mean()), false_alarm=float(al[~ev].mean()),
                         precision=float(ev[al].mean()), auc=float(roc_auc_score(ev, s))))
    return rows


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"
    sig = pd.read_csv(out / "region_signals_pooled.csv", parse_dates=["Date"])
    p = panel(cfg, sig)
    print(f"panel rows {len(p)}; CH available {p['ch'].notna().mean():.1%}; "
          f"signals available {p['H_a'].notna().mean():.1%}")
    f = forecasts(p)
    f.to_csv(out / "realtime_forecast_predictions.csv", index=False)
    sc, dm, evs = [], [], []
    for h, fh in f.groupby("h"):
        for m in MODELS:
            e = fh[m] - fh["y"]
            pv = 1 / (1 + np.exp(-fh[m]))
            sc.append(dict(h=h, model=m, mse_logit=float(np.mean(e ** 2)),
                           mse_prev_pp2=float(np.mean((100 * (pv - fh["rcsi_mean"])) ** 2)),
                           n=len(fh), n_regions=fh["region_id"].nunique(),
                           first=fh["Date"].min().strftime("%Y-%m"), last=fh["Date"].max().strftime("%Y-%m")))
        for a, b in COMPARE:
            dm.append(dm_test(fh, a, b, h))
        for q in (0.7, 0.8, 0.9):
            evs += [dict(h=h, **r) for r in events(fh, q)]
    sc, dm, evs = pd.DataFrame(sc), pd.DataFrame(dm), pd.DataFrame(evs)
    sc.to_csv(out / "realtime_forecast_scores.csv", index=False)
    dm.to_csv(out / "realtime_forecast_dm.csv", index=False)
    evs.to_csv(out / "realtime_forecast_events.csv", index=False)
    with pd.option_context("display.width", 200):
        print(sc.pivot(index="model", columns="h", values="mse_logit").round(4))
        print(dm.round(4).to_string(index=False))
        print(evs[evs["quantile"] == 0.8].pivot(index="model", columns="h", values=["hit_rate", "auc"]).round(3))


if __name__ == "__main__":
    main()

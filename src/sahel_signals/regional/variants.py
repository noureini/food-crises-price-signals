"""MDN comparison models (K=1, neighbour sets, rolling origins, market
holdouts; SI S22-S24) and signal extraction for any fitted density.

Protocol for every variant (the paper's protocol, applied afresh to each
variant because the main model's refit stops at trial 94's training NLL):
  1. fit on the variant's training split with early stopping on the
     validation split (patience 15, max 150 epochs), recording the training
     loss at the best validation epoch;
  2. refit from scratch on train+validation in a fresh model, stopping
     when the training loss first reaches the value recorded in step 1
     (max 600 epochs) -- the paper's StopWhenTrainMatches rule.
Hyperparameters other than K are trial 94's (config/mdn_hparams/h1.json).
"""
from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[3]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name.replace("/", "_"), ROOT / "scripts/analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S07 = None


def s07():
    global S07
    if S07 is None:
        S07 = _load_script("07_density_signals")
    return S07


def all_rows(cfg) -> pd.DataFrame:
    sp = s07().load_splits(cfg)
    frames = []
    for k, v in sp.items():
        v = v.copy(); v["orig_split"] = k
        frames.append(v)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    return _fill_extension_columns(cfg, df)


# Columns that data/processed/test_extended.parquet does not carry but the
# comparison models need (CPI to deflate re-chosen neighbour prices; coordinates
# and admin names).  They exist in the extension price panel.
EXT_COLS = ["CPI", "latitude", "longitude", "admin1", "admin2"]


def _fill_extension_columns(cfg, df):
    ext = Path(cfg.root) / "data/interim/price_panel_extended.parquet"
    if not ext.exists():
        return df
    e = pd.read_parquet(ext)[["Country", "market", "Year", "Month"] + EXT_COLS]
    e = e.drop_duplicates(["Country", "market", "Year", "Month"])
    m = df[["Country", "market", "Year", "Month"]].merge(e, how="left",
                                                          on=["Country", "market", "Year", "Month"])
    for c in EXT_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = df[c].where(df[c].notna(), m[c].to_numpy())
    return df


def hparams94(cfg):
    with open(Path(cfg.root) / "config/mdn_hparams/h1.json") as f:
        return json.load(f)


def fit_mdn(train_df, valid_df, features, numeric, target, K, hp, seed=42,
            max_epochs=150, patience=15, verbose=0):
    from sahel_signals.models.mdn import (build_mdn, compile_with_qrt,
                                          RecordBestValNLL, StopWhenTrainMatches)
    from sahel_signals.models.seed import setup_seed
    import tensorflow as tf
    keras = tf.keras
    scaler = MinMaxScaler()
    xtr = train_df[features].copy(); xva = valid_df[features].copy()
    if numeric:
        xtr[numeric] = scaler.fit_transform(xtr[numeric])
        xva[numeric] = scaler.transform(xva[numeric])
    Xtr = xtr.to_numpy("float32"); Xva = xva.to_numpy("float32")
    ytr = train_df[target].to_numpy("float32"); yva = valid_df[target].to_numpy("float32")

    def make():
        m = build_mdn(n_features=Xtr.shape[1], n_hidden=int(hp["n_hidden"]),
                      neurons=int(hp["neurons"]), n_components=int(K),
                      drop_rate=float(hp["dropout"]), l2_reg_v1=float(hp["l2_reg_v1"]),
                      l2_reg_v2=float(hp["l2_reg_v2"]), learning_rate=float(hp["learning_rate"]))
        return compile_with_qrt(m, learning_rate=float(hp["learning_rate"]), kde_b=float(hp["kde_b"]))

    setup_seed(seed)
    m1 = make()
    rec = RecordBestValNLL()
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                       restore_best_weights=False)
    m1.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=max_epochs,
           batch_size=int(hp["batch_size"]), shuffle=False, callbacks=[rec, es], verbose=verbose)
    target_nll = rec.train_nll_at_val_best
    setup_seed(seed)
    m2 = make()
    stop = StopWhenTrainMatches(target_nll)
    X = np.vstack([Xtr, Xva]); y = np.concatenate([ytr, yva])
    m2.fit(X, y, epochs=600, batch_size=int(hp["batch_size"]), shuffle=False,
           callbacks=[stop], verbose=verbose)
    info = {"K": int(K), "best_val_epoch": rec.best_epoch, "best_val_loss": rec.best_val,
            "target_train_nll": target_nll, "refit_stop_epoch": stop.hit,
            "n_train": len(train_df), "n_valid": len(valid_df)}
    return {"model": m2, "scaler": scaler, "features": list(features),
            "numeric_features": list(numeric), "info": info}


def save_art(art, d: Path):
    from sahel_signals.models.mdn import save_mdn_model
    d.mkdir(parents=True, exist_ok=True)
    save_mdn_model(art["model"], d / "model.keras")
    with open(d / "scaler.pkl", "wb") as f:
        pickle.dump(art["scaler"], f)
    with open(d / "features.json", "w") as f:
        json.dump({"features": art["features"], "numeric_features": art["numeric_features"]}, f)
    with open(d / "info.json", "w") as f:
        json.dump(art["info"], f, indent=2, default=float)


def load_art(d: Path):
    from sahel_signals.models.mdn import load_mdn_model
    if (d / "mdn_h1").is_dir():
        d = d / "mdn_h1"
    with open(d / "scaler.pkl", "rb") as f:
        sc = pickle.load(f)
    meta = json.load(open(d / "features.json"))
    return {"model": load_mdn_model(d / "model.keras"), "scaler": sc,
            "features": meta["features"], "numeric_features": meta["numeric_features"]}


def mixture_params(art, df):
    from sahel_signals.models.mdn import predict as mdn_predict
    mask = df[art["features"]].notna().all(axis=1).to_numpy()
    sub = df[mask].reset_index(drop=True)
    p = mdn_predict(art, sub)
    K = p.shape[1] // 3
    return p[:, :K], p[:, K:2 * K], np.clip(p[:, 2 * K:], 1e-4, None), sub


# ----------------------------------------------------------------------
# Density scores
# ----------------------------------------------------------------------
def scores(kind, a, m, b, y, market):
    from sahel_signals.evaluation import density_metrics as dm
    if kind == "laplace":
        nll = dm._laplace_mixture_nll(a, m, b, y)
        crps = dm._laplace_mixture_crps_mc(a, m, b, y, n_samples=400, seed=11)
        pit = dm._laplace_mixture_pit(a, m, b, y)
    else:  # gaussian mixture (a,m,b = weights, means, sds)
        yy = y.reshape(-1, 1)
        pdf = np.sum(a * norm.pdf(yy, m, b), axis=1)
        nll = -np.log(np.clip(pdf, 1e-12, None))
        pit = np.sum(a * norm.cdf(yy, m, b), axis=1)
        if a.shape[1] == 1:
            crps = dm._gaussian_crps(m[:, 0], b[:, 0], y)
        else:
            raise NotImplementedError
    pit = np.clip(pit, 1e-6, 1 - 1e-6)
    S06 = _load_script("06_fig2_density_benchmark")
    mcb = S06._mean_ecdf_deviation(pit, np.asarray(market))
    return {"NLL": float(np.mean(nll)), "CRPS": float(np.mean(crps)),
            "MCB_panel": mcb, "n": int(len(y)), "pit": pit}


# ----------------------------------------------------------------------
# Signals for an arbitrary mixture family (MC), market and admin2-pooled
# ----------------------------------------------------------------------
def _logpdf(kind, x, m, b):
    if kind == "laplace":
        return -np.log(2.0 * b) - np.abs(x - m) / b
    return norm.logpdf(x, m, b)


def _sample(kind, rng, m, b):
    return rng.laplace(m, b) if kind == "laplace" else rng.normal(m, b)


def _partial_moments(kind, a, m, b):
    if kind == "laplace":
        up = np.where(m >= 0, m + 0.5 * b * np.exp(-m / b), 0.5 * b * np.exp(m / b))
        lo = np.where(-m >= 0, -m + 0.5 * b * np.exp(m / b), 0.5 * b * np.exp(-m / b))
    else:
        z = m / b
        up = m * norm.cdf(z) + b * norm.pdf(z)
        lo = -m * norm.cdf(-z) + b * norm.pdf(z)
    return (a * up).sum(1), (a * lo).sum(1)


def signals_from_params(kind, a, m, b, sub, baselines, market_admin):
    """Market-level and pooled U, L, kappa, H, D (paper definitions).

    H and D come from the shared Monte Carlo implementation
    (``sahel_signals.mc_signals``) and the pooling from script 07's
    ``admin2_pooled_signals``, the functions behind the paper's own signals,
    so identical mixtures give identical signals."""
    from sahel_signals import mc_signals as MC
    mu0 = np.array([baselines[c][0] for c in sub["Country"]])
    b0 = np.array([baselines[c][1] for c in sub["Country"]])
    U, L = _partial_moments(kind, a, m, b)
    dates = pd.to_datetime(sub["Date"])
    keys = MC.row_keys(sub["Country"], sub["market"], MC.month_str(dates))
    H, D, _, _ = MC.mc_entropy_divergence(a, m, b, mu0, b0, keys, kind=kind)
    K = a.shape[1]
    mk = pd.DataFrame({"Country": sub["Country"].to_numpy(), "market": sub["market"].to_numpy(),
                       "Date": dates.to_numpy(), "Year": dates.dt.year.to_numpy(),
                       "Month": dates.dt.month.to_numpy(),
                       "return_price": sub["return_price"].to_numpy(),
                       "split": sub.get("orig_split", pd.Series(["?"] * len(sub))).to_numpy(),
                       "U": U, "L": L, "kappa": U / (U + L + 1e-12), "H": H, "D": D,
                       "base_mu": mu0, "base_b": b0,
                       **{f"alpha_{k}": a[:, k] for k in range(K)},
                       **{f"mu_{k}": m[:, k] for k in range(K)},
                       **{f"b_{k}": b[:, k] for k in range(K)}})
    ad = s07().admin2_pooled_signals(mk, market_admin, K=K, kind=kind)
    keep = ["Country", "admin2_norm", "Date", "split", "n_markets", "U_a", "L_a", "kappa_a",
            "H_a", "D_a", "H_a_mcse", "D_a_mcse"]
    return mk[["Country", "market", "Date", "return_price", "split", "U", "L", "kappa", "H", "D"]], ad[keep]


def baselines_from(train_df):
    s = s07()
    return {c: s.fit_country_laplace(g["return_price"]) for c, g in train_df.groupby("Country")}


def market_admin_map(cfg):
    return s07().load_market_admin2(cfg)

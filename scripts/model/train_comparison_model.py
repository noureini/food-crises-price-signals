"""Full retraining of the MDN comparison models with the paper's protocol
(SI S22-S24: K = 1 network, market-connection variants, rolling origins,
spatial holdout).  Every reported comparison model is trained this way.

The paper's protocol (scripts/model/train_mdn.py + select_hpo_winner.py) is
applied unchanged to each variant's data:
  1. Optuna search (TPE seeded, median pruner, 100 trials, EarlyStopping
     patience 15 with best-weight restore, max 150 epochs) on the variant's
     train / validation split;
  2. winner = knee of the (validation NLL, validation PIT-MMD) Pareto front
     (select_hpo_winner.py, the rule that selected trial 94 for the paper);
  3. fresh-process refit of the winner on train + validation, stopping when
     the training NLL reaches the winner's train NLL at its best validation
     epoch (StopWhenTrainMatches).
Variant-specific changes: K1 holds n_components = 1 (all other
hyperparameters searched); nn0 / nn1 change the neighbour features;
o2011 / o2014 / o2017 change the train / validation windows; fold0..4 drop
one market fold from train and validation (alphabetical folds, not spatial;
the spatial holdout is ``spatial``); ``spatial`` uses the spatial + temporal
split of src/sahel_signals/regional/spatial.py (training, validation and test
markets disjoint, by admin2; neighbours constructed so no held-out price
enters) and is evaluated by scripts/analysis/34_spatial_holdout.py.

Outputs: models/comparison/<variant>/mdn_h1/ (same layout as models/mdn_h1/,
including hpo.log, hpo_trials.csv, selected_hparams.json, training_info.json)

Run:
  uv run python scripts/model/train_comparison_model.py K1 --stage hpo --n-trials 100
  uv run python scripts/model/select_hpo_winner.py --log models/comparison/K1/mdn_h1/hpo.log \
      --write-hparams --hparams-path models/comparison/K1/mdn_h1/selected_hparams.json
  uv run python scripts/model/train_comparison_model.py K1 --stage refit
(scripts/model/train_comparison_models.sh chains the three steps.)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import time

import pandas as pd
from pathlib import Path

from sahel_signals.gpu_setup import configure_device
configure_device()

from sahel_signals.config import load_config  # noqa: E402
from sahel_signals.models.mdn import save_mdn_model, train as mdn_train  # noqa: E402
from sahel_signals.regional import variants as V  # noqa: E402

HERE = Path(__file__).resolve().parent


def _variants():
    spec = importlib.util.spec_from_file_location("comparison_variants", HERE / "comparison_variants.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Tee:
    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "w", encoding="utf-8")

    def write(self, t):
        self.stream.write(t); self.file.write(t)

    def flush(self):
        self.stream.flush(); self.file.flush()


def variant_data(cfg, v):
    CV = _variants()
    rows = V.all_rows(cfg)
    feats = [f for f in cfg.all_features if f in rows.columns]
    num = [f for f in cfg.numeric_features if f in feats]
    target = "return_price"
    rows = rows.dropna(subset=[target]).copy()
    tr = rows[rows.orig_split == "train"]; va = rows[rows.orig_split == "validation"]
    f, fixed, a, b = feats, None, tr, va
    if v == "K1":
        fixed = {"n_components": 1}
    elif v == "nn0":
        f = [x for x in feats if x not in CV.NN]
    elif v == "nn1":
        f = [x for x in feats if x not in CV.NN[2:]]
    elif v in ("hav3", "cty3", "tt3", "ttc3"):
        # hav3: paper rule (3 nearest by great-circle distance) computed from coordinates,
        #       the comparator for cty3 / tt3 (same feature construction);
        # cty3: 3 nearest within the same country (borders limit household access);
        # tt3 : 3 nearest by motorised travel time (data/derived/market_travel_time.csv).
        nb = None
        if v in ("tt3", "ttc3"):
            # ttc3: 3 quickest to reach within the same country
            tt = pd.read_csv(Path(cfg.root) / "data/derived/market_travel_time.csv")
            tt = tt[tt.from_market != tt.to_market]
            if v == "ttc3":
                tt = tt[tt.from_country == tt.to_country]
            nb = {m: list(g.sort_values(["minutes", "km_great_circle"]).to_market.head(3))
                  for m, g in tt.groupby("from_market")}
        rr, _ = CV.geo_neighbour_features(rows, within_country=(v == "cty3"), nb_ids=nb)
        a = rr[rr.orig_split == "train"]; b = rr[rr.orig_split == "validation"]
    elif v == "spatial":
        # spatial + temporal split (src/sahel_signals/regional/spatial.py):
        # training markets Apr 2003 - Jan 2017, other (validation) markets
        # Feb 2017 - Dec 2019; test markets are never used here.
        from sahel_signals.regional import spatial as SP
        a, b, _, _ = SP.split_data(cfg, rows)
    elif v.startswith("o"):
        o = int(v[1:])
        a = rows[rows.Date < f"{o-2}-01-01"]
        b = rows[(rows.Date >= f"{o-2}-01-01") & (rows.Date < f"{o}-01-01")]
    elif v.startswith("fold"):
        i = int(v[4:])
        mk = rows[["Country", "market"]].drop_duplicates().sort_values(["Country", "market"]).reset_index(drop=True)
        mk["fold"] = mk.groupby("Country").cumcount() % 5
        held = set(mk.loc[mk.fold == i, "market"])
        a = tr[~tr.market.isin(held)]; b = va[~va.market.isin(held)]
    elif v != "base":
        raise SystemExit(f"unknown variant {v}")
    a = a.dropna(subset=f); b = b.dropna(subset=f)
    return a, b, f, [x for x in num if x in f], target, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--stage", choices=["hpo", "refit"], required=True)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hparams-path", default=None)
    ap.add_argument("--out-root", default="models/comparison")
    args = ap.parse_args()
    cfg = load_config(); root = Path(cfg.root)
    out = root / args.out_root / args.variant / "mdn_h1"
    out.mkdir(parents=True, exist_ok=True)
    a, b, f, num, target, fixed = variant_data(cfg, args.variant)
    t0 = time.time()
    if args.stage == "hpo":
        sys.stdout = Tee(sys.stdout, out / "hpo.log")
        print(f"Optuna search, {args.n_trials} trials, seed {args.seed}, variant {args.variant}, "
              f"fixed={fixed}, n_train={len(a)}, n_valid={len(b)}, n_features={len(f)}")
        art = mdn_train(train_df=a, val_df=b, features=f, numeric_features=num, target=target,
                        n_trials=args.n_trials, seed=args.seed, saved_hparams=None,
                        fixed_params=fixed)
        art["study"].trials_dataframe().to_csv(out / "hpo_trials.csv", index=False)
        with open(out / "best_val_hparams.json", "w") as fh:
            json.dump(art["best_params"], fh, indent=2)
        print(f"HPO done in {time.time()-t0:.0f}s")
        return
    hp_path = Path(args.hparams_path) if args.hparams_path else out / "selected_hparams.json"
    hp = {k: v for k, v in json.load(open(hp_path)).items() if not k.startswith("_")}
    art = mdn_train(train_df=a, val_df=b, features=f, numeric_features=num, target=target,
                    n_trials=0, seed=args.seed, saved_hparams=hp)
    save_mdn_model(art["model"], out / "model.keras")
    with open(out / "scaler.pkl", "wb") as fh:
        pickle.dump(art["scaler"], fh)
    with open(out / "features.json", "w") as fh:
        json.dump({"features": art["features"], "numeric_features": art["numeric_features"]}, fh, indent=2)
    with open(out / "best_hparams.json", "w") as fh:
        json.dump(art["best_params"], fh, indent=2)
    info = dict(art["training_info"]); info.update(
        {"variant": args.variant, "seed": args.seed, "hparams": str(hp_path),
         "n_train": len(a), "n_valid": len(b), "seconds": time.time() - t0})
    with open(out / "training_info.json", "w") as fh:
        json.dump(info, fh, indent=2, default=float)
    print("refit done", info)


if __name__ == "__main__":
    main()

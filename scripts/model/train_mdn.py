"""
Optional -- retrain the mixture density network (MDN).

Two modes:

* ``--skip-hpo`` (recommended): refit the paper's architecture with the
  shipped hyperparameters (Optuna trial 94, ``config/mdn_hparams/h1.json``)
  on train + validation, stopping when the training NLL reaches the value of
  the HPO winner.
* default: run the Optuna hyperparameter search (TPE sampler seeded,
  median pruner, ``config/hyperparameters.yaml: mdn.n_trials`` trials on the
  2017-2019 validation split), then refit the winner on train + validation.

The model shipped in ``models/mdn_h1/`` is the one behind the published
results and is never overwritten unless ``--overwrite-shipped`` is given.
By default the new model goes to ``models_retrained/mdn_h{h}/``; run the
analysis with it by setting ``SAHEL_SIGNALS_MODELS_DIR=models_retrained``
(``python reproduce.py --retrain`` does all of this).

The test windows (2020-2025) are never used for training, scaling or model
selection: the feature scaler is fit on the training split only.

Inputs (read):
    config/hyperparameters.yaml, config/mdn_hparams/h1.json
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written to --out-dir, default models_retrained/mdn_h{h}/):
    model.keras, scaler.pkl, features.json, best_hparams.json, horizon.json
    training_info.json   protocol, seed, hyperparameter source, package
                         versions, platform, SHA-256 of the training data
    hpo.log              full search log, one block per trial (HPO mode only;
                         input of select_hpo_winner.py)
    hpo_trials.csv       every Optuna trial (HPO mode only)

Run:
    uv run python scripts/model/train_mdn.py --skip-hpo
    uv run python scripts/model/train_mdn.py --skip-hpo --seed 7 --out-dir models_seed7
    uv run python scripts/model/train_mdn.py --n-trials 100 --out-dir models_hpo  # search (hours)
    # then select the winner (scripts/model/select_hpo_winner.py) and refit it
    # in a fresh process with --skip-hpo --hparams-path ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from sahel_signals.gpu_setup import configure_device

configure_device()

import pandas as pd  # noqa: E402

from sahel_signals.config import load_config, setup_logging  # noqa: E402
from sahel_signals.models.mdn import save_mdn_model, train as mdn_train  # noqa: E402

PACKAGES = ["tensorflow", "tensorflow-probability", "keras", "numpy", "pandas",
            "scikit-learn", "optuna", "scipy"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


class Tee:
    """Copy stdout to a log file (the HPO log read by select_hpo_winner.py)."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, "w", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 3, 6],
                        help="forecast horizon in months (paper: 1)")
    parser.add_argument("--skip-hpo", action="store_true",
                        help="refit with saved hyperparameters instead of searching")
    parser.add_argument("--hparams-path", type=str, default=None,
                        help="hyperparameter file for --skip-hpo "
                             "(default: config/mdn_hparams/h{h}.json)")
    parser.add_argument("--n-trials", type=int, default=None,
                        help="number of HPO trials (default: config value, 100)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (default: 42, as in the paper)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="models directory to write mdn_h{h}/ into "
                             "(default: models_retrained)")
    parser.add_argument("--overwrite-shipped", action="store_true",
                        help="allow writing into models/ (replaces the shipped model)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)
    seed = cfg.seed if args.seed is None else args.seed
    h = args.horizon
    target = cfg.target_for_horizon(h)

    models_dir = Path(args.out_dir) if args.out_dir else root / "models_retrained"
    if not models_dir.is_absolute():
        models_dir = root / models_dir
    out_dir = models_dir / f"mdn_h{h}"
    if out_dir.resolve() == (root / "models" / f"mdn_h{h}").resolve() \
            and not args.overwrite_shipped:
        raise SystemExit(f"Refusing to overwrite the shipped model in {out_dir}. "
                         "Use another --out-dir, or --overwrite-shipped.")

    train_path, valid_path = Path(cfg.paths.processed.train), Path(cfg.paths.processed.validation)
    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(valid_path)
    if h > 1:
        train_df = train_df.dropna(subset=[target]).copy()
        valid_df = valid_df.dropna(subset=[target]).copy()

    features = [f for f in cfg.all_features if f in train_df.columns]
    missing = sorted(set(cfg.all_features) - set(features))
    if missing:
        raise SystemExit(f"Features missing from the training data: {missing}")
    numeric_features = [f for f in cfg.numeric_features if f in features]
    print(f"Features: {len(features)}   target: {target}   "
          f"train={len(train_df):,}  validation={len(valid_df):,}   seed={seed}")

    saved_hparams, hparams_source = None, None
    if args.skip_hpo:
        hp_path = Path(args.hparams_path) if args.hparams_path else \
            root / "config" / "mdn_hparams" / f"h{h}.json"
        with open(hp_path, encoding="utf-8") as f:
            saved_hparams = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        hparams_source = str(hp_path.relative_to(root) if hp_path.is_relative_to(root) else hp_path)
        n_trials = 0
        print(f"Hyperparameters from {hparams_source}")
    else:
        n_trials = args.n_trials or cfg.hparams.mdn.n_trials
        hparams_source = f"Optuna search, {n_trials} trials, seed {seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(sys.stdout, out_dir / "hpo.log")
        print(hparams_source)

    artifacts = mdn_train(
        train_df=train_df, val_df=valid_df,
        features=features, numeric_features=numeric_features, target=target,
        n_trials=n_trials, seed=seed,
        qq_out_dir=out_dir / "hpo_qq",
        saved_hparams=saved_hparams,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_mdn_model(artifacts["model"], out_dir / "model.keras")
    with open(out_dir / "scaler.pkl", "wb") as f:
        pickle.dump(artifacts["scaler"], f)
    with open(out_dir / "best_hparams.json", "w", encoding="utf-8") as f:
        json.dump(artifacts["best_params"], f, indent=2)
    with open(out_dir / "horizon.json", "w", encoding="utf-8") as f:
        json.dump({"horizon": h, "target": target}, f, indent=2)
    with open(out_dir / "features.json", "w", encoding="utf-8") as f:
        json.dump({"features": artifacts["features"],
                   "numeric_features": artifacts["numeric_features"]}, f, indent=2)
    if artifacts.get("study") is not None:
        artifacts["study"].trials_dataframe().to_csv(out_dir / "hpo_trials.csv", index=False)

    info = dict(artifacts.get("training_info") or {})
    info.update({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "hyperparameters_source": hparams_source,
        "n_train": len(train_df), "n_validation": len(valid_df),
        "data_sha256": {train_path.name: sha256(train_path),
                        valid_path.name: sha256(valid_path)},
        "git_commit": git_commit(root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: version(p) for p in PACKAGES},
    })
    with open(out_dir / "training_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"\nMDN (h={h}) written to {out_dir}")
    print("Run the analysis with it:  SAHEL_SIGNALS_MODELS_DIR="
          f"{models_dir} uv run python reproduce.py --stage analysis")


if __name__ == "__main__":
    main()

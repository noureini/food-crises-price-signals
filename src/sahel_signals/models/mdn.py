r"""
Mixture Density Network (MDN) with QRT loss and Optuna HPO.

Uses TensorFlow / Keras / TensorFlow Probability.
Multi-component Laplace mixture (default; Gaussian available via
``distribution="normal"`` in ``compile_with_qrt``); recalibrated NLL
(QRT) training.  Laplace components are the paper's choice: monthly
millet log-returns are leptokurtic (kurtosis ~ 12), and the Laplace
gradient $\mathrm{sign}(y-\mu)/b$ avoids the $\sigma$-absorption
attractor that plagues the Gaussian case on low-SNR zero-centred
returns.

This is the ORIGINAL simple version: plain MLP trunk with Dense(n_components,
activation=nnelu) sigma head, no AR anchor, no sigma-softplus floor, no
input noise.  Only a small subset of features are MinMax-scaled (those
listed in ``numeric_features``); everything else passes through.

HPO protocol: Optuna TPE on val-loss QRT with EarlyStopping;
final retrain on train+val halted the moment train loss hits the
HPO winner's ``train_nll_at_val_best`` (``StopWhenTrainMatches``).

The previous anchor-architecture version is preserved at
``src/sahel_signals/models/mdn_complex_anchor_version.py.bak`` for restoration if needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import tensorflow as tf
import tensorflow_probability as tfp
from scipy.stats import uniform as unif
from sklearn.preprocessing import MinMaxScaler
from statsmodels.graphics.gofplots import qqplot
from tensorflow import keras

from sahel_signals.models.seed import setup_seed

tfd = tfp.distributions


# ============================================================================
# Utility functions: PIT Q-Q + MMD (numpy)
# ============================================================================

def save_pit_qq(u: np.ndarray, title: str, out_path):
    """Headless PIT Q-Q vs Uniform(0,1), saved to disk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4.2, 4.2))
    qqplot(np.asarray(u).ravel(), dist=unif, line="45", fit=False, ax=fig.gca())
    plt.title(title, fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_pit_qq(params_np, y_true, title):
    """Interactive PIT Q-Q (notebook usage); mirror of save_pit_qq."""
    k = params_np.shape[1] // 3
    a = params_np[:, :k]
    m = params_np[:, k:2 * k]
    s = params_np[:, 2 * k:3 * k]
    dist = tfd.MixtureSameFamily(
        tfd.Categorical(probs=tf.convert_to_tensor(a, tf.float32)),
        tfd.Laplace(loc=tf.convert_to_tensor(m, tf.float32),
                    scale=tf.convert_to_tensor(s, tf.float32))
    )
    u = dist.cdf(tf.convert_to_tensor(y_true.reshape(-1), tf.float32)).numpy()
    plt.figure(figsize=(4.2, 4.2))
    qqplot(u, dist=unif, line="45", fit=False)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def uniform_grid_like_np(u):
    n = u.shape[0]
    return ((np.arange(n) + 0.5) / n).reshape(-1, 1).astype(np.float32)


def _rbf_np(A, B, bw):
    diff = A[:, None, :] - B[None, :, :]
    sq = (diff ** 2).sum(-1)
    return np.exp(-sq / (2.0 * bw * bw + 1e-12))


def mmd2_biased_np(u):
    """Biased MMD^2 between u (PITs) and Uniform(0,1) using 3 bandwidths."""
    u = u.reshape(-1, 1).astype(np.float32)
    ref = uniform_grid_like_np(u)
    val = 0.0
    for bw in (0.03, 0.1, 0.3):
        val += (_rbf_np(u, u, bw).mean()
                + _rbf_np(ref, ref, bw).mean()
                - 2 * _rbf_np(u, ref, bw).mean())
    return float(max(val, 0.0))


# ============================================================================
# MDN architecture
# ============================================================================

def nnelu(x):
    """1 + ELU -> strictly positive (min value approaches 0+)."""
    return 1.0 + tf.nn.elu(x)


def build_mdn(
    n_features,
    n_hidden=2,
    neurons=256,
    n_components=3,
    drop_rate=0.1,
    l2_reg_v1=1e-4,
    l2_reg_v2=1e-4,
    learning_rate=3e-4,
):
    """Build the MDN: dense trunk + three Dense heads (weights, locations, scales)."""
    inp = keras.Input(shape=(n_features,), name="x")
    x = inp
    for i in range(n_hidden):
        x = keras.layers.Dense(
            neurons, activation='relu',
            kernel_regularizer=keras.regularizers.l2(l2_reg_v1),
            name=f"dense_{i}"
        )(x)
        if drop_rate > 0.0:
            x = keras.layers.Dropout(drop_rate, name=f"drop_{i}")(x)

    alpha = keras.layers.Dense(n_components, activation='softmax', name='alpha')(x)
    mu = keras.layers.Dense(
        n_components,
        kernel_regularizer=keras.regularizers.l2(l2_reg_v2),
        name='mu',
    )(x)
    sigma = keras.layers.Dense(
        n_components, activation=nnelu,
        kernel_regularizer=keras.regularizers.l2(l2_reg_v2),
        name='sigma',
    )(x)

    params = keras.layers.Concatenate(name='params')([alpha, mu, sigma])
    model = keras.Model(inputs=inp, outputs=params, name="mdn")

    opt = keras.optimizers.Adam(learning_rate)
    model.compile(optimizer=opt, loss=lambda y_true, y_pred: 0.0)  # placeholder
    return model


# ============================================================================
# QRT loss (recalibrated NLL)
# ============================================================================

@tf.function
def _logistic_pdf(x, loc, scale):
    t = (x - loc) / (scale + 1e-12)
    s = tf.math.sigmoid(t)
    return (s * (1.0 - s)) / (scale + 1e-12)


def qrt_loss_factory(kde_b=0.3, eps=1e-8, distribution: str = "laplace"):
    """
    loss(y, params) = -mean[ log f(y|x) + log phi(F(y|x)) ],
    where phi is the pdf of a smooth empirical CDF on [0,1] built via
    logistic KDE with reflection from the current batch PITs.

    Parameters
    ----------
    distribution : {'laplace', 'normal'}
        Component distribution of the mixture.  Default 'laplace' —
        mean-excess diagnostic on the target supports exponential
        tails and the gradient sign(y-mu)/b avoids the sigma-
        absorption attractor that plagues the Gaussian case on low-
        SNR zero-centred returns.  'normal' is retained for ablation.
    """
    if distribution not in {"laplace", "normal"}:
        raise ValueError(f"distribution must be 'laplace' or 'normal', "
                          f"got {distribution!r}")
    make_component = (tfd.Laplace if distribution == "laplace"
                      else tfd.Normal)

    @tf.function
    def qrt_loss(y_true, params):
        y_true = tf.cast(y_true, tf.float32)
        k = tf.shape(params)[1] // 3
        a = params[:, :k]
        m = params[:, k:2 * k]
        s = params[:, 2 * k:3 * k]

        dist = tfd.MixtureSameFamily(
            tfd.Categorical(probs=a),
            make_component(loc=m, scale=s)
        )

        y = tf.squeeze(y_true, axis=-1)
        logf = dist.log_prob(y)
        u = dist.cdf(y)
        u = tf.clip_by_value(u, 1e-6, 1.0 - 1e-6)
        u = tf.reshape(u, [-1, 1])
        B = tf.cast(tf.shape(u)[0], tf.float32)

        var = (kde_b ** 2.0) * tf.pow(B, -2.0 / 5.0)
        scale = tf.sqrt(var) * (tf.sqrt(3.0) / tf.constant(math.pi, tf.float32))

        uT = tf.transpose(u)
        pdf_main = _logistic_pdf(u, uT, scale)
        pdf_left = _logistic_pdf(u, -uT, scale)
        pdf_right = _logistic_pdf(u, 2.0 - uT, scale)
        pdf_mix = (pdf_main + pdf_left + pdf_right) / (3.0 * B)
        phi_u = tf.reduce_sum(pdf_mix, axis=1)

        loss = -tf.reduce_mean(logf + tf.math.log(phi_u + eps))
        return loss
    return qrt_loss


def compile_with_qrt(model, learning_rate, kde_b=0.3,
                     distribution: str = "laplace"):
    model.optimizer = keras.optimizers.Adam(learning_rate)
    model.loss = qrt_loss_factory(kde_b=kde_b, distribution=distribution)
    model.compile(optimizer=model.optimizer, loss=model.loss)
    return model


# ============================================================================
# Callbacks
# ============================================================================

class RecordBestValNLL(keras.callbacks.Callback):
    """Record best validation NLL (recalibrated) and the training NLL at that epoch."""
    def __init__(self):
        super().__init__()
        self.best_val = np.inf
        self.best_epoch = None
        self.train_nll_at_val_best = None

    def on_epoch_end(self, epoch, logs=None):
        v = float(logs.get("val_loss", np.inf))
        if v < self.best_val:
            self.best_val = v
            self.best_epoch = epoch + 1
            self.train_nll_at_val_best = float(logs.get("loss", np.nan))


class StopWhenTrainMatches(keras.callbacks.Callback):
    """Halt immediately when train loss first reaches ``target``."""
    def __init__(self, target, tol=0.0):
        super().__init__()
        self.target = float(target)
        self.tol = float(tol)
        self.hit = None

    def on_epoch_end(self, epoch, logs=None):
        tr = float((logs or {}).get("loss", np.inf))
        if tr <= self.target + self.tol:
            self.hit = epoch + 1
            self.model.stop_training = True
            print(f"[Stopping Criteria] epoch={self.hit} "
                  f"train={tr:.6f} target={self.target:.6f}")


class OptunaPruningCallback(keras.callbacks.Callback):
    """Report val_loss to an Optuna trial every epoch and stop training
    if the trial should be pruned.

    Why a custom callback instead of ``optuna.integration.TFKerasPruningCallback``:
    the integration module is packaged separately in Optuna >= 3 and
    raising ``optuna.TrialPruned`` from inside a Keras callback does not
    propagate cleanly through ``model.fit``.  We instead set a flag;
    the caller checks it after ``fit()`` and re-raises ``TrialPruned``
    so Optuna correctly marks the trial as pruned (not failed/completed).
    """

    def __init__(self, trial, monitor: str = "val_loss"):
        super().__init__()
        self.trial = trial
        self.monitor = monitor
        self.pruned = False

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None or not np.isfinite(current):
            return
        self.trial.report(float(current), step=epoch)
        if self.trial.should_prune():
            self.pruned = True
            self.model.stop_training = True


# ============================================================================
# Public API
# ============================================================================

def train(
    train_df,
    val_df,
    features,
    numeric_features,
    target,
    n_trials=50,
    seed=42,
    qq_out_dir: Path | None = None,
    saved_hparams: dict | None = None,
    fixed_params: dict | None = None,
):
    """
    Full MDN training pipeline: data scaling, Optuna HPO (QRT loss),
    then final retraining on train+val.

    Parameters
    ----------
    train_df, val_df : DataFrames
    features : list of str
        All feature column names (order preserved in the input tensor).
    numeric_features : list of str
        Subset to MinMax-scale (e.g., Temperature_diff, Precipitation_diff,
        Nber_fatalities_diff).  Other columns pass through.
    target : str
    n_trials : int
    seed : int
    qq_out_dir : Path or None
        If given, a PIT Q-Q plot per trial is saved under this directory
        for HPO diagnostic review.
    saved_hparams : dict or None
        If provided, Optuna HPO is SKIPPED and the final retrain uses
        these hyperparameters directly.  Must contain every key that
        HPO normally persists: ``n_hidden``, ``neurons``, ``dropout``,
        ``n_components``, ``l2_reg_v1``, ``l2_reg_v2``,
        ``learning_rate``, ``kde_b``, ``batch_size``, and
        ``target_train_nll`` (the StopWhenTrainMatches target).  This
        is the reproducibility path: reload ``best_hparams.json`` and
        rebuild the trained model without re-running HPO.
    fixed_params : dict or None
        Hyperparameters held fixed during the Optuna search (e.g.
        ``{"n_components": 1}`` for the single-Laplace (K = 1) comparison
        model).  Every other hyperparameter is searched as usual.

    Returns
    -------
    dict with keys:
        'model'   -- final trained Keras model
        'scaler'  -- fitted MinMaxScaler
        'features', 'numeric_features', 'target'
        'best_params' -- dict of best Optuna hyperparameters
                         (includes the persisted ``kde_b`` and
                         ``target_train_nll`` for downstream refits).
    """
    setup_seed(seed)
    study = None
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # ---- Data prep ----
    scaler = MinMaxScaler()
    xtr = train_df[features].copy()
    xva = val_df[features].copy()

    if numeric_features:
        xtr[numeric_features] = scaler.fit_transform(xtr[numeric_features])
        xva[numeric_features] = scaler.transform(xva[numeric_features])

    X_train = xtr.to_numpy().astype('float32')
    X_valid = xva.to_numpy().astype('float32')

    y_train = train_df[target].to_numpy().astype('float32')
    y_valid = val_df[target].to_numpy().astype('float32')

    # ---- Optuna objective ----
    def objective(trial):
        setup_seed(seed)

        fx = fixed_params or {}

        def _s(name, fn, *a, **k):
            if name in fx:
                trial.set_user_attr(f"fixed_{name}", fx[name])
                return fx[name]
            return fn(name, *a, **k)

        n_hidden = _s('n_hidden', trial.suggest_int, 1, 4)
        neurons = _s('neurons', trial.suggest_int, 64, 768, step=64)
        drop_rate = _s('dropout', trial.suggest_float, 0.0, 0.3)
        n_components = _s('n_components', trial.suggest_int, 2, 4)
        l2_reg_v1 = _s('l2_reg_v1', trial.suggest_float, 1e-5, 1e-2, log=True)
        l2_reg_v2 = _s('l2_reg_v2', trial.suggest_float, 1e-5, 1e-1, log=True)
        learning_rate = _s('learning_rate', trial.suggest_float, 1e-5, 5e-4, log=True)
        kde_b = _s('kde_b', trial.suggest_float, 0.2, 0.5)
        batch_size = _s('batch_size', trial.suggest_categorical, [32, 64, 128])

        model = build_mdn(
            n_features=X_train.shape[1],
            n_hidden=n_hidden, neurons=neurons, n_components=n_components,
            drop_rate=drop_rate, l2_reg_v1=l2_reg_v1, l2_reg_v2=l2_reg_v2,
            learning_rate=learning_rate,
        )
        model = compile_with_qrt(model, learning_rate=learning_rate, kde_b=kde_b)

        rec_cb = RecordBestValNLL()
        # Tightened patience so stale trials don't hog the GPU.  Combined
        # with the Optuna pruner below, bad trials typically stop in
        # < 30 epochs.
        es = keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min",
            patience=15, restore_best_weights=True, verbose=0,
        )
        # Optuna-side pruning: report val_loss each epoch; if the trial
        # is below the median of other trials at the same step (or if
        # the Hyperband algorithm decides to kill it), ``stop_training``
        # is set and we re-raise ``TrialPruned`` after ``fit()``.
        prune_cb = OptunaPruningCallback(trial, monitor="val_loss")

        hist = model.fit(
            X_train, y_train,
            validation_data=(X_valid, y_valid),
            epochs=150, batch_size=batch_size,
            shuffle=False,
            callbacks=[rec_cb, es, prune_cb],
            verbose=0,
        )

        if prune_cb.pruned:
            # Re-raise so Optuna marks the trial as pruned rather than
            # treating the partial result as a completed trial.
            print(f"[Trial {trial.number}] PRUNED by Optuna at epoch "
                  f"{len(hist.history.get('val_loss', []))}")
            raise optuna.TrialPruned()

        val_hist = hist.history.get("val_loss", [])
        best_idx = int(np.argmin(val_hist)) if len(val_hist) else -1
        best_val_nll = float(val_hist[best_idx]) if best_idx >= 0 else float("nan")

        # Diagnostics: MMD on validation + (optional) PIT Q-Q save
        params_val = model.predict(X_valid, verbose=0)
        k = params_val.shape[1] // 3
        a = params_val[:, :k]
        m = params_val[:, k:2 * k]
        s = params_val[:, 2 * k:3 * k]
        dist_val = tfd.MixtureSameFamily(
            tfd.Categorical(probs=tf.convert_to_tensor(a, tf.float32)),
            tfd.Laplace(loc=tf.convert_to_tensor(m, tf.float32),
                        scale=tf.convert_to_tensor(s, tf.float32))
        )
        u_val = np.clip(
            dist_val.cdf(tf.convert_to_tensor(y_valid.reshape(-1), tf.float32)).numpy(),
            1e-6, 1 - 1e-6,
        )
        val_mmd = mmd2_biased_np(u_val)

        if qq_out_dir is not None:
            save_pit_qq(u_val,
                        f"Trial {trial.number} — val PIT Q-Q",
                        Path(qq_out_dir) / f"trial_{trial.number:04d}.png")

        trial.set_user_attr("best_epoch", int(rec_cb.best_epoch)
                             if rec_cb.best_epoch else None)
        trial.set_user_attr("train_nll_at_val_best",
                            float(rec_cb.train_nll_at_val_best)
                            if rec_cb.train_nll_at_val_best is not None
                            else float("nan"))
        trial.set_user_attr("kde_b", float(kde_b))

        print(f"[Trial {trial.number}] best_epoch={rec_cb.best_epoch}")
        print(f"[Trial {trial.number}] best_val_NLL(QRT)={best_val_nll:.6g}   "
              f"val_MMD={val_mmd:.6g}")
        print(f"[Trial {trial.number}] train_NLL_at_val_best(QRT)="
              f"{rec_cb.train_nll_at_val_best:.6g}")
        print(f"[Trial {trial.number}] params={ {**fx, **trial.params} }")

        return best_val_nll

    # ---- HPO OR load saved hyperparameters -------------------------
    if saved_hparams is not None:
        required = ['n_hidden', 'neurons', 'dropout', 'n_components',
                    'l2_reg_v1', 'l2_reg_v2', 'learning_rate',
                    'kde_b', 'batch_size', 'target_train_nll']
        missing = [k for k in required if k not in saved_hparams]
        if missing:
            raise KeyError(
                f"saved_hparams missing required keys: {missing}")
        best_params = {
            'n_hidden':      int(saved_hparams['n_hidden']),
            'neurons':       int(saved_hparams['neurons']),
            'dropout':       float(saved_hparams['dropout']),
            'n_components':  int(saved_hparams['n_components']),
            'l2_reg_v1':     float(saved_hparams['l2_reg_v1']),
            'l2_reg_v2':     float(saved_hparams['l2_reg_v2']),
            'learning_rate': float(saved_hparams['learning_rate']),
            'batch_size':    int(saved_hparams['batch_size']),
        }
        kde_b = float(saved_hparams['kde_b'])
        target_nll = float(saved_hparams['target_train_nll'])
        best_val_loss_for_info = float('nan')
        best_epoch_for_info = saved_hparams.get('best_epoch')
        print("[HPO] skipped -- using saved hyperparameters "
              "(reproducibility path).")
        print(f"  Params:  {best_params}")
        print(f"  kde_b:   {kde_b}")
        print(f"  target train-NLL (StopWhenTrainMatches): {target_nll}")
        protocol = ("Simple MDN: saved-hparams retrain on train+val "
                    "(no Optuna).")
    else:
        # ---- Run HPO with pruning ----
        # TPE + MedianPruner gives the classic "kill trials below median
        # at the same step" behaviour.  Settings chosen to let TPE do
        # its exploration for the first 5 trials before pruning activates,
        # to wait 15 epochs before any pruning check (so warm-up is
        # protected), and to check every 5 epochs afterwards.
        sampler = optuna.samplers.TPESampler(seed=seed)
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=15, interval_steps=5,
        )
        study = optuna.create_study(
            direction='minimize', sampler=sampler, pruner=pruner,
        )
        study.optimize(objective, n_trials=n_trials,
                         show_progress_bar=True)

        n_pruned = sum(1 for t in study.trials
                       if t.state == optuna.trial.TrialState.PRUNED)
        n_completed = sum(1 for t in study.trials
                          if t.state == optuna.trial.TrialState.COMPLETE)
        print(f" [HPO] Completed: {n_completed}  Pruned: {n_pruned}  "
              f"Total: {len(study.trials)}")
        best = study.best_trial
        print(f" [HPO] Best trial #{best.number}: "
              f"val_NLL(QRT)={best.value:.6g}")
        print("Best params:", best.params)
        best_params = {**(fixed_params or {}), **dict(best.params)}
        kde_b = float(best.user_attrs.get("kde_b", 0.3))
        target_nll = float(best.user_attrs["train_nll_at_val_best"])
        best_val_loss_for_info = float(best.value)
        best_epoch_for_info = (
            int(best.user_attrs["best_epoch"])
            if best.user_attrs.get("best_epoch") else None
        )
        protocol = ("Original simple MDN: Optuna + "
                    "StopWhenTrainMatches on train+val")

    # ---- Final model: retrain on train+val --------------------------
    setup_seed(seed)
    print("[Final] Retraining from scratch with winner hyperparameters (QRT).")

    final_model = build_mdn(
        n_features=X_train.shape[1],
        n_hidden=best_params['n_hidden'],
        neurons=best_params['neurons'],
        n_components=best_params['n_components'],
        drop_rate=best_params['dropout'],
        l2_reg_v1=best_params['l2_reg_v1'],
        l2_reg_v2=best_params['l2_reg_v2'],
        learning_rate=best_params['learning_rate'],
    )
    final_model = compile_with_qrt(
        final_model,
        learning_rate=best_params['learning_rate'],
        kde_b=kde_b,
    )

    X_trval = np.vstack([X_train, X_valid]).astype('float32')
    y_trval = np.concatenate([y_train, y_valid]).astype('float32')

    stopping_cb = StopWhenTrainMatches(target_nll)

    final_model.fit(
        X_trval, y_trval,
        epochs=600, batch_size=best_params['batch_size'],
        shuffle=False,
        callbacks=[stopping_cb],
        verbose=1,
    )

    # Persist HPO metadata alongside the hparams so downstream scripts
    # can reuse the discovered epoch + target.
    persisted_params = {
        **best_params,
        'target_train_nll': target_nll,
        'kde_b': kde_b,
    }
    training_info = {
        "best_epoch": best_epoch_for_info,
        "best_val_loss": best_val_loss_for_info,
        "train_nll_at_val_best": target_nll,
        "protocol": protocol,
    }

    return {
        'model': final_model,
        'scaler': scaler,
        'features': features,
        'numeric_features': numeric_features,
        'target': target,
        'best_params': persisted_params,
        'study': study,
        'training_info': training_info,
    }


def predict(artifacts, test_df):
    """
    Predict mixture parameters on new data.

    Parameters
    ----------
    artifacts : dict
        Output of ``train()`` or ``load_artifacts()``.
    test_df : DataFrame

    Returns
    -------
    params : np.ndarray, shape (n, 3*K)
        Concatenation of [alpha, mu, sigma] for K components.
    """
    model = artifacts['model']
    scaler = artifacts['scaler']
    features = artifacts['features']
    numeric_features = artifacts['numeric_features']

    xte = test_df[features].copy()
    if numeric_features:
        xte[numeric_features] = scaler.transform(xte[numeric_features])
    X_test = xte.to_numpy().astype('float32')

    params = model.predict(X_test, verbose=0)
    return params


# ============================================================================
# Loading the shipped model
# ============================================================================

def _posix_paths(fn):
    """Wrap a Keras saving_lib state function so archive paths use '/'."""
    def wrapped(trackable, weights_store, assets_store, inner_path, *args, **kwargs):
        return fn(trackable, weights_store, assets_store,
                  inner_path.replace("\\", "/"), *args, **kwargs)
    return wrapped


def save_mdn_model(model, path):
    r"""Save a ``.keras`` archive that loads on every operating system.

    Keras 2.15 builds the internal path of each layer with the OS separator,
    so an archive written on Windows stores its weights under ``layers\dense``
    and cannot be read on Linux or macOS.  Paths are written with ``/`` here,
    as Keras does on Linux and macOS.
    """
    from keras.src.saving import saving_lib

    original = saving_lib._save_state
    saving_lib._save_state = _posix_paths(original)
    try:
        model.save(path)
    finally:
        saving_lib._save_state = original


def load_mdn_model(path):
    r"""Load a ``.keras`` MDN archive on any operating system.

    Mirror of :func:`save_mdn_model`: on Windows, Keras 2.15 looks weights up
    under ``layers\dense`` while archives written on Linux / macOS (and by
    ``save_mdn_model``) store them under ``layers/dense``.  Paths are
    normalised to ``/``; archives written on Windows by plain ``model.save``
    (``\`` paths) are still found.
    """
    from keras.src.saving import saving_lib

    orig_load, orig_get = saving_lib._load_state, saving_lib.H5IOStore.get

    def get(self, inner_path):
        found = orig_get(self, inner_path)
        if not found and inner_path:
            found = orig_get(self, inner_path.replace("/", "\\"))
        return found

    saving_lib._load_state = _posix_paths(orig_load)
    saving_lib.H5IOStore.get = get
    try:
        return keras.models.load_model(
            path, compile=False, custom_objects={"nnelu": nnelu})
    finally:
        saving_lib._load_state = orig_load
        saving_lib.H5IOStore.get = orig_get


def load_artifacts(model_dir):
    """Load the trained MDN plus its feature scaler and feature list."""
    import json
    import pickle

    model_dir = Path(model_dir)
    with open(model_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(model_dir / "features.json", encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "model": load_mdn_model(model_dir / "model.keras"),
        "scaler": scaler,
        "features": meta["features"],
        "numeric_features": meta.get("numeric_features", []),
    }

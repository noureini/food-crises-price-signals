"""
Optional -- select the winning trial of a hyperparameter search.

This is the selection step used for the paper.  It parses the log written by
``train_mdn.py`` during the Optuna search (``<out-dir>/mdn_h1/hpo.log``),
computes the Pareto frontier of the trials in (validation NLL, validation MMD
of the PIT values) -- both minimised -- prints it, and writes the chosen
trial's hyperparameters, including the ``target_train_nll`` used by the final
refit, to a JSON file.  By default the chosen trial is the knee point of the
frontier (closest to the utopia corner after min-max scaling); ``--trial N``
selects a trial explicitly.  The paper's model is Optuna trial 94.

Workflow (see README, "Retraining the model"):

    # 1. search (100 trials; writes models_hpo/mdn_h1/hpo.log)
    uv run python scripts/model/train_mdn.py --n-trials 100 --out-dir models_hpo
    # 2. select
    uv run python scripts/model/select_hpo_winner.py --log models_hpo/mdn_h1/hpo.log
    uv run python scripts/model/select_hpo_winner.py --log models_hpo/mdn_h1/hpo.log --write-hparams --trial 94
    # 3. final refit in a fresh process, with the selected hyperparameters
    uv run python scripts/model/train_mdn.py --skip-hpo --hparams-path models_hpo/mdn_h1/selected_hparams.json --out-dir models_retrained
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


TRIAL_EPOCH_RE = re.compile(r"\[Trial\s+(\d+)\]\s+best_epoch=(\d+)")
TRIAL_NLL_RE = re.compile(
    r"\[Trial\s+(\d+)\]\s+best_val_NLL\(QRT\)=(-?\d+\.?\d*(?:[eE][+-]?\d+)?)"
    r"\s+val_MMD=(-?\d+\.?\d*(?:[eE][+-]?\d+)?)"
)
TRIAL_TRAIN_NLL_RE = re.compile(
    r"\[Trial\s+(\d+)\]\s+train_NLL_at_val_best\(QRT\)="
    r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)"
)
TRIAL_PARAMS_RE = re.compile(r"\[Trial\s+(\d+)\]\s+params=(\{.*\})")


@dataclass
class Trial:
    number: int
    best_epoch: int | None
    val_nll: float
    val_mmd: float
    train_nll_at_val_best: float | None
    params: dict

    def as_display(self) -> str:
        p = self.params
        return (
            f"  Trial {self.number:>3}  "
            f"NLL = {self.val_nll:+.5f}  MMD = {self.val_mmd:.5f}  "
            f"K={p.get('n_components')} n_hidden={p.get('n_hidden')} "
            f"neurons={p.get('neurons')} drop={p.get('dropout'):.3f} "
            f"kde_b={p.get('kde_b'):.3f} lr={p.get('learning_rate'):.2e}"
        )


def parse_log(path: Path) -> list[Trial]:
    text = path.read_text(encoding="utf-8", errors="replace")
    epochs: dict[int, int] = {}
    for m in TRIAL_EPOCH_RE.finditer(text):
        epochs[int(m.group(1))] = int(m.group(2))
    nlls: dict[int, tuple[float, float]] = {}
    for m in TRIAL_NLL_RE.finditer(text):
        nlls[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    train_nlls: dict[int, float] = {}
    for m in TRIAL_TRAIN_NLL_RE.finditer(text):
        train_nlls[int(m.group(1))] = float(m.group(2))
    params: dict[int, dict] = {}
    for m in TRIAL_PARAMS_RE.finditer(text):
        try:
            params[int(m.group(1))] = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError) as e:
            print(f"  warning: could not parse params for trial "
                  f"{m.group(1)}: {e}", file=sys.stderr)
    trials: list[Trial] = []
    for n, (nll, mmd) in sorted(nlls.items()):
        if n not in params:
            continue
        trials.append(Trial(
            number=n,
            best_epoch=epochs.get(n),
            val_nll=nll,
            val_mmd=mmd,
            train_nll_at_val_best=train_nlls.get(n),
            params=params[n],
        ))
    return trials


def pareto_front(trials: list[Trial]) -> list[Trial]:
    """Return the subset of trials that are non-dominated in
    (val_NLL, val_MMD) space.  Both metrics are minimised."""
    front: list[Trial] = []
    for a in trials:
        dominated = False
        for b in trials:
            if b is a:
                continue
            if (b.val_nll <= a.val_nll and b.val_mmd <= a.val_mmd
                    and (b.val_nll < a.val_nll or b.val_mmd < a.val_mmd)):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda t: (t.val_nll, t.val_mmd))
    return front


def knee_point(front: list[Trial]) -> Trial:
    """Knee point on a 2D Pareto frontier: after min-max normalising
    both axes in [0,1], pick the point closest to the utopia corner
    (0, 0) by Euclidean distance.  With only one point on the
    frontier this returns that point."""
    if len(front) == 1:
        return front[0]
    nlls = [t.val_nll for t in front]
    mmds = [t.val_mmd for t in front]
    nll_lo, nll_hi = min(nlls), max(nlls)
    mmd_lo, mmd_hi = min(mmds), max(mmds)
    nll_rng = max(nll_hi - nll_lo, 1e-12)
    mmd_rng = max(mmd_hi - mmd_lo, 1e-12)
    best = None
    best_d = float("inf")
    for t in front:
        nn = (t.val_nll - nll_lo) / nll_rng
        mm = (t.val_mmd - mmd_lo) / mmd_rng
        d = (nn * nn + mm * mm) ** 0.5
        if d < best_d:
            best_d, best = d, t
    return best


def write_hparams(trial: Trial, out_path: Path) -> None:
    # Same format as train_mdn.py's best_hparams.json.  Include
    # kde_b + target_train_nll so the "skip HPO" code path finds
    # everything it needs.
    payload = dict(trial.params)
    if trial.train_nll_at_val_best is not None:
        payload["target_train_nll"] = trial.train_nll_at_val_best
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n",
                            encoding="utf-8")
    print(f"\n  Wrote hyperparameters to {out_path}")
    print(f"  Refit:  uv run python scripts/model/train_mdn.py --skip-hpo "
          f"--hparams-path {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, type=Path,
                       help="Path to the captured HPO stdout log.")
    ap.add_argument("--write-hparams", action="store_true",
                       help="Write the chosen trial's hyperparameters "
                            "to --hparams-path.")
    ap.add_argument("--trial", type=int, default=None,
                       help="Choose this Optuna trial number.  "
                            "Default: the knee point on the (NLL, "
                            "MMD) Pareto frontier.")
    ap.add_argument("--pareto-knee", action="store_true",
                       help="Explicitly request the knee-point winner "
                            "(same as omitting --trial).")
    ap.add_argument("--hparams-path", type=Path, default=None,
                       help="Destination JSON (default: selected_hparams.json "
                            "next to the log).")
    args = ap.parse_args()

    if not args.log.exists():
        print(f"  error: HPO log not found at {args.log}",
              file=sys.stderr)
        return 2

    trials = parse_log(args.log)
    print(f"\n  Parsed {len(trials)} completed trials from {args.log}")
    if not trials:
        print("  error: no trials parsed; check log format",
              file=sys.stderr)
        return 2

    # Overall top-5 by NLL (diagnostic)
    nll_sorted = sorted(trials, key=lambda t: t.val_nll)
    print(f"\n  ── Top 5 by val_NLL ──────────────────────────────")
    for t in nll_sorted[:5]:
        print(t.as_display())

    # Overall top-5 by MMD (diagnostic)
    mmd_sorted = sorted(trials, key=lambda t: t.val_mmd)
    print(f"\n  ── Top 5 by val_MMD ──────────────────────────────")
    for t in mmd_sorted[:5]:
        print(t.as_display())

    # Pareto frontier
    front = pareto_front(trials)
    print(f"\n  ── Pareto frontier "
          f"(NLL-MMD, both minimised) ──  ({len(front)} trials)")
    for t in front:
        print(t.as_display())

    knee = knee_point(front)
    print(f"\n  Knee-point winner (Pareto-normalised closest to "
          f"utopia): Trial {knee.number}")
    print(knee.as_display())

    # Selection
    if args.trial is not None:
        chosen = next((t for t in trials if t.number == args.trial),
                        None)
        if chosen is None:
            print(f"  error: --trial {args.trial} not found in log",
                  file=sys.stderr)
            return 2
    else:
        chosen = knee

    print(f"\n  Chosen: Trial {chosen.number}")
    print(chosen.as_display())

    if args.write_hparams:
        write_hparams(chosen, args.hparams_path
                      or args.log.parent / "selected_hparams.json")
    else:
        print("\n  Dry-run: add --write-hparams to apply the "
              "selection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Reproduce every figure and table of the paper and its SI Appendix.

    python reproduce.py                          # data -> analysis -> comparison -> tables -> verify
    python reproduce.py --retrain                # also retrain the main MDN before the analysis
    python reproduce.py --stage data             # run a single stage
    python reproduce.py --stage analysis --from 26   # resume the analysis at step 26
    python reproduce.py --stage verify           # only compare outputs/ with reference/
    python reproduce.py --jobs 8                 # run up to 8 comparison steps in parallel

Stages
------
data        Build the market-month panel from data/raw and data/interim, engineer
            features, split train / validation / test (2003-2025).
model       (only with --retrain) Refit the main MDN with the shipped
            hyperparameters into models_retrained/mdn_h1/ and run the analysis
            with that model.  By default the trained model shipped in
            models/mdn_h1/ is used.
analysis    Run scripts/analysis/01..31: density forecasts and signals, figures,
            market- and admin2-level tables, coverage, crisis typology and the
            region-level household design.
comparison  Run scripts/analysis/32..34 with the trained comparison networks in
            models/comparison/ (SI S22-S24).  Skipped, with a message, when that
            folder is absent.  Its 14 steps (one per comparison model, then 33
            and 34) are independent; --jobs N runs up to N of them at once (one
            CPU core and about 1 GB of RAM each).
tables      Write the LaTeX tables of the region-level design and the SI
            (scripts/analysis/35..36).
verify      Compare the regenerated tables (and the data behind each figure) with
            the versions in the paper (reference/); writes
            outputs/verification_report.md.

Every exhibit is written under its number in the paper (outputs/figures/Fig1_*,
outputs/tables/TableS7_*, ...).  Every step runs in a fresh Python process with
the determinism settings below; its log is written to outputs/logs/<step>.log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sahel_signals.paper import (  # noqa: E402
    ANALYSIS_STEPS, COMPARISON_ENV, COMPARISON_MODEL_DIR, COMPARISON_STEPS, DATA_STEPS,
    MODEL_STEPS, TABLE_STEPS)
from sahel_signals.verify import verify  # noqa: E402

# Determinism: read by TensorFlow / BLAS at import time, so they are set in
# the environment of every child process rather than inside the scripts.
DETERMINISM_ENV = {
    "PYTHONHASHSEED": "42",
    "TF_DETERMINISTIC_OPS": "1",
    "TF_CUDNN_DETERMINISTIC": "1",
    "TF_ENABLE_ONEDNN_OPTS": "0",
    "TF_CPP_MIN_LOG_LEVEL": "2",
    "CUDA_VISIBLE_DEVICES": "-1",       # CPU only: the paper's results are CPU results
    "USE_GPU": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "PYTHONUNBUFFERED": "1",            # stream logs as the step runs
}


EXTRA_ENV: dict[str, str] = {}
STAGES = ["all", "data", "model", "analysis", "comparison", "tables", "verify"]


def run_step(step: str, log_dir: Path) -> float:
    script, *args = step.split()
    stem = Path(script).stem
    if args:                               # several calls of one script (step 32)
        stem += "_" + "-".join(args)[:60]
    log_path = log_dir / (stem + ".log")
    env = {**os.environ, **DETERMINISM_ENV, "SAHEL_SIGNALS_ROOT": str(ROOT), **EXTRA_ENV}
    print(f"  > {script} {' '.join(args)}".rstrip(), flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, str(ROOT / script), *args],
                              cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print("\n".join("      " + line for line in tail))
        raise SystemExit(f"Step failed ({script}, exit {proc.returncode}); "
                         f"see {log_path.relative_to(ROOT)}")
    print(f"    done in {dt:,.0f} s", flush=True)
    return dt


def run_steps(steps: list[str], log_dir: Path, jobs: int = 1) -> None:
    """Run independent steps, up to `jobs` at a time; results do not depend on `jobs`."""
    if jobs <= 1:
        for s in steps:
            run_step(s, log_dir)
        return
    with ThreadPoolExecutor(min(jobs, len(steps))) as ex:
        for f in [ex.submit(run_step, s, log_dir) for s in steps]:
            f.result()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--retrain", action="store_true",
                    help="refit the main MDN into models_retrained/ and use it for the analysis")
    ap.add_argument("--from", dest="start", type=int, default=1,
                    help="first analysis step to run (e.g. 26)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="run up to N comparison steps (32-34) in parallel (default 1)")
    args = ap.parse_args()

    if args.retrain or args.stage == "model":
        EXTRA_ENV["SAHEL_SIGNALS_MODELS_DIR"] = str(ROOT / "models_retrained")

    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stages = (["data"] + (["model"] if args.retrain else [])
              + ["analysis", "comparison", "tables", "verify"]
              if args.stage == "all" else [args.stage])

    t0 = time.time()
    for stage in stages:
        print(f"\n== {stage} ==", flush=True)
        if stage == "data":
            for s in DATA_STEPS:
                run_step(s, log_dir)
        elif stage == "model":
            for s in MODEL_STEPS:
                run_step(s, log_dir)
        elif stage == "analysis":
            for s in ANALYSIS_STEPS:
                if int(Path(s.split()[0]).name[:2]) >= args.start:
                    run_step(s, log_dir)
        elif stage == "comparison":
            if not (ROOT / COMPARISON_MODEL_DIR).is_dir():
                print(f"  skipped: {COMPARISON_MODEL_DIR}/ not found (SI S22-S24 need the "
                      "trained comparison networks; see README)")
                continue
            EXTRA_ENV.update(COMPARISON_ENV)
            run_steps(COMPARISON_STEPS, log_dir, args.jobs)
        elif stage == "tables":
            for s in TABLE_STEPS:
                run_step(s, log_dir)
        elif stage == "verify":
            ok = verify(ROOT)
            if not ok and args.stage == "verify":
                raise SystemExit(1)
    print(f"\nFinished in {(time.time() - t0) / 60:,.1f} min.")


if __name__ == "__main__":
    main()

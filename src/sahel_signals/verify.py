"""Compare regenerated exhibits with the versions in the paper (``reference/``).

* LaTeX tables: every number is compared with the reference one.  A table is
  ``identical`` if the text matches exactly, ``within rounding`` if every
  number differs by at most one unit in its last printed digit, and
  ``DIFFERENT`` otherwise.
* Figures and CSV files: images are not compared byte-for-byte (PDF/PNG files
  embed timestamps and font subsets); instead the CSV files holding the data
  plotted in each figure are compared numerically: per column, the largest
  absolute difference must not exceed 1e-4 times the largest reference value
  (float32 neural-network inference differs in the last bits across CPUs and
  operating systems).
* Exhibits that need the comparison models (SI S22-S24) are reported as
  ``not run`` when ``models/comparison/`` is absent.

The report is written to ``outputs/verification_report.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.paper import COMPARISON_MODEL_DIR, FIGURES, TABLES

NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")
RTOL = 1e-4   # figure data: |new - reference| <= RTOL x max|reference| per column


def _clean_tex(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        lines.append(re.sub(r"\s+", " ", s))
    return lines


def compare_tex(new: Path, ref: Path) -> tuple[str, str]:
    a, b = _clean_tex(new.read_text(encoding="utf-8")), _clean_tex(ref.read_text(encoding="utf-8"))
    if a == b:
        return "identical", ""
    ta, tb = "\n".join(a), "\n".join(b)
    if NUM.sub("#", ta) != NUM.sub("#", tb):
        return "DIFFERENT", "text/layout differs"
    worst = 0.0
    for x, y in zip(NUM.findall(ta), NUM.findall(tb)):
        if x == y:
            continue
        decimals = len(y.split(".")[1]) if "." in y and "e" not in y.lower() else 0
        try:
            d = abs(float(x.replace(",", "")) - float(y.replace(",", "")))
        except ValueError:
            return "DIFFERENT", f"{x} vs {y}"
        tol = 1.01 * 10 ** (-decimals)
        if d > tol:
            return "DIFFERENT", f"{x} (new) vs {y} (reference)"
        worst = max(worst, d)
    return "within rounding", f"max deviation {worst:g} (last printed digit)"


def compare_csv(new: Path, ref: Path) -> tuple[str, str]:
    a, b = pd.read_csv(new), pd.read_csv(ref)
    extra = [c for c in a.columns if c not in b.columns]
    if extra and len(a) == len(b) and all(c in a.columns for c in b.columns):
        status, detail = compare_csv_frames(a[list(b.columns)], b)
        return status, (detail + "; " if detail else "") + f"extra columns {extra} not compared"
    return compare_csv_frames(a, b)


def compare_csv_frames(a: pd.DataFrame, b: pd.DataFrame) -> tuple[str, str]:
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "DIFFERENT", f"shape {a.shape} vs {b.shape}"
    worst = 0.0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            if not np.array_equal(np.isnan(xa), np.isnan(ya)):
                return "DIFFERENT", f"missing values differ in '{c}'"
            m = ~np.isnan(xa)
            if not m.any():
                continue
            diff = float(np.max(np.abs(xa[m] - ya[m])))
            scale = max(float(np.max(np.abs(ya[m]))), 1.0e-12)
            if diff > RTOL * scale:
                return "DIFFERENT", f"column '{c}': max |diff| {diff:.2e} (column scale {scale:.2g})"
            worst = max(worst, diff / scale)
        elif not x.astype(str).equals(y.astype(str)):
            return "DIFFERENT", f"column '{c}' differs"
    if worst == 0:
        return "identical", ""
    return "within tolerance", f"max |diff| = {worst:.1e} x column scale"


def compare_neighbours(new: Path, ref: Path) -> tuple[str, str]:
    """Nearest-neighbour list: markets at equal distance (twelve markets share
    coordinates with another) may come in any order, so ties are sorted."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    status, detail = compare_csv(new, ref)
    if status != "DIFFERENT":
        return status, detail
    cols = [c for c in a.columns if c not in ("nn_rank", "dst_market")]
    key = ["src_market", "distance_km", "dst_country"]
    status, detail = compare_csv_frames(a[cols].sort_values(key, ignore_index=True),
                                        b[cols].sort_values(key, ignore_index=True))
    if status == "DIFFERENT":
        return status, detail
    n = int((a.dst_market != b.dst_market).sum())
    return "within tolerance", f"{n} neighbours differ only among markets at equal distance"


def _compare(new: Path, ref: Path) -> tuple[str, str]:
    if new.suffix == ".tex":
        return compare_tex(new, ref)
    if new.name == "market_nearest_neighbors.csv":
        return compare_neighbours(new, ref)
    return compare_csv(new, ref)


def verify(root: Path) -> bool:
    out, ref = root / "outputs", root / "reference"
    have_models = (root / COMPARISON_MODEL_DIR).is_dir()
    rows = []
    for ex in TABLES:
        new, old = out / ex.source, ref / ex.source
        if ex.needs_comparison_models and not have_models:
            rows.append((ex.label, ex.source, "not run", f"needs {COMPARISON_MODEL_DIR}/"))
        elif not new.exists():
            rows.append((ex.label, ex.source, "MISSING", "not produced"))
        elif not old.exists():
            rows.append((ex.label, ex.source, "no reference", ""))
        else:
            rows.append((ex.label, ex.source, *_compare(new, old)))
    for ex in FIGURES:
        if not (out / (ex.source + ".pdf")).exists():
            rows.append((ex.label, ex.source + ".pdf", "MISSING", "not produced"))
            continue
        if not ex.data:
            rows.append((ex.label, ex.source + ".pdf", "produced", "no tabular data to compare"))
        for d in ex.data:
            new, old = out / d, ref / d
            if not new.exists():
                rows.append((ex.label, d, "MISSING", "not produced"))
            elif not old.exists():
                rows.append((ex.label, d, "no reference", ""))
            else:
                rows.append((ex.label, d, *_compare(new, old)))

    ok = all(not r[2].startswith(("MISSING", "DIFFERENT")) for r in rows)
    lines = ["# Verification report", "",
             "Regenerated exhibits compared with the versions in the paper (`reference/`).", "",
             "| Exhibit | File | Status | Detail |", "|---|---|---|---|"]
    lines += [f"| {a} | `{b}` | {c} | {d} |" for a, b, c, d in rows]
    lines += ["", f"**Overall: {'PASS' if ok else 'FAIL'}**", ""]
    report = out / "verification_report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")

    width = max(len(r[1]) for r in rows)
    for a, b, c, d in rows:
        print(f"  {a:<10} {b:<{width}}  {c:<16} {d}")
    print(f"\n  Overall: {'PASS' if ok else 'FAIL'}  (report: outputs/verification_report.md)")
    return ok

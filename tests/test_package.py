"""Smoke tests for the replication package itself (fast; no pipeline run)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sahel_signals.config import load_config, project_root
from sahel_signals.paper import (ANALYSIS_STEPS, COMPARISON_STEPS, DATA_STEPS, FIGURES, TABLES,
                                  TABLE_STEPS)
from sahel_signals.verify import compare_tex

ROOT = project_root()


def test_every_pipeline_script_exists():
    for step in DATA_STEPS + ANALYSIS_STEPS + COMPARISON_STEPS + TABLE_STEPS:
        assert (ROOT / step.split()[0]).is_file(), step


def test_every_exhibit_is_produced_by_a_pipeline_step():
    analysis = {Path(s.split()[0]).name for s in ANALYSIS_STEPS + COMPARISON_STEPS + TABLE_STEPS}
    for ex in FIGURES + TABLES:
        assert ex.script in analysis, (ex.label, ex.script)


def test_exhibit_labels_are_unique_and_complete():
    labels = [ex.label for ex in FIGURES + TABLES]
    assert len(labels) == len(set(labels))
    expected = ({"Box 1", "Fig. 1", "Fig. 2", "Fig. 3", "Fig. 3 (out-of-sample)", "Fig. 4",
                 "Table 1", "Table 2A", "Table 2B", "Table 3"}
                | {f"Fig. S{i}" for i in (1, 2, 3, 4, 6, 7, 8, 9, 10)}   # S5 is a TikZ schematic
                | {f"Table S{i}" for i in range(1, 36)})
    assert set(labels) == expected


def test_reference_outputs_ship_with_the_repository():
    for ex in TABLES:
        if ex.label == "Table S2":      # rendered by this package, see README
            continue
        assert (ROOT / "reference" / ex.source).is_file(), ex.source


def test_shipped_model_loads_and_predicts():
    pytest.importorskip("tensorflow")
    from sahel_signals.models.mdn import load_artifacts

    cfg = load_config()
    art = load_artifacts(cfg.paths.models / "mdn_h1")
    assert art["model"].count_params() == 625_932
    assert len(art["features"]) == 33
    hp = json.loads((cfg.paths.models / "mdn_h1" / "best_hparams.json").read_text())
    K = hp["n_components"]
    out = art["model"].predict(np.zeros((3, len(art["features"])), dtype="float32"), verbose=0)
    assert out.shape == (3, 3 * K)
    np.testing.assert_allclose(out[:, :K].sum(axis=1), 1.0, rtol=1e-5)   # mixture weights
    assert (out[:, 2 * K:] > 0).all()                                     # Laplace scales


def test_compare_tex_rounding(tmp_path):
    ref = tmp_path / "ref.tex"
    new = tmp_path / "new.tex"
    ref.write_text("% header\n$+0.175$ & (0.060) \\\\\n", encoding="utf-8")
    new.write_text("$+0.175$ & (0.060) \\\\\n", encoding="utf-8")
    assert compare_tex(new, ref)[0] == "identical"
    new.write_text("$+0.176$ & (0.060) \\\\\n", encoding="utf-8")
    assert compare_tex(new, ref)[0] == "within rounding"
    new.write_text("$+0.180$ & (0.060) \\\\\n", encoding="utf-8")
    assert compare_tex(new, ref)[0] == "DIFFERENT"

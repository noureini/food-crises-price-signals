"""
Central configuration loader.

Reads YAML files from ``config/`` and resolves all paths relative to the
project root (the directory containing ``pyproject.toml``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT: Path | None = None


def project_root() -> Path:
    """Return the repository root (directory holding pyproject.toml and config/).

    Resolution order: the ``SAHEL_SIGNALS_ROOT`` environment variable, then
    the parents of this file (editable install, the default with ``uv sync``),
    then the parents of the current working directory.
    """
    global _PROJECT_ROOT
    if _PROJECT_ROOT is None:
        env = os.environ.get("SAHEL_SIGNALS_ROOT")
        candidates = [Path(env)] if env else []
        here = Path(__file__).resolve().parent
        cwd = Path.cwd().resolve()
        candidates += [here, *here.parents, cwd, *cwd.parents]
        for parent in candidates:
            if (parent / "pyproject.toml").exists() and (parent / "config").is_dir():
                _PROJECT_ROOT = parent
                break
        else:
            raise FileNotFoundError(
                "Cannot locate the repository root (pyproject.toml + config/). "
                "Run from inside the repository or set SAHEL_SIGNALS_ROOT.")
    return _PROJECT_ROOT


def _resolve_paths(obj, root: Path):
    """Recursively resolve string values in a dict to absolute Paths."""
    if isinstance(obj, dict):
        return {k: _resolve_paths(v, root) for k, v in obj.items()}
    if isinstance(obj, str):
        return root / obj
    return obj


def _dict_to_namespace(d: dict) -> SimpleNamespace:
    """Convert nested dicts to SimpleNamespace for dot-access."""
    ns = SimpleNamespace()
    for k, v in d.items():
        if isinstance(v, dict):
            setattr(ns, k, _dict_to_namespace(v))
        else:
            setattr(ns, k, v)
    return ns


class Config:
    """Container for all configuration."""

    def __init__(self):
        root = project_root()
        config_dir = root / "config"

        # Pin encoding to UTF-8: the YAMLs contain non-ASCII characters
        # (en-dashes, Greek letters in comments) that crash on Windows
        # where open() defaults to cp1252.  Fixes UnicodeDecodeError on
        # Python 3.14+ without relying on PYTHONUTF8=1.
        with open(config_dir / "paths.yaml", encoding="utf-8") as f:
            raw_paths = yaml.safe_load(f)
        self.paths = _dict_to_namespace(_resolve_paths(raw_paths, root))
        # Run the analysis with a different (e.g. retrained) model:
        # SAHEL_SIGNALS_MODELS_DIR must contain mdn_h1/.
        if os.environ.get("SAHEL_SIGNALS_MODELS_DIR"):
            self.paths.models = Path(os.environ["SAHEL_SIGNALS_MODELS_DIR"]).resolve()

        with open(config_dir / "hyperparameters.yaml", encoding="utf-8") as f:
            self.hparams = _dict_to_namespace(yaml.safe_load(f))

        with open(config_dir / "features.yaml", encoding="utf-8") as f:
            self._features_raw = yaml.safe_load(f)

        self.seed = self.hparams.seed
        self.root = root

    @property
    def target(self) -> str:
        return self._features_raw["target"]

    @property
    def all_features(self) -> list[str]:
        """
        Complete feature set: core price-panel features + extended blocks.

        Extended blocks (all optional) are included whenever defined in
        features.yaml; if their data loaders have not yet populated the
        parquet, engineer_features() will drop them from the NaN-check
        silently so the pipeline still runs.
        """
        f = self._features_raw
        feats = (
            f["lag_price_features"]
            + f.get("contemporaneous_price_features", [])
            + f["market_characteristics"]
        )
        # Extended feature blocks — each is optional
        for key in ("static_gis_features",
                    "calendar_features",
                    "macro_features",
                    "national_substitute_features",
                    "admin1_substitute_features",
                    "conflict_features",
                    "gee_features",
                    "gee_static_buffer_features"):
            feats.extend(f.get(key, []))
        return feats

    @property
    def numeric_features(self) -> list[str]:
        return self._features_raw["numeric_features"]

    @property
    def split_fractions(self) -> dict[str, float]:
        return self._features_raw["split"]

    @property
    def countries(self) -> list[str]:
        return self._features_raw["countries"]

    @property
    def reference_country(self) -> str:
        return self._features_raw["reference_country"]


    @property
    def horizons(self) -> list[int]:
        return self._features_raw.get("horizons", [1])

    @property
    def horizon_targets(self) -> dict[int, str]:
        return self._features_raw.get("horizon_targets", {1: self.target})

    def target_for_horizon(self, h: int) -> str:
        """Return the target column name for a given forecast horizon."""
        return self.horizon_targets.get(h, self.target)


_CONFIG: Config | None = None


def load_config() -> Config:
    """Load and cache the global configuration."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config()
    return _CONFIG


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging with a standard format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

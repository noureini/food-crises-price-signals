"""Tests for configuration loading."""


from sahel_signals.config import load_config


def test_config_loads():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.target == "return_price"


def test_all_features_count():
    cfg = load_config()
    features = cfg.all_features
    assert len(features) == 33, f"Expected 33 features (paper), got {len(features)}"


def test_numeric_features_subset():
    cfg = load_config()
    for nf in cfg.numeric_features:
        assert nf in cfg.all_features, f"{nf} not in all_features"


def test_paths_resolve():
    cfg = load_config()
    assert cfg.paths.raw.wfp_bfa.name == "wfp_food_prices_bfa.csv"
    assert cfg.paths.processed.train.name == "train.parquet"

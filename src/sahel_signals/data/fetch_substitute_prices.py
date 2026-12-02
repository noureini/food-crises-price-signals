"""
Fetch national and admin1 monthly cereal-price returns for the two
Sahelian staple cereals (millet, sorghum) in Burkina / Mali / Niger
from the WFP Food Prices dataset.  See the note on _COMMODITIES below
for why rice is not included.

Why both cereals
----------------
The main MDN targets MILLET; the same architecture can be retrained
with SORGHUM as the target.  When the target changes, the
*substitute-commodity* feature changes too:

    target = millet   → substitute feature: sorghum
    target = sorghum  → substitute feature: millet

Using the OWN commodity as its own substitute would be pure
autoregression (and is already captured by the own-market `lag1_/lag2_
return_price`).  So substitute features must be *asymmetric* with
respect to the target.

To handle this cleanly, this loader emits returns for BOTH cereals;
the feature-engineering script in scripts/data/02_engineer_features.py
drops the target's own column:

    `subs = {"millet", "sorghum"} - {target}`

Rationale
---------
Millet and sorghum are near-perfect substitutes in Sahelian diets
(within-country ρ ≈ 0.80-0.90; Gilbert et al. 2017 *Food Policy*).
Rice is the imported substitute — lower cross-elasticity, matters in
urban markets.  When a substitute's price moves, demand shifts
between cereals; LAGGED returns on the substitute capture this
without creating same-month leakage.

Data source
-----------
WFP Food Prices via HDX:
    data/raw/wfp/wfp_food_prices_{bfa,mli,ner}.csv
The `commodity` column distinguishes Millet, Sorghum, and Rice
(imported / local).

Features produced
-----------------
National-level, per (Country, Year, Month):
    national_{millet,sorghum}_return_lag{1,2}           (4 features)

Admin1-level, per (Country, admin1, Year, Month):
    admin1_{millet,sorghum}_return_lag{1,2}             (4 features)

The scripts/data/02_engineer_features.py step drops the OWN-commodity
returns at training time (these are already implicit in the own-market
lag features) and keeps only the cross-commodity substitute.

Literature
----------
- Gilbert, Christiaensen & Kaminski (2017) "Food price seasonality in
  Africa" *Food Policy* 67: 119-132.
- Araujo-Bonjean & Brunelin (2018) "Ordering Food Crop Price Spikes in
  Sub-Saharan Africa" *Rev. Development Econ.* 22(3): 1077-1097.
- Kshirsagar (2016) "Price shocks and famine occurrence" *PLoS ONE*.

Run
---
uv run python -m sahel_signals.data.fetch_substitute_prices
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


_COUNTRY_FILES = {
    "Burkina": "wfp_bfa",
    "Mali":    "wfp_mli",
    "Niger":   "wfp_ner",
}

# Cereal targets extracted from the WFP panel.  Millet and sorghum are
# the two near-perfect substitutes in Sahelian rural diets (Gilbert
# et al. 2017) and are the ones we use.  Rice is not used: it has a
# 17-25% zero-fill rate in the WFP panel and is primarily an urban
# imported cereal rather than a rural substitute for millet.
# The feature-engineering step drops the own-commodity column at
# training time and keeps the other as the substitute-price feature.
_COMMODITIES = {
    "millet":  ["Millet"],
    "sorghum": ["Sorghum"],
}


def _load_wfp_prices(cfg, country: str) -> pd.DataFrame:
    """Load one country's WFP price CSV, parse, normalise.

    Prefers the full HDX pull under ``data/raw/wfp_updated/`` when
    present (covers 2003 -> present with no tail-truncation artefacts);
    falls back to the 2023-08 snapshot in ``data/raw/wfp/`` if not.
    The full pull avoids the -inf log-returns that the partial coverage
    of the snapshot's last few months would produce.
    """
    path_attr = _COUNTRY_FILES[country]
    frozen = getattr(cfg.paths.raw, path_attr)
    cc = path_attr.split("_", 1)[1]  # "bfa" / "mli" / "ner"
    updated = (cfg.root / "data" / "raw" / "wfp_updated"
                 / f"wfp_food_prices_{cc}.csv")
    path = updated if updated.exists() else frozen
    df = pd.read_csv(path, skiprows=[1])   # HDX-style 2nd header row
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["date", "commodity", "price"])
    # Keep retail prices where available
    if "pricetype" in df.columns:
        pref = df[df["pricetype"].str.lower() == "retail"]
        if len(pref) > len(df) * 0.1:
            df = pref
    df["Country"] = country
    df["Year"]  = df["date"].dt.year
    df["Month"] = df["date"].dt.month
    return df


def _national_monthly_prices(
    df: pd.DataFrame, commodity_patterns: list[str],
) -> pd.DataFrame:
    """
    Collapse market-level prices to national monthly mean for one commodity
    group (e.g. sorghum).  Uses simple mean across markets; market-count
    varies over time but sampling effects are dwarfed by price variation.
    """
    mask = pd.Series(False, index=df.index)
    for pat in commodity_patterns:
        mask |= df["commodity"].str.contains(pat, case=False, na=False,
                                              regex=False)
    sub = df[mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=["Country", "Year", "Month", "price_level"])
    # National-monthly mean price
    out = (sub.groupby(["Country", "Year", "Month"])["price"]
              .mean().reset_index(name="price_level"))
    return out


def _admin1_monthly_prices(
    df: pd.DataFrame, commodity_patterns: list[str],
) -> pd.DataFrame:
    """
    Collapse market-level prices to (Country, admin1, Year, Month) mean
    for one commodity group.  Captures LOCAL cross-commodity spillovers
    that the national mean smooths away.

    A millet market in Centre-Nord benefits from knowing what the
    nearby sorghum markets in Centre-Nord did, not just the country
    mean — especially because conflict / climate shocks are regional.
    """
    mask = pd.Series(False, index=df.index)
    for pat in commodity_patterns:
        mask |= df["commodity"].str.contains(pat, case=False, na=False,
                                              regex=False)
    sub = df[mask].copy()
    if sub.empty or "admin1" not in sub.columns:
        return pd.DataFrame(columns=["Country", "admin1",
                                      "Year", "Month", "price_level"])
    out = (sub.groupby(["Country", "admin1", "Year", "Month"])["price"]
              .mean().reset_index(name="price_level"))
    return out


def _compute_admin1_lagged_returns(
    monthly: pd.DataFrame, commodity: str,
) -> pd.DataFrame:
    """Admin1-level variant of _compute_lagged_returns."""
    if monthly.empty:
        return pd.DataFrame(columns=[
            "Country", "admin1", "Year", "Month",
            f"admin1_{commodity}_return_lag1",
            f"admin1_{commodity}_return_lag2",
        ])
    monthly = monthly.sort_values(
        ["Country", "admin1", "Year", "Month"]
    ).reset_index(drop=True)
    monthly["log_ret"] = (
        monthly.groupby(["Country", "admin1"])["price_level"]
               .transform(lambda s: np.log(s).diff())
    )
    monthly[f"admin1_{commodity}_return_lag1"] = (
        monthly.groupby(["Country", "admin1"])["log_ret"].shift(1)
    )
    monthly[f"admin1_{commodity}_return_lag2"] = (
        monthly.groupby(["Country", "admin1"])["log_ret"].shift(2)
    )
    return monthly[[
        "Country", "admin1", "Year", "Month",
        f"admin1_{commodity}_return_lag1",
        f"admin1_{commodity}_return_lag2",
    ]].dropna(how="all", subset=[
        f"admin1_{commodity}_return_lag1",
        f"admin1_{commodity}_return_lag2",
    ])


def _compute_lagged_returns(
    monthly: pd.DataFrame, commodity: str,
) -> pd.DataFrame:
    """
    From a monthly (Country, Year, Month, price_level) frame, compute
    log-returns and the 1-month and 2-month lags.

    Emits columns named `national_{commodity}_return_lag{1,2}` so
    feature selection at training time is symmetric across cereals
    (drop the target's own column, keep the other cereal).
    """
    col_lag1 = f"national_{commodity}_return_lag1"
    col_lag2 = f"national_{commodity}_return_lag2"
    if monthly.empty:
        return pd.DataFrame(columns=["Country", "Year", "Month",
                                      col_lag1, col_lag2])

    monthly = monthly.sort_values(["Country", "Year", "Month"]).reset_index(drop=True)
    monthly["log_ret"] = (
        monthly.groupby("Country")["price_level"]
               .transform(lambda s: np.log(s).diff())
    )
    monthly[col_lag1] = monthly.groupby("Country")["log_ret"].shift(1)
    monthly[col_lag2] = monthly.groupby("Country")["log_ret"].shift(2)
    return monthly[["Country", "Year", "Month", col_lag1, col_lag2]
                   ].dropna(how="all", subset=[col_lag1, col_lag2])


def build_all(cfg=None) -> pd.DataFrame:
    """Build substitute-price panel across all three countries."""
    if cfg is None:
        cfg = load_config()

    nat_frames = []
    adm1_frames = []
    for country in _COUNTRY_FILES:
        try:
            df = _load_wfp_prices(cfg, country)
        except Exception as e:
            logger.warning("Failed to load WFP prices for %s: %s", country, e)
            continue
        logger.info("%s: loaded %d WFP price rows", country, len(df))

        nat_parts = []
        adm1_parts = []
        for com, patterns in _COMMODITIES.items():
            # National-level returns
            nat = _national_monthly_prices(df, patterns)
            if not nat.empty:
                nat_parts.append(_compute_lagged_returns(nat, com))
            # Admin1-level returns (captures LOCAL cross-commodity spillover
            # that the national mean smooths away: non-millet markets carry
            # signal about nearby millet markets)
            adm1 = _admin1_monthly_prices(df, patterns)
            if not adm1.empty:
                adm1_parts.append(_compute_admin1_lagged_returns(adm1, com))
            if nat.empty and adm1.empty:
                logger.warning("  no %s data found for %s", com, country)

        if nat_parts:
            merged_nat = nat_parts[0]
            for p in nat_parts[1:]:
                merged_nat = merged_nat.merge(
                    p, on=["Country", "Year", "Month"], how="outer",
                )
            nat_frames.append(merged_nat)

        if adm1_parts:
            merged_adm1 = adm1_parts[0]
            for p in adm1_parts[1:]:
                merged_adm1 = merged_adm1.merge(
                    p, on=["Country", "admin1", "Year", "Month"], how="outer",
                )
            adm1_frames.append(merged_adm1)

    if not nat_frames and not adm1_frames:
        logger.error("No substitute-price data extracted.")
        return pd.DataFrame()

    nat_out = (pd.concat(nat_frames, ignore_index=True)
               if nat_frames else pd.DataFrame())
    adm1_out = (pd.concat(adm1_frames, ignore_index=True)
                if adm1_frames else pd.DataFrame())

    # Fill national skeleton
    yrs  = range(2003, 2031)
    mths = range(1, 13)
    skel = pd.DataFrame([(c, y, m)
                         for c in ["Burkina", "Mali", "Niger"]
                         for y in yrs for m in mths],
                         columns=["Country", "Year", "Month"])
    out = skel.merge(nat_out, on=["Country", "Year", "Month"], how="left")

    # Save admin1 file separately — will be joined by admin1 at
    # feature-engineering time (not by Country alone)
    adm1_path = Path(cfg.root) / "data" / "interim" / "substitute_prices_admin1.parquet"
    if not adm1_out.empty:
        adm1_path.parent.mkdir(parents=True, exist_ok=True)
        adm1_out.to_parquet(adm1_path, index=False)
        logger.info("Saved %d-row admin1 substitute-prices to %s",
                    len(adm1_out), adm1_path)

    # Save
    save_path = Path(cfg.root) / "data" / "interim" / "substitute_prices.parquet"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(save_path, index=False)
    logger.info("Saved %d-row substitute-prices parquet to %s",
                len(out), save_path)

    print("\n" + "=" * 64)
    print("Cereal-price features  (monthly, millet and sorghum)")
    print("=" * 64)
    print("\n  Purpose: feature-engineering drops the TARGET cereal's own")
    print("    return at training time; keeps the other cereal as the")
    print("    cross-commodity substitute.")
    print("\n  National-level (Country × Year × Month):")
    for c in [col for col in out.columns
              if col.startswith("national_") and
              (col.endswith("_lag1") or col.endswith("_lag2"))]:
        n_ok = out[c].notna().sum()
        print(f"    {c:<40s}: {n_ok}/{len(out)} populated "
              f"({100*n_ok/len(out):4.1f}%)")
    print(f"\n  → {save_path}")

    if not adm1_out.empty:
        print("\n  Admin1-level (Country × admin1 × Year × Month):")
        for c in [col for col in adm1_out.columns
                  if col.startswith("admin1_") and
                  (col.endswith("_lag1") or col.endswith("_lag2"))]:
            n_ok = adm1_out[c].notna().sum()
            pct = 100 * n_ok / len(adm1_out)
            print(f"    {c:<40s}: {n_ok}/{len(adm1_out)} populated "
                  f"({pct:4.1f}%)")
        print(f"\n  → {adm1_path}")
        print("\n  (merge on Country+admin1+Year+Month in "
              "scripts/data/02_engineer_features.py)")

    return out


def main():
    setup_logging()
    build_all()


if __name__ == "__main__":
    main()

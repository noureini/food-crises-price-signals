"""Neighbour markets actually used in the 2003-2022 panel.

The 2003-2022 panel (``data/interim/price_panel_merged.parquet``) stores the
neighbour PRICES ``price_nearest_market_{1,2,3}``, not the neighbour
identities.  For each market and rank k, the neighbour used is the market
(other than the market itself) whose forward-filled price series equals
``price_nearest_market_k`` in the largest share of the months in which the
latter is observed.

Ties (markets whose prices are identical, e.g. Bamako markets with the same
coordinates and prices) are broken by the order of the Fig. S1 table
(``reference/tables/market_nearest_neighbors.csv``): first the market's own
listed neighbours in rank order, then the other markets in the order in which
they first appear in the table.  Among tied candidates a market already used
at a lower rank for the same source market is skipped; the tied series are
identical, so the choice does not change the inputs.

Writes ``data/reference/market_neighbours_used.csv`` with columns
``market, k, neighbour, match_share`` (share of the months with a stored
neighbour price), ``n_months``, ``n_months_neighbour_priced`` and
``match_share_priced`` (share among months in which the chosen neighbour has a
price in the merged panel), ``fig_s1_neighbour``, ``n_tied``.

Run:  uv run python -m sahel_signals.data.neighbours_used
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config

OUT_REL = Path("data/reference/market_neighbours_used.csv")


def infer_neighbours_used(root: Path) -> pd.DataFrame:
    p = pd.read_parquet(root / "data/interim/price_panel_merged.parquet")
    p = p[p["Date"] <= "2022-12-01"].sort_values(["market", "Date"]).copy()
    p["pf"] = p.groupby("market")["price"].ffill()
    wide = p.pivot_table(index="Date", columns="market", values="pf")
    fig = pd.read_csv(root / "reference/tables/market_nearest_neighbors.csv")
    figd = {m: list(g.sort_values("nn_rank").dst_market) for m, g in fig.groupby("src_market", sort=False)}
    global_order = list(dict.fromkeys(list(fig["src_market"]) + list(fig["dst_market"])))
    rows = []
    for m, g in p.groupby("market"):
        g = g.set_index("Date")
        order = figd[m] + [x for x in global_order if x not in figd[m]]
        order = [x for x in order if x != m and x in wide.columns]
        order += sorted(set(wide.columns) - set(order) - {m})
        used: list[str] = []
        for k in (1, 2, 3):
            v = g[f"price_nearest_market_{k}"].dropna()
            W = wide.loc[v.index, order]
            eq = np.isclose(W.to_numpy(), v.to_numpy()[:, None], rtol=1e-9, atol=1e-9)
            share = eq.mean(0)
            best = share.max()
            tied = [order[i] for i in np.flatnonzero(np.isclose(share, best, rtol=0, atol=1e-12))]
            pick = next((x for x in tied if x not in used), tied[0])
            used.append(pick)
            j = order.index(pick)
            n_both = int(W.iloc[:, j].notna().sum())
            rows.append(dict(market=m, k=k, neighbour=pick, match_share=round(float(best), 4),
                             n_months=len(v), n_months_neighbour_priced=n_both,
                             match_share_priced=round(float(eq[:, j].sum() / n_both), 4) if n_both else np.nan,
                             fig_s1_neighbour=figd[m][k - 1], n_tied=len(tied)))
    return pd.DataFrame(rows)


def load_neighbours_used(root: Path) -> dict[str, list[str]]:
    t = pd.read_csv(Path(root) / OUT_REL)
    return {m: list(g.sort_values("k")["neighbour"]) for m, g in t.groupby("market")}


def main() -> None:
    root = Path(load_config().root)
    t = infer_neighbours_used(root)
    (root / OUT_REL).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(root / OUT_REL, index=False)
    diff = t[t.neighbour != t.fig_s1_neighbour]
    print(f"wrote {root / OUT_REL}: {len(t)} links; {diff.market.nunique()} markets / {len(diff)} links differ "
          f"from Fig. S1; match share min {t.match_share.min():.3f}, links < 0.99: {(t.match_share < 0.99).sum()}")
    print(t[t.match_share < 0.99].to_string(index=False))


if __name__ == "__main__":
    main()

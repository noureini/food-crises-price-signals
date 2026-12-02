"""Leads are taken at calendar month + k, never by row position."""
import numpy as np
import pandas as pd

from sahel_signals.household.outcomes import add_calendar_leads


def _toy():
    # unit A has no row in 2020-03; unit B is complete
    rows = [("A", "2020-01-01", 1.0), ("A", "2020-02-01", 2.0), ("A", "2020-04-01", 4.0),
            ("A", "2020-05-01", 5.0),
            ("B", "2020-01-01", 10.0), ("B", "2020-02-01", 20.0), ("B", "2020-03-01", 30.0)]
    return pd.DataFrame(rows, columns=["unit", "Date", "y"]).assign(Date=lambda d: pd.to_datetime(d.Date))


def test_lead_is_calendar_month_plus_k():
    df = _toy()
    out = add_calendar_leads(df, ["unit"], "Date", ["y"], 3)
    val = {(r.unit, r.Date.to_period("M")): r.y for r in df.itertuples()}
    for r in out.itertuples():
        for k in range(4):
            want = val.get((r.unit, r.Date.to_period("M") + k), np.nan)
            got = getattr(r, f"y_lead_{k}")
            assert (np.isnan(want) and np.isnan(got)) or want == got


def test_gap_gives_nan_not_next_row():
    out = add_calendar_leads(_toy(), ["unit"], "Date", ["y"], 2).set_index(["unit", "Date"])
    # A, 2020-02: one month ahead is 2020-03, missing -> NaN (a row shift would give 4.0)
    assert np.isnan(out.loc[("A", pd.Timestamp("2020-02-01")), "y_lead_1"])
    # A, 2020-02: two months ahead is 2020-04 -> 4.0 (a row shift would give 5.0)
    assert out.loc[("A", pd.Timestamp("2020-02-01")), "y_lead_2"] == 4.0
    assert out.loc[("B", pd.Timestamp("2020-01-01")), "y_lead_2"] == 30.0


def test_external_source_fills_months_without_panel_rows():
    df = _toy()
    src = pd.DataFrame({"unit": ["A"], "ym": [pd.Period("2020-03", "M")], "y": [3.0]})
    out = add_calendar_leads(df[df.unit == "A"], ["unit"], "Date", ["y"], 1,
                             source=src, source_month_col="ym").set_index("Date")
    assert out.loc[pd.Timestamp("2020-02-01"), "y_lead_1"] == 3.0
    assert np.isnan(out.loc[pd.Timestamp("2020-01-01"), "y_lead_1"])

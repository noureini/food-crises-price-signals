"""Shared formatting helpers for the paper's regression tables.

Table scripts import from here so the sample-window wording,
significance footnote, and number-formatting are identical across
tables.

The output of each script is a self-contained ``\\begin{table} ...
\\end{table}`` block that can be ``\\input{}``-ed from the paper.
The macro ``\\pstar`` and the document preamble are expected in the
including ``.tex`` file (mathpazo, booktabs, array, multirow,
siunitx, microtype, setspace).
"""

from __future__ import annotations

import math
from typing import Sequence


# ---------------------------------------------------------------------
# Caption components shared across the regression tables
# ---------------------------------------------------------------------

SAMPLE_NOTE = (
    r"Sample: Burkina Faso, Mali, Niger admin2.  The MDN signal "
    r"panel covers 2020-01 to 2025-06 (TEST $+$ EXTENDED).  The "
    r"rCSI outcome from HFID (Rabier et al.\ 2025) covers 2020-10 "
    r"to 2023-12, which spans both the test (2020-10 to 2022-12) "
    r"and the extended (2023-01 to 2023-12) splits and defines the "
    r"regression sample."
)

PSTAR_FOOTNOTE = (
    r"\pstar{*}$p < 0.05$; \pstar{**}$p < 0.01$; "
    r"\pstar{***}$p < 0.001$."
)

# Standard FE / SE footnote phrasing.
FE_SE_NOTE = (
    r"Two-way fixed effects (admin2 + year-month).  Admin2-"
    r"clustered standard errors in parentheses "
    r"($\mathtt{linearmodels.PanelOLS}$)."
)


# ---------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------

def pstars(p: float) -> str:
    """Return the LaTeX \\pstar{...} token for a p-value, or ``""``.

    Matches the user's preferred publication-table convention:
    one star for p<0.05, two for p<0.01, three for p<0.001.
    """
    if p is None or not math.isfinite(p):
        return ""
    if p < 0.001:
        return r"\pstar{***}"
    if p < 0.01:
        return r"\pstar{**}"
    if p < 0.05:
        return r"\pstar{*}"
    return ""


def fmt_beta(b: float, prec: int = 3) -> str:
    """Format a coefficient: explicit ``+`` sign, fixed precision,
    wrapped in math mode so the LaTeX sign aligns numerically."""
    if b is None or not math.isfinite(b):
        return r"---"
    sign = "+" if b >= 0 else "-"
    return f"${sign}{abs(b):.{prec}f}$"


def fmt_se(se: float, prec: int = 3) -> str:
    """Format a standard error inside scriptsize parentheses, the
    user's preferred form for the second body line."""
    if se is None or not math.isfinite(se):
        return ""
    return r"{\scriptsize(" + f"{se:.{prec}f}" + r")}"


def fmt_p(p: float, prec: int = 3) -> str:
    """Compact p-value: 'p < 0.001' below threshold, else fixed
    precision.  No leading zero stripped (paper style)."""
    if p is None or not math.isfinite(p):
        return r"---"
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.{prec}f}"


# ---------------------------------------------------------------------
# Table envelope
# ---------------------------------------------------------------------

def table_envelope(label: str, caption_head: str, caption_body: str,
                      tabular_block: str, notes_block: str,
                      width_minipage: float = 0.95) -> str:
    """Wrap a table body in the paper's standard table envelope.

    Parameters
    ----------
    label : str
        LaTeX label, e.g. ``tab:three_channel_pattern``.
    caption_head : str
        The bold table-number-and-title line, e.g.
        ``Table 3.  Density signals and household coping ...``.
    caption_body : str
        The footnotesize body of the caption (TeX, no surrounding
        braces).
    tabular_block : str
        Full ``\\begin{tabular} ... \\end{tabular}`` block.
    notes_block : str
        Footnotesize Notes paragraph (TeX, no surrounding braces).
    width_minipage : float
        Width of the notes minipage as a fraction of \\textwidth.
    """
    head_caption = (
        r"\caption*{\textbf{" + caption_head + r"}\ "
        r"\textit{" + caption_body + r"}}"
    )
    return "\n".join([
        r"\begin{table}[!ht]",
        r"\centering",
        head_caption,
        r"\vspace{0.8em}",
        tabular_block,
        r"\vspace{0.6em}",
        r"\begin{minipage}{" + f"{width_minipage}" + r"\textwidth}",
        r"\scriptsize",
        notes_block,
        r"\end{minipage}",
        r"\label{" + label + r"}",
        r"\end{table}",
        "",
    ])


# ---------------------------------------------------------------------
# Multi-cell row helpers
# ---------------------------------------------------------------------

def join_row(cells: Sequence[str], end: str = r" \\") -> str:
    """Join a list of cell strings with ``&`` and append a row
    terminator.  No leading whitespace -- callers control indent."""
    return " & ".join(cells) + end

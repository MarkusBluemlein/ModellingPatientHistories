"""Minimaltest fuer die Zeitachsen-Funktion build_month_grid."""
from __future__ import annotations

import pandas as pd

from mph.timeline import build_month_grid


def test_build_month_grid_laenge() -> None:
    raster = build_month_grid(pd.Period("2100-01", "M"), pd.Period("2100-04", "M"))
    assert len(raster) == 4


def test_build_month_grid_einschliesslich() -> None:
    raster = build_month_grid(pd.Period("2100-11", "M"), pd.Period("2101-01", "M"))
    assert list(raster.astype(str)) == ["2100-11", "2100-12", "2101-01"]

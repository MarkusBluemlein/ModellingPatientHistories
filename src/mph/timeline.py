# =============================================================================
# Programm:  timeline.py
# Datum:     20261105-0900
# Thema:     Zeitachse (timeline): monatliches Raster
# Annahmen:  Zeitspalten sind datetime64; Auswertung in relativer Zeit.
# Quelle:    Johnson et al. 2023, (Time-Shifting, S. 3)
# =============================================================================
"""Zeitachse (timeline): monatliches Raster.

MIMIC-IV verschiebt die Datumsangaben je Patient um einen festen Offset
(time-shifting); nur Intervalle und Reihenfolgen innerhalb eines Patienten
bleiben gueltig (Johnson et al. 2023). build_month_grid ist der Ort, an
dem das Monatsraster einer Patientenachse entsteht.
"""
from __future__ import annotations

import pandas as pd

def build_month_grid(start: pd.Period, ende: pd.Period) -> pd.PeriodIndex:
    """Erzeugt ein lueckenloses monatliches Raster von start bis ende.

    Args:
        start: Erster Monat (Monat des ersten erfassten Kontakts), Frequenz "M".
        ende: Letzter Monat (Monat des letzten Kontakts), Frequenz "M".

    Returns:
        Ein PeriodIndex mit allen Monaten von start bis ende (einschliesslich).
    """
    return pd.period_range(start=start, end=ende, freq="M")

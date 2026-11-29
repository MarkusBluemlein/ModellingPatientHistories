# =======================
# Programm: labeling.py
# Datum: 20261105-0900
# Thema: Labeling der Endpunkte (Endpoint, assign_endpoint_labels)
# Annahmen: Endpunkt aus has_documented_death.
# =======================
"""Labeling der Endpunkte.

Bildet je Patient das Endpunkt-Label (nur im Training bekannt) aus dem in der
Datenbasis kodierten has_documented_death. Datentechnische Definition:
DEATH = ein Sterbedatum ist im Beobachtungszeitraum dokumentiert (bis censoring_end,
d. h. letzter Krankenhaus- oder Notaufnahmekontakt + 366 Tage);
NO_DEATH = kein Sterbedatum im Beobachtungszeitraum dokumentiert (nicht "nachweislich
ueberlebt"). Die Labels werden als separate Liste gefuehrt, nicht im Sequenzobjekt.
"""
from __future__ import annotations

import enum

import pandas as pd


class Endpoint(enum.IntEnum):
    """Gruppenlabel der beiden Ketten (nur im Training bekannt)."""

    NO_DEATH = 0
    DEATH = 1


def assign_endpoint_labels(patient_index: pd.DataFrame) -> pd.Series:
    """Bildet je subject_id das Endpunkt-Label aus has_documented_death.

    Args:
        patient_index: Indextabelle mit Spalten subject_id und has_documented_death.

    Returns:
        pd.Series der Endpunkt-Labels, indiziert nach subject_id.
    """
    werte = patient_index["has_documented_death"].map(
        lambda tot: Endpoint.DEATH if tot else Endpoint.NO_DEATH
    )
    return pd.Series(werte.values, index=patient_index["subject_id"], name="label")

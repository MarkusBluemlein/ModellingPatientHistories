# =======================
# Programm: states.py
# Datum: 20261105-0900
# Thema: Zustandsermittlung je Monat (State, Monatszustaende bis zum letzten Kontakt)
# Annahmen: datentechnische Perspektive; ereignisse/index als DataFrame (keine Rohdaten).
# =======================
"""Zustandsermittlung: genau ein Zustand je Monat, vom Erstkontakt bis zum letzten Kontakt.

Grundannahme: Die Zustaende werden ausschliesslich aus den erfassten MIMIC-Kontakten
(HOSP, ICU, ED aus transfers) abgeleitet und bezeichnen einen Datenzustand, nicht den tatsaechlichen
medizinischen Zustand.

Regelwerk (Stand 2026-09-28, Namen seit 2026-11-05 CONTACT/NO_CONTACT):
- Zeitachse: deidentifizierter MIMIC-Kalendermonat in relativer, patienteninterner Zeit
  (to_period("M")); interpretiert wird nur der relative Monatsindex (0 = Erstkontaktmonat).
- Zustandsraum der Sequenz: {NO_CONTACT, CONTACT}. CONTACT = Monat schneidet mindestens eine
  erfasste Episode; NO_CONTACT = Monat ohne erfasste Episode (CONTACT hat Vorrang).
- Start: die Sequenz beginnt im Monat des ersten erfassten Kontakts; dieser Monat ist
  definitionsgemaess CONTACT.
- Ende (Landmark): JEDE Sequenz endet im Monat des letzten erfassten Kontakts, unabhaengig
  vom Endpunkt. Auch dieser Monat ist CONTACT. Die Monate danach (Nachbeobachtung bis zum
  Sterbetag bzw. bis censoring_end) dienen nur dem Label und gehoeren nicht zur Sequenz.
- Der Tod ist kein Zustand der Sequenz und kein Zustand der Markov-Ketten. Der dokumentierte Tod
  definiert allein den Endpunkt "DEATH" (Label); dieses wird im Labeling aus
  has_documented_death gebildet (preprocessing.labeling), nicht hier.
"""
from __future__ import annotations

import enum

import pandas as pd

from mph.timeline import build_month_grid


class State(enum.IntEnum):
    """Zustandsraum der Monatssequenzen (Reihenfolge = Index in Anfangsverteilung und Matrix)."""

    NO_CONTACT = 0
    CONTACT = 1


def _kontakt_monate(ereignisse_patient: pd.DataFrame) -> set[pd.Period]:
    """Liefert die Menge der Monate, die mindestens eine Episode schneiden."""
    monate: set[pd.Period] = set()
    for zeile in ereignisse_patient.itertuples(index=False):
        start = zeile.starttime.to_period("M")
        ende = zeile.endtime.to_period("M")
        monate.update(pd.period_range(start=start, end=ende, freq="M"))
    return monate


def _zustaende_je_monat(patient, ereignisse_patient: pd.DataFrame) -> pd.Series:
    """Zustandsfolge eines Patienten vom Erstkontakt- bis zum letzten Kontaktmonat.

    Raster aufbauen, NO_CONTACT vorbelegen, Monate mit Episode als CONTACT ueberschreiben.
    Episodenmonate nach dem letzten Kontakt (sollte es sie geben) liegen ausserhalb des
    Rasters und werden ignoriert.
    """
    start_monat = patient.first_contact.to_period("M")
    ende_monat = patient.last_contact.to_period("M")
    raster = build_month_grid(start_monat, ende_monat)
    zustand = pd.Series(int(State.NO_CONTACT), index=raster, name="zustand")
    zustand[zustand.index.isin(_kontakt_monate(ereignisse_patient))] = int(State.CONTACT)
    return zustand


def derive_monthly_states(ereignisse: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Leitet je Patient und Monat genau einen Zustand ab (bis zum letzten Kontakt).

    Args:
        ereignisse: Episoden mit subject_id, starttime, endtime.
        index: Indextabelle mit subject_id, first_contact, last_contact.

    Returns:
        Lange Tabelle mit den Spalten subject_id, monat_rel (0 = Erstkontaktmonat) und
        zustand (int gemaess State).
    """
    gruppen = {sid: gruppe for sid, gruppe in ereignisse.groupby("subject_id", sort=False)}
    leer = ereignisse.iloc[0:0]
    teile: list[pd.DataFrame] = []
    for patient in index.itertuples(index=False):
        zustand = _zustaende_je_monat(patient, gruppen.get(patient.subject_id, leer))
        teile.append(pd.DataFrame({
            "subject_id": int(patient.subject_id),
            "monat_rel": range(len(zustand)),   # lueckenloses Raster -> Position = Monat
            "zustand": zustand.to_numpy(dtype=int),
        }))
    if not teile:
        return pd.DataFrame(columns=["subject_id", "monat_rel", "zustand"])
    return pd.concat(teile, ignore_index=True)

# =======================
# Programm: source.py
# Datum: 20261105-0900
# Thema: Datenzugriff auf die materialisierten Sichten (nur lesend, Gesamtbestand)
# Annahmen: Engine wird injiziert (get_engine aus mph.db); Sichten in mimiciv_derived.
#           DATE-Spalten werden zu datetime64, damit nachgelagerte Module einheitlich rechnen koennen.
# =======================
"""Datenzugriff auf die materialisierten Sichten in PostgreSQL.

Liest die beiden materialisierten Sichten mv_patient_index und mv_patient_events
und gibt jeweils den Gesamtbestand zurueck; der Zugriff ist rein lesend.
mv_patient_index enthaelt jeden Patienten aus MIMIC-IV (auch ohne Episode) mit den
Kennzeichen has_documented_death (Endpunkt DEATH) und inconsistent_mortality
(Ausschluss im Kohortenfluss, mph.preprocessing.cohort).
Die Spalten werden explizit aufgefuehrt, damit die Datenbanksicht
eine klar definierte Schnittstelle bleibt. Die Engine wird von aussen uebergeben.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

_INDEX_SQL = """
SELECT
    subject_id,
    gender,
    anchor_age,
    first_contact,
    last_contact,
    dod,
    censoring_end,
    observation_end,
    has_documented_death,
    inconsistent_mortality
FROM mimiciv_derived.mv_patient_index
"""

_EVENTS_SQL = """
SELECT
    subject_id,
    hadm_id,
    stay_id,
    starttime,
    endtime,
    event_type,
    source_table
FROM mimiciv_derived.mv_patient_events
"""

# Datums-/Zeitspalten je Sicht. Beide Sichten liefern DATE (datetime.date; in
# mv_patient_events per ::date). Alle Spalten werden zu datetime64 vereinheitlicht.
_INDEX_DATUMSSPALTEN = ("first_contact", "last_contact", "dod",
                        "censoring_end", "observation_end")
_EVENTS_DATUMSSPALTEN = ("starttime", "endtime")


def _normalisiere_datumsspalten(daten: pd.DataFrame,
                                spalten: tuple[str, ...]) -> pd.DataFrame:
    """Wandelt die genannten Spalten nach datetime64 um.

    bereits als datetime64 gelesene Spalten (z. B. aus TIMESTAMP) bleiben unveraendert,
    waehrend DATE-Spalten (datetime.date, object-dtype) zu datetime64 normalisiert
    werden. Fehlende Werte (z. B. dod = NULL ohne dokumentierten Tod) werden zu NaT und
    bleiben erhalten.

    Args:
        daten: Der gelesene DataFrame der Sicht (wird in-place ergaenzt).
        spalten: Namen der zu normalisierenden Datums-/Zeitspalten.

    Returns:
        Denselben DataFrame mit datetime64-Datumsspalten.
    """
    for spalte in spalten:
        if spalte in daten.columns:
            daten[spalte] = pd.to_datetime(daten[spalte])
    return daten


class MimicDataSource:
    """Liest den Gesamtbestand aus den beiden materialisierten Sichten."""

    def __init__(self, engine: Engine) -> None:
        """Merkt sich die bereits konfigurierte Datenbank-Engine."""
        self._engine = engine

    def load_patient_index(self) -> pd.DataFrame:
        """Liest die Sicht mv_patient_index (Spalten explizit) und normalisiert die Datumsspalten."""
        return _normalisiere_datumsspalten(self._read(_INDEX_SQL), _INDEX_DATUMSSPALTEN)

    def load_patient_events(self) -> pd.DataFrame:
        """Liest die Sicht mv_patient_events (Spalten explizit) und normalisiert die Zeitspalten."""
        return _normalisiere_datumsspalten(self._read(_EVENTS_SQL), _EVENTS_DATUMSSPALTEN)

    def _read(self, sql: str) -> pd.DataFrame:
        """Fuehrt eine Leseabfrage aus und liefert das Ergebnis als DataFrame."""
        with self._engine.connect() as verbindung:
            return pd.read_sql_query(text(sql), verbindung)

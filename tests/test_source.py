# =======================
# Programm: test_source.py
# Datum: 20261107-1100
# Thema: Regressionstest zur Datumsnormalisierung an der DB-Grenze (source.py)
# Annahmen: pytest; mph-Paket importierbar. Keine echte DB
#           nur synthetische Mini-Daten, keine Rohdaten.
# =======================
"""Regressionstest fuer die Datumsnormalisierung in mph.data.source.

Reproduziert den Produktionsfall, den die uebrigen Fixtures nicht abdecken:
PostgreSQL-DATE-Spalten (first_contact, last_contact, dod, ...) kommen ueber
psycopg/pandas als datetime.date (object-dtype) an. Ohne Normalisierung stuerzt
die spaetere Monatsbildung (Timestamp.to_period in derive_monthly_states) mit
"'datetime.date' object has no attribute 'to_period'" ab.

"""
from __future__ import annotations

import datetime as dt

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from mph.data.source import (
    MimicDataSource,
    _EVENTS_DATUMSSPALTEN,
    _INDEX_DATUMSSPALTEN,
)


def _index_wie_db() -> pd.DataFrame:
    """mv_patient_index wie vom DATE-Treiber: Datumsspalten als datetime.date (object)."""
    return pd.DataFrame({
        "subject_id": [1, 2],
        "gender": ["F", "M"],
        "anchor_age": [60, 70],
        "first_contact": [dt.date(2150, 1, 10), dt.date(2150, 1, 5)],
        "last_contact": [dt.date(2150, 3, 20), dt.date(2150, 2, 10)],
        "dod": [None, dt.date(2150, 4, 5)],                 # NULL bei Ueberlebendem
        "censoring_end": [dt.date(2151, 3, 20), dt.date(2151, 2, 10)],
        "observation_end": [dt.date(2151, 3, 20), dt.date(2151, 2, 10)],
        "has_documented_death": [False, True],
    })


def _events_wie_db() -> pd.DataFrame:
    """mv_patient_events wie vom TIMESTAMP-Treiber: Zeitspalten bereits datetime64."""
    return pd.DataFrame({
        "subject_id": [1, 2],
        "hadm_id": [10, 20],
        "stay_id": [100, 200],
        "starttime": pd.to_datetime(["2150-01-10", "2150-01-05"]),
        "endtime": pd.to_datetime(["2150-01-15", "2150-01-08"]),
        "event_type": ["hosp", "ed"],
        "source_table": ["mimiciv_hosp.admissions", "mimiciv_hosp.transfers"],
    })


def _quelle_mit_stub(monkeypatch, index_df: pd.DataFrame,
                     events_df: pd.DataFrame) -> MimicDataSource:
    """MimicDataSource ohne echte Engine; _read liefert die Stub-Frames je Sicht."""
    quelle = MimicDataSource(engine=None)

    def _stub_read(sql: str) -> pd.DataFrame:
        return index_df.copy() if "mv_patient_index" in sql else events_df.copy()

    monkeypatch.setattr(quelle, "_read", _stub_read)
    return quelle


def test_index_datumsspalten_sind_datetime64(monkeypatch) -> None:
    # Kern der Regression: alle DATE-Spalten der Index-Sicht sind nach dem Laden datetime64.
    quelle = _quelle_mit_stub(monkeypatch, _index_wie_db(), _events_wie_db())
    index = quelle.load_patient_index()
    for spalte in _INDEX_DATUMSSPALTEN:
        assert is_datetime64_any_dtype(index[spalte]), f"{spalte} ist nicht datetime64"
    # Genau der Aufruf, der zuvor abstuerzte, gelingt jetzt:
    assert index["first_contact"].iloc[0].to_period("M") == pd.Period("2150-01", freq="M")


def test_dod_null_bleibt_nat(monkeypatch) -> None:
    # NULL (Ueberlebender ohne dokumentierten Tod) muss NaT bleiben, kein Fehler.
    quelle = _quelle_mit_stub(monkeypatch, _index_wie_db(), _events_wie_db())
    index = quelle.load_patient_index()
    assert bool(index["dod"].isna().iloc[0])
    assert index["dod"].iloc[1] == pd.Timestamp("2150-04-05")


def test_events_zeitspalten_bleiben_datetime64(monkeypatch) -> None:
    # Idempotenz: bereits datetime64-Spalten (TIMESTAMP) bleiben datetime64.
    quelle = _quelle_mit_stub(monkeypatch, _index_wie_db(), _events_wie_db())
    events = quelle.load_patient_events()
    for spalte in _EVENTS_DATUMSSPALTEN:
        assert is_datetime64_any_dtype(events[spalte]), f"{spalte} ist nicht datetime64"


def test_normalisierung_ueberlebt_parquet_roundtrip(tmp_path, monkeypatch) -> None:
    # Sichert den Weg run_extraction -> Parquet -> run_preprocessing ab:
    # datetime64 muss den Parquet-Round-Trip ueberstehen (sonst kehrt der Bug zurueck).
    quelle = _quelle_mit_stub(monkeypatch, _index_wie_db(), _events_wie_db())
    index = quelle.load_patient_index()
    pfad = tmp_path / "patient_index.parquet"
    index.to_parquet(pfad, index=False)
    zurueck = pd.read_parquet(pfad)
    assert is_datetime64_any_dtype(zurueck["first_contact"])
    assert zurueck["first_contact"].iloc[0].to_period("M") == pd.Period("2150-01", freq="M")

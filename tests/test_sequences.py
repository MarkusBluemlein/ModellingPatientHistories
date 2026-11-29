# =======================
# Programm: test_sequences.py
# Datum: 20261105-0900
# Thema: Minimaltests PatientSequence, Kohortenfilter, Parquet-Roundtrip
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer Sequenzbildung, Filter langlaufend_min und Serialisierung."""
from __future__ import annotations

import pandas as pd

from mph.preprocessing.sequences import PatientSequence, build_sequences, from_frame, to_frame
from mph.preprocessing.states import State


def _monats():
    return pd.DataFrame({
        "subject_id": [1, 1, 1, 2, 2, 3, 3, 3, 3],
        "monat_rel": [0, 1, 2, 0, 1, 0, 1, 2, 3],
        "zustand": [1, 0, 1, 1, 1, 1, 0, 0, 1],
    })


def test_from_monthly_states_ordnet_nach_monat() -> None:
    df = pd.DataFrame({"subject_id": [5, 5, 5], "monat_rel": [2, 0, 1], "zustand": [1, 1, 0]})
    s = PatientSequence.from_monthly_states(5, df)
    assert s.zustaende == [State.CONTACT, State.NO_CONTACT, State.CONTACT]


def test_filter_langlaufend_standard_drei() -> None:
    ids = [s.subject_id for s in build_sequences(_monats())]
    assert ids == [1, 3]               # Patient 2 hat nur 2 Monatszustaende


def test_filter_experimentell_anderer_wert() -> None:
    assert len(build_sequences(_monats(), langlaufend_min=1)) == 3
    assert [s.subject_id for s in build_sequences(_monats(), langlaufend_min=4)] == [3]


def test_parquet_roundtrip(tmp_path) -> None:
    seqs = build_sequences(_monats())
    df = to_frame(seqs)
    assert list(df.columns) == ["subject_id", "zustaende"]
    pfad = tmp_path / "s.parquet"
    df.to_parquet(pfad)
    wieder = from_frame(pd.read_parquet(pfad))
    assert [s.zustaende for s in wieder] == [s.zustaende for s in seqs]

# =======================
# Programm: test_states.py
# Datum: 20261105-0900
# Thema: Minimaltests Zustandsermittlung (Erstkontakt bis letzter Kontakt)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer die Zustandsermittlung (Start und Ende am Kontakt, Zustandsraum NO_CONTACT/CONTACT)."""
from __future__ import annotations

import pandas as pd

from mph.preprocessing.states import State, derive_monthly_states


def _synthetische_daten():
    events = pd.DataFrame({
        "subject_id": [1, 1, 2, 2],
        "starttime": [pd.Timestamp("2100-01-15"), pd.Timestamp("2100-03-05"),
                      pd.Timestamp("2100-01-10"), pd.Timestamp("2100-02-01")],
        "endtime": [pd.Timestamp("2100-01-20"), pd.Timestamp("2100-03-20"),
                    pd.Timestamp("2100-01-15"), pd.Timestamp("2100-02-10")],
    })
    index = pd.DataFrame({
        "subject_id": [1, 2],
        "first_contact": [pd.Timestamp("2100-01-15"), pd.Timestamp("2100-01-10")],
        "last_contact": [pd.Timestamp("2100-03-20"), pd.Timestamp("2100-02-10")],
        "dod": [pd.NaT, pd.Timestamp("2100-04-05")],
        "has_documented_death": [False, True],
    })
    return events, index


def test_zustandsraum_hat_zwei_zustaende() -> None:
    assert [z.name for z in State] == ["NO_CONTACT", "CONTACT"]


def test_startmonat_ist_erstkontakt_und_contact() -> None:
    z = derive_monthly_states(*_synthetische_daten())
    for _, gruppe in z.groupby("subject_id"):
        assert gruppe.sort_values("monat_rel")["zustand"].iloc[0] == State.CONTACT


def test_ueberlebender_endet_am_letzten_kontakt() -> None:
    z = derive_monthly_states(*_synthetische_daten())
    p1 = z[z["subject_id"] == 1].sort_values("monat_rel")
    assert list(p1["zustand"]) == [State.CONTACT, State.NO_CONTACT, State.CONTACT]


def test_death_endet_am_letzten_kontakt_ohne_luecke() -> None:
    # Tod im April, letzter Kontakt im Februar: Maerz/April gehoeren nicht zur Sequenz.
    z = derive_monthly_states(*_synthetische_daten())
    p2 = z[z["subject_id"] == 2].sort_values("monat_rel")
    assert list(p2["zustand"]) == [State.CONTACT, State.CONTACT]


def test_spalten_ohne_beobachtet() -> None:
    z = derive_monthly_states(*_synthetische_daten())
    assert list(z.columns) == ["subject_id", "monat_rel", "zustand"]


def test_beispiel_behandlung_monat_1_und_4() -> None:
    # Behandlung Monat 1 und 4, Tod Monat 5 -> CONTACT, NO_CONTACT, NO_CONTACT, CONTACT (Ende letzter Kontakt).
    events = pd.DataFrame({
        "subject_id": [7, 7],
        "starttime": [pd.Timestamp("2200-01-05"), pd.Timestamp("2200-04-03")],
        "endtime": [pd.Timestamp("2200-01-10"), pd.Timestamp("2200-04-08")],
    })
    index = pd.DataFrame({
        "subject_id": [7], "first_contact": [pd.Timestamp("2200-01-05")],
        "last_contact": [pd.Timestamp("2200-04-08")], "dod": [pd.Timestamp("2200-05-20")],
        "has_documented_death": [True],
    })
    z = derive_monthly_states(events, index).sort_values("monat_rel")
    assert list(z["zustand"]) == [State.CONTACT, State.NO_CONTACT, State.NO_CONTACT, State.CONTACT]

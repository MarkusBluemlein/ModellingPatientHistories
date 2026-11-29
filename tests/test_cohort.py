# =======================
# Programm: test_cohort.py
# Datum: 20261105-0900
# Thema: Minimaltests Bestand und Kohortenfluss (Ausschluesse, Kohortenfilter, Dev/Test)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer mph.preprocessing.cohort."""
from __future__ import annotations

import pandas as pd

from mph.preprocessing import cohort
from mph.preprocessing.labeling import Endpoint


def _index() -> pd.DataFrame:
    t = pd.Timestamp("2150-01-01")
    return pd.DataFrame({
        "subject_id": [1, 2, 3, 4],
        "last_contact": [t, pd.NaT, t, t],
        "inconsistent_mortality": [False, False, True, False],
        "has_documented_death": [True, False, True, False],
    })


def test_bestand_schliesst_ohne_kontakt_und_inkonsistent_aus() -> None:
    events = pd.DataFrame({"subject_id": [1, 3, 4, 4]})
    index_b, events_b, zeilen = cohort.bilde_bestand(_index(), events)
    assert list(index_b["subject_id"]) == [1, 4]
    assert sorted(events_b["subject_id"]) == [1, 4, 4]
    tabelle = cohort.als_tabelle(zeilen).set_index("schritt")
    assert tuple(tabelle.loc["0", ["n", "n_death"]]) == (4, 2)
    assert tuple(tabelle.loc["1", ["n", "n_death"]]) == (1, 0)
    assert tuple(tabelle.loc["2", ["n", "n_death"]]) == (1, 1)
    assert tuple(tabelle.loc["3", ["n", "n_death"]]) == (2, 1)


def test_kohortenfilter_zaehlt_je_laenge() -> None:
    laengen = pd.Series([1, 2, 3, 5], index=[10, 11, 12, 13])
    tod = pd.Series([True, False, True, False], index=[10, 11, 12, 13])
    zeilen = cohort.als_tabelle(cohort.zeilen_kohortenfilter(laengen, tod, 3)).set_index("schritt")
    assert tuple(zeilen.loc["4.1", ["n", "n_death"]]) == (1, 1)
    assert tuple(zeilen.loc["4.2", ["n", "n_death"]]) == (1, 0)
    assert tuple(zeilen.loc["5", ["n", "n_death"]]) == (2, 1)


def test_split_zeilen() -> None:
    zeilen = cohort.zeilen_split([Endpoint.DEATH, Endpoint.NO_DEATH, Endpoint.NO_DEATH],
                                 [Endpoint.DEATH])
    assert [(z["schritt"], z["n"], z["n_death"]) for z in zeilen] == [("6a", 3, 1), ("6b", 1, 1)]

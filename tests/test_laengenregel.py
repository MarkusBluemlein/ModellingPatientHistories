# =======================
# Programm: test_laengenregel.py
# Datum: 20261107-1100
# Thema: Tests der Laengen-Referenzregel (Schwelle, Richtung, Gleichstand, Vorhersage, JSON)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Tests fuer mph.model.laengenregel (Zusatzanalyse O-B)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from mph.model.laengenregel import LaengenRegel, folgenlaengen
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State

K, G = State.CONTACT, State.NO_CONTACT


def _folge(sid: int, laenge: int) -> PatientSequence:
    """Synthetische Folge der Laenge T: Kontakt am Anfang und Ende, dazwischen kontaktfrei."""
    return PatientSequence(sid, [K] + [G] * (laenge - 2) + [K] if laenge >= 2 else [K])


def test_folgenlaengen():
    assert list(folgenlaengen([_folge(1, 3), _folge(2, 7)])) == [3, 7]


def test_kurze_folgen_tod_schwelle_und_richtung():
    # DEATH: Laengen 3, 4, 5; NO_DEATH: 6, 8, 10 -> perfekte Trennung bei T <= 5
    sequenzen = [_folge(i, t) for i, t in enumerate([3, 4, 5, 6, 8, 10])]
    labels = [1, 1, 1, 0, 0, 0]
    regel = LaengenRegel().fit(sequenzen, labels)
    assert (regel.richtung, regel.schwelle) == ("kurz", 5)
    assert regel.balanced_accuracy_training == 1.0
    assert list(regel.predict(sequenzen)) == labels
    assert regel.n_unentscheidbar == 0


def test_lange_folgen_tod_richtung_lang():
    sequenzen = [_folge(i, t) for i, t in enumerate([3, 4, 5, 9, 12])]
    labels = [0, 0, 0, 1, 1]
    regel = LaengenRegel().fit(sequenzen, labels)
    assert (regel.richtung, regel.schwelle) == ("lang", 5)
    assert list(regel.predict(sequenzen)) == labels


def test_gleichstand_kleinste_schwelle_und_kurz():
    # Gleiche Laengen in beiden Klassen: keine Information; Regel "kurz" mit kleinster Schwelle
    sequenzen = [_folge(i, t) for i, t in enumerate([3, 4, 3, 4])]
    labels = [1, 1, 0, 0]
    regel = LaengenRegel().fit(sequenzen, labels)
    assert regel.richtung == "kurz" and regel.schwelle == 3
    assert regel.balanced_accuracy_training == pytest.approx(0.5)


def test_fehlende_klasse_bricht_ab():
    with pytest.raises(ValueError, match="beide Klassen"):
        LaengenRegel().fit([_folge(1, 3), _folge(2, 4)], [0, 0])


def test_predict_ohne_fit_bricht_ab():
    with pytest.raises(RuntimeError):
        LaengenRegel().predict([_folge(1, 3)])


def test_json_roundtrip_und_validierung(tmp_path):
    sequenzen = [_folge(i, t) for i, t in enumerate([3, 4, 5, 6, 8, 10])]
    regel = LaengenRegel().fit(sequenzen, [1, 1, 1, 0, 0, 0])
    pfad = regel.speichern(tmp_path / "laengenregel.json")
    geladen = LaengenRegel.laden(pfad)
    assert (geladen.schwelle, geladen.richtung) == (regel.schwelle, regel.richtung)
    assert np.array_equal(geladen.predict(sequenzen), regel.predict(sequenzen))
    inhalt = json.loads(pfad.read_text(encoding="utf-8"))
    assert set(inhalt) == {"format", "schwelle", "richtung", "balanced_accuracy_dev"}
    inhalt["richtung"] = "seitlich"
    pfad.write_text(json.dumps(inhalt), encoding="utf-8")
    with pytest.raises(ValueError, match="Richtung"):
        LaengenRegel.laden(pfad)

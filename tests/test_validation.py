"""Minimaltests fuer Splits, Split-Invarianten und CrossValidator."""
from __future__ import annotations

import pandas as pd
import pytest

from mph.evaluation.validation import (
    CrossValidator,
    DataSplit,
    pruefe_split_invarianten,
    stratified_patient_split,
    train_test_split_patients,
)
from mph.model.classifier import MarkovLogLikelihoodClassifier
from mph.preprocessing.labeling import Endpoint
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State


def _daten():
    kein_tod = [PatientSequence(i, [State.CONTACT, State.NO_CONTACT, State.NO_CONTACT, State.CONTACT])
                for i in range(12)]
    tod = [PatientSequence(100 + i, [State.CONTACT, State.CONTACT, State.NO_CONTACT, State.CONTACT])
           for i in range(12)]
    sequenzen = kein_tod + tod
    labels = ([Endpoint.NO_DEATH] * 12) + ([Endpoint.DEATH] * 12)
    return sequenzen, labels


def _label_je_id(sequenzen, labels):
    return pd.Series({s.subject_id: int(y) for s, y in zip(sequenzen, labels)})


def test_split_ohne_ueberlappung() -> None:
    _, labels = _daten()
    folds = stratified_patient_split(labels, n_splits=4, seed=42)
    for train_idx, test_idx in folds:
        assert set(train_idx).isdisjoint(set(test_idx))


def test_train_test_split_liefert_datasplit() -> None:
    sequenzen, labels = _daten()
    split = train_test_split_patients(sequenzen, labels, test_anteil=0.25, seed=42)
    assert isinstance(split, DataSplit)
    ids_dev = {s.subject_id for s in split.dev_sequences}
    ids_test = {s.subject_id for s in split.test_sequences}
    assert ids_dev.isdisjoint(ids_test)


def test_split_invarianten_akzeptiert_gueltig() -> None:
    sequenzen, labels = _daten()
    label_je_id = _label_je_id(sequenzen, labels)
    zuordnung = pd.DataFrame({
        "subject_id": [s.subject_id for s in sequenzen],
        "gruppe": (["dev"] * 6 + ["test"] * 6) * 2,
    })
    pruefe_split_invarianten(zuordnung, label_je_id)   # darf nicht werfen


def test_split_invarianten_meldet_doppelte_id() -> None:
    label_je_id = pd.Series({1: 0, 2: 1})
    zuordnung = pd.DataFrame({"subject_id": [1, 1], "gruppe": ["dev", "test"]})
    with pytest.raises(ValueError):
        pruefe_split_invarianten(zuordnung, label_je_id)


def test_split_invarianten_meldet_fehlende_klasse() -> None:
    label_je_id = pd.Series({1: 0, 2: 0, 3: 1, 4: 1})
    # dev enthaelt nur Klasse 0 -> Verletzung
    zuordnung = pd.DataFrame({"subject_id": [1, 2, 3, 4],
                              "gruppe": ["dev", "dev", "test", "test"]})
    with pytest.raises(ValueError):
        pruefe_split_invarianten(zuordnung, label_je_id)


def test_cross_validator_liefert_konfusion_und_zusammenfassung() -> None:
    sequenzen, labels = _daten()
    modell = MarkovLogLikelihoodClassifier(alpha=1.0)
    ergebnis = CrossValidator(n_splits=2, seed=42).evaluate(modell, sequenzen, labels)
    assert list(ergebnis["fold"]) == ["0", "1", "mittel", "streuung", "gesamt"]
    for spalte in ("tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "f1",
                   "no_information_rate", "n_unentscheidbar"):
        assert spalte in ergebnis.columns
    gesamt = ergebnis[ergebnis["fold"] == "gesamt"].iloc[0]
    assert gesamt["tn"] + gesamt["fp"] + gesamt["fn"] + gesamt["tp"] == len(sequenzen)

# =======================
# Programm: test_classifier.py
# Datum: 20261105-0900
# Thema: Minimaltests Markov-Ketten-Klassifikator (Ketten je Klasse, ML-Entscheidung, Konvention)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer MarkovLogLikelihoodClassifier (ohne Klassenprior)."""
from __future__ import annotations

import numpy as np
import pytest

from mph.model.classifier import MarkovLogLikelihoodClassifier
from mph.preprocessing.labeling import Endpoint
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State

G, K = State.NO_CONTACT, State.CONTACT
KT, T = Endpoint.NO_DEATH, Endpoint.DEATH   # kein Tod, Tod


def _daten(n_kein_tod=9, n_tod=1):
    kein_tod = [PatientSequence(i, [K, G, G, G, K]) for i in range(n_kein_tod)]
    tod = [PatientSequence(100 + i, [K, K, G, K, K]) for i in range(n_tod)]
    return kein_tod + tod, [KT] * n_kein_tod + [T] * n_tod


def test_eine_kette_je_klasse_mit_pi() -> None:
    modell = MarkovLogLikelihoodClassifier().fit(*_daten())
    assert modell.klassen == [0, 1]
    for k in modell.klassen:
        assert np.allclose(modell.ketten[k].anfangsverteilung, [0.0, 1.0])


def test_kein_klassenprior_mehr() -> None:
    modell = MarkovLogLikelihoodClassifier().fit(*_daten())
    assert not hasattr(modell, "prior") and not hasattr(modell, "klassen_prior")
    assert not hasattr(modell, "predict_proba")


def test_entscheidung_folgt_dem_log_likelihood_quotienten() -> None:
    modell = MarkovLogLikelihoodClassifier(alpha=1.0).fit(*_daten())
    x = [PatientSequence(1, [K, K, K, K]), PatientSequence(2, [K, G, G, G])]
    quotient = modell.log_likelihood_ratio(x)
    assert np.array_equal(modell.predict(x), (quotient > 0).astype(int))
    assert modell.predict(x).tolist() == [int(T), int(KT)]


def test_entscheidung_unabhaengig_vom_klassenverhaeltnis() -> None:
    # Die Verlaeufe einer Klasse zu vervielfachen aendert die relativen Haeufigkeiten der
    # Ketten nicht -> ohne Klassenprior bleiben alle Entscheidungen gleich.
    x = [PatientSequence(1, [K, K, G, K]), PatientSequence(2, [K, G, G, K]),
         PatientSequence(3, [K, K, K])]
    ausgewogen = MarkovLogLikelihoodClassifier(alpha=1.0).fit(*_daten(5, 5))
    unausgewogen = MarkovLogLikelihoodClassifier(alpha=1.0).fit(*_daten(45, 5))
    assert np.array_equal(ausgewogen.predict(x), unausgewogen.predict(x))


def test_unentscheidbar_konvention_no_death() -> None:
    modell = MarkovLogLikelihoodClassifier(alpha=0.0).fit(*_daten())
    # Start in NO_CONTACT ist unter beiden Ketten unmoeglich (pi = (0, 1)).
    pred = modell.predict([PatientSequence(5, [G, K]), PatientSequence(6, [K, G, K])])
    assert modell.n_unentscheidbar == 1
    assert pred[0] == int(KT)


def test_drei_klassen_moeglich() -> None:
    seqs = [PatientSequence(1, [K, G, G]), PatientSequence(2, [K, K, G]),
            PatientSequence(3, [K, K, K])]
    modell = MarkovLogLikelihoodClassifier(alpha=1.0).fit(seqs, [0, 1, 2])
    assert modell.klassen == [0, 1, 2]
    assert modell.log_likelihoods(seqs).shape == (3, 3)
    with pytest.raises(ValueError):
        modell.log_likelihood_ratio(seqs)


def test_mindestens_zwei_klassen() -> None:
    with pytest.raises(ValueError):
        MarkovLogLikelihoodClassifier().fit([PatientSequence(1, [K, G])], [KT])

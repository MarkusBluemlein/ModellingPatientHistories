# =======================
# Programm: test_markov_chain.py
# Datum: 20261105-0900
# Thema: Minimaltests Markov-Kette (Anfangsverteilung, Uebergaenge, Glaettung, Nullzeile)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer DiscreteMarkovChain (pi, P, log-Likelihood)."""
from __future__ import annotations

import numpy as np
import pytest

from mph.model.markov_chain import (
    DiscreteMarkovChain,
    estimate_initial_distribution,
    estimate_transition_matrix,
)
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State

G, K = State.NO_CONTACT, State.CONTACT


def _seqs():
    return [PatientSequence(1, [K, G, G, K]), PatientSequence(2, [K, K, G])]


def test_anfangsverteilung_aus_startzustaenden() -> None:
    kette = DiscreteMarkovChain().fit(_seqs())
    assert np.allclose(kette.anfangsverteilung, [0.0, 1.0])      # Startregel: CONTACT


def test_anfangsverteilung_gemischt_und_leer() -> None:
    assert np.allclose(estimate_initial_distribution(np.array([1.0, 3.0])), [0.25, 0.75])
    with pytest.raises(ValueError):
        estimate_initial_distribution(np.array([0.0, 0.0]))


def test_uebergaenge_relative_haeufigkeiten() -> None:
    kette = DiscreteMarkovChain().fit(_seqs())
    # Uebergaenge: K->G, G->G, G->K, K->K, K->G  => G: [1,1], K: [2,1]
    assert np.allclose(kette.uebergangsmatrix, [[0.5, 0.5], [2 / 3, 1 / 3]])
    assert np.allclose(kette.uebergangsmatrix.sum(axis=1), 1.0)


def test_log_likelihood_enthaelt_startterm() -> None:
    kette = DiscreteMarkovChain().fit(_seqs())
    s = PatientSequence(9, [K, G, K])
    erwartet = np.log(1.0) + np.log(2 / 3) + np.log(0.5)
    assert np.isclose(kette.log_likelihood(s), erwartet)
    # Start in NO_CONTACT ist unter pi = (0, 1) unmoeglich
    assert kette.log_likelihood(PatientSequence(8, [G, G])) == float("-inf")


def test_glaettung_auf_alle_zellen_der_2x2_matrix() -> None:
    m = estimate_transition_matrix(np.array([[2.0, 0.0], [1.0, 1.0]]), alpha=1.0)
    assert np.allclose(m, [[0.75, 0.25], [0.5, 0.5]])


def test_nullzeile_ohne_glaettung_wirft() -> None:
    with pytest.raises(ValueError):
        estimate_transition_matrix(np.array([[0.0, 0.0], [1.0, 1.0]]), alpha=0.0)


def test_nicht_angepasst_wirft() -> None:
    with pytest.raises(RuntimeError):
        DiscreteMarkovChain().log_likelihood(PatientSequence(1, [K]))

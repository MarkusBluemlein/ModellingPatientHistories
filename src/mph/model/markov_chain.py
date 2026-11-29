# =======================
# Programm: markov_chain.py
# Datum: 20261105-0900
# Thema: Zeit-diskrete Markov-Kette erster Ordnung (Anfangsverteilung, Uebergangsmatrix, Log-Likelihood)
# Annahmen: Sequenzen auf {NO_CONTACT, CONTACT}, enden am letzten Kontakt; der Tod ist Endpunkt, kein Zustand.
# Quelle: Norris 1997, Kap. 1.1 und Abschn. 1.10; Rabiner 1989, Abschn. II, Gl. (40a); Anderson & Goodman 1957
# =======================
"""Zeit-diskrete Markov-Kette (discrete-time Markov chain) erster Ordnung.

Eine Kette besteht aus drei Bestandteilen (Norris 1997):
1. Zustandsraum S = {NO_CONTACT, CONTACT} (State),
2. Anfangsverteilung pi mit pi(i) = P(S_1 = i),
3. Uebergangsmatrix P mit p_ij = P(S_t+1 = j | S_t = i), Zeilensumme 1.

Beide Parameter werden per Maximum-Likelihood aus den Sequenzen EINER Klasse geschaetzt:
pi als relative Haeufigkeit der Startzustaende (Rabiner 1989, Gl. 40a), P als
zeilenweise normierte Uebergangszaehlungen (Anderson & Goodman 1957).

Endpunkt statt Zustand: Der Zustandsraum der Kette ist {NO_CONTACT, CONTACT}. Der Endpunkt
"DEATH" ist das Label der Sequenz (aus dem dokumentierten Tod abgeleitet) und kein
Zustand der Kette. Jede Sequenz endet am letzten Kontakt.

Anfangsverteilung: Nach der Startregel beginnt jede Sequenz mit CONTACT. Die Schaetzung
ergibt daher pi = (0, 1) in jeder Klasse; der Startterm log pi(CONTACT) = 0 veraendert keine
Log-Likelihood. pi wird dennoch geschaetzt, gespeichert und verwendet, damit die Kette
vollstaendig definiert ist und eine abweichende Datenlage sichtbar wuerde (ein Verlauf,
der mit NO_CONTACT beginnt, haette die Wahrscheinlichkeit 0).

Glaettung: glaettung_alpha > 0 addiert alpha auf jede Zelle der Zaehlmatrix (Laplace).
Die Anfangsverteilung wird nicht geglaettet, denn sie ist durch das Datendesign festgelegt.
"""
from __future__ import annotations

import numpy as np

from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State

N_STATES = len(State)   # 2: NO_CONTACT, CONTACT


def estimate_initial_distribution(startzaehlungen: np.ndarray) -> np.ndarray:
    """Schaetzt die Anfangsverteilung pi als relative Haeufigkeit der Startzustaende.

    Args:
        startzaehlungen: Vektor der Laenge N_STATES (Anzahl Sequenzen je Startzustand).

    Returns:
        Wahrscheinlichkeitsvektor pi (Summe 1).

    Raises:
        ValueError: wenn keine Startzustaende vorliegen (leere Klasse).
    """
    summe = float(np.sum(startzaehlungen))
    if summe <= 0.0:
        raise ValueError("Anfangsverteilung undefiniert: keine Sequenzen in dieser Klasse.")
    return np.asarray(startzaehlungen, dtype=float) / summe


def estimate_transition_matrix(zaehlungen: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """Schaetzt die Uebergangsmatrix als zeilenweise relative Haeufigkeiten.

    Args:
        zaehlungen: N_STATES x N_STATES-Matrix beobachteter Uebergaenge.
        alpha: Laplace-Glaettung je Zelle; 0.0 = keine Glaettung (Standard).

    Returns:
        Zeilenweise normierte Uebergangsmatrix.

    Raises:
        ValueError: wenn eine Zeile ohne Glaettung keinen beobachteten Uebergang hat
            (Nullzeile: Zeile undefiniert).
    """
    matrix = np.asarray(zaehlungen, dtype=float) + alpha
    zeilensummen = matrix.sum(axis=1, keepdims=True)
    for zustand in State:
        if zeilensummen[int(zustand), 0] <= 0.0:
            raise ValueError(
                f"Nullzeile fuer Zustand {zustand.name}: kein beobachteter Uebergang und "
                f"keine Glaettung (alpha = 0). Datenlage pruefen oder alpha > 0 waehlen."
            )
    return matrix / zeilensummen


def _log(p: float) -> float:
    """Natuerlicher Logarithmus mit log(0) = -inf (ohne Laufzeitwarnung)."""
    return float(np.log(p)) if p > 0.0 else float("-inf")


class DiscreteMarkovChain:
    """Markov-Kette erster Ordnung einer Klasse: Anfangsverteilung und Uebergangsmatrix."""

    def __init__(self, alpha: float = 0.0) -> None:
        """Setzt die Glaettung; die Parameter entstehen erst bei fit()."""
        self.alpha = alpha
        self.anfangsverteilung: np.ndarray | None = None
        self.uebergangsmatrix: np.ndarray | None = None

    def fit(self, sequenzen: list[PatientSequence]) -> "DiscreteMarkovChain":
        """Schaetzt pi und P aus den Sequenzen einer Klasse (Maximum-Likelihood)."""
        starts, uebergaenge = self._zaehle(sequenzen)
        self.anfangsverteilung = estimate_initial_distribution(starts)
        self.uebergangsmatrix = estimate_transition_matrix(uebergaenge, self.alpha)
        return self

    def log_likelihood(self, sequenz: PatientSequence) -> float:
        """Log-Likelihood eines Zustandspfades: log pi(s_1) + Summe log p(s_t -> s_t+1).

        Eine Wahrscheinlichkeit 0 liefert -inf; der Pfad ist unter dieser Kette unmoeglich.

        Raises:
            RuntimeError: wenn die Kette nicht angepasst ist.
            ValueError: bei leerer Sequenz.
        """
        if self.anfangsverteilung is None or self.uebergangsmatrix is None:
            raise RuntimeError("Markov-Kette ist nicht angepasst; bitte zuerst fit() aufrufen.")
        if not sequenz.zustaende:
            raise ValueError("Leere Sequenz hat keine Log-Likelihood.")
        wert = _log(self.anfangsverteilung[int(sequenz.zustaende[0])])
        for a, b in zip(sequenz.zustaende[:-1], sequenz.zustaende[1:]):
            wert += _log(self.uebergangsmatrix[int(a), int(b)])
        return wert

    @staticmethod
    def _zaehle(sequenzen: list[PatientSequence]) -> tuple[np.ndarray, np.ndarray]:
        """Zaehlt Startzustaende (Vektor) und Uebergaenge (Matrix)."""
        starts = np.zeros(N_STATES)
        uebergaenge = np.zeros((N_STATES, N_STATES))
        for sequenz in sequenzen:
            if not sequenz.zustaende:
                continue
            starts[int(sequenz.zustaende[0])] += 1.0
            for a, b in zip(sequenz.zustaende[:-1], sequenz.zustaende[1:]):
                uebergaenge[int(a), int(b)] += 1.0
        return starts, uebergaenge

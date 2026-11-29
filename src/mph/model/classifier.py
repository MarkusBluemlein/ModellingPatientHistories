# =======================
# Programm: classifier.py
# Datum: 20261105-0900
# Thema: Markov-Ketten-Klassifikator (eine Kette je Klasse, Entscheidung ueber den Log-Likelihood-Quotienten)
# Annahmen: Labels als ganze Zahlen (Endpoint); Sequenzen enden am letzten Kontakt.
# Quelle: Durbin et al. 1998, Kap. 3.1 (DOI 10.1017/CBO9780511790492);
#         Rabiner 1989, Abschn. VI.B, Gl. (114) (DOI 10.1109/5.18626)
# =======================
"""Markov-Ketten-Klassifikator: je Klasse eine Markov-Kette, Maximum-Likelihood-Entscheidung.

Bestandteile:
1. Je Klasse c eine Markov-Kette (pi_c, P_c), geschaetzt per Maximum-Likelihood aus den
   Trainingssequenzen dieser Klasse (DiscreteMarkovChain).
2. Log-Likelihood eines Verlaufs x unter Kette c:
       l_c(x) = log pi_c(s_1) + Summe log p_c(s_t -> s_t+1)
3. Entscheidungsregel (Maximum-Likelihood-Entscheidungsregel): Es gewinnt die Klasse, unter
   deren Kette der Verlauf am wahrscheinlichsten ist (argmax_c l_c(x)). Bei zwei Klassen ist
   das gleichbedeutend mit dem Log-Likelihood-Quotienten
       Lambda(x) = l_death(x) - l_no_death(x) > 0  =>  "DEATH".

Klassenhaeufigkeiten gehen NICHT in die Entscheidung ein (kein Klassenprior). Die Regel
gewichtet beide Klassen gleich; das ist in der Arbeit als bewusste Festlegung begruendet.

Konvention bei Gleichstand: Ist die Log-Likelihood unter mehreren Ketten gleich gross, gewinnt
die Klasse mit dem kleinsten Label (0 = NO_DEATH). Ist ein Verlauf unter allen Ketten
unmoeglich (alle l_c = -inf, nur bei alpha = 0 denkbar), gilt dieselbe Konvention; solche
Faelle zaehlt n_unentscheidbar.

Die Klassen werden generisch behandelt (eine Kette je vorkommendem Label), damit spaeter
auch mehr als zwei Endpunkte moeglich sind.
"""
from __future__ import annotations

import numpy as np

from mph.model.markov_chain import DiscreteMarkovChain
from mph.preprocessing.sequences import PatientSequence


class MarkovLogLikelihoodClassifier:
    """Klassifikator aus je einer Markov-Kette pro Klasse (Maximum-Likelihood-Entscheidung)."""

    def __init__(self, alpha: float = 0.0) -> None:
        """Setzt die Glaettung (Standard 0.0); die Ketten entstehen bei fit()."""
        self.alpha = alpha
        self.klassen: list[int] = []                      # sortierte Klassenlabels
        self.ketten: dict[int, DiscreteMarkovChain] = {}  # Klasse -> Kette
        self.n_unentscheidbar = 0

    # --- Training --------------------------------------------------------------
    def fit(self, sequenzen: list[PatientSequence],
            labels: list[int]) -> "MarkovLogLikelihoodClassifier":
        """Schaetzt je Klasse eine Kette aus den Sequenzen dieser Klasse."""
        if len(sequenzen) != len(labels):
            raise ValueError("Anzahl Sequenzen und Labels stimmt nicht ueberein.")
        labels = [int(y) for y in labels]
        self.klassen = sorted(set(labels))
        if len(self.klassen) < 2:
            raise ValueError("Fuer die Klassifikation werden mindestens zwei Klassen benoetigt.")
        self.ketten = {}
        for klasse in self.klassen:
            sequenzen_k = [s for s, y in zip(sequenzen, labels) if y == klasse]
            self.ketten[klasse] = self._fit_klasse(sequenzen_k)
        return self

    def _fit_klasse(self, sequenzen_k: list[PatientSequence]) -> DiscreteMarkovChain:
        """Schaetzt die Kette EINER Klasse (Anfangsverteilung und Uebergangsmatrix)."""
        return DiscreteMarkovChain(self.alpha).fit(sequenzen_k)

    # --- Anwendung ---------------------------------------------------------------
    def _pruefe_fitted(self) -> None:
        """Stellt sicher, dass fit() gelaufen ist."""
        if not self.ketten:
            raise RuntimeError("Klassifikator ist nicht angepasst; bitte zuerst fit() aufrufen.")

    def log_likelihoods(self, sequenzen: list[PatientSequence]) -> np.ndarray:
        """Log-Likelihoods l_c(x) je Sequenz und Klasse (Form n x K, Spalten = self.klassen).

        Setzt n_unentscheidbar auf die Zahl der Verlaeufe, die unter allen Ketten unmoeglich
        sind (alle Eintraege der Zeile -inf).
        """
        self._pruefe_fitted()
        werte = np.array([[self.ketten[k].log_likelihood(s) for k in self.klassen]
                          for s in sequenzen], dtype=float).reshape(len(sequenzen),
                                                                    len(self.klassen))
        self.n_unentscheidbar = int(np.all(np.isneginf(werte), axis=1).sum())
        return werte

    def log_likelihood_ratio(self, sequenzen: list[PatientSequence]) -> np.ndarray:
        """Log-Likelihood-Quotient Lambda(x) = l_1(x) - l_0(x) (nur fuer zwei Klassen).

        Positive Werte sprechen fuer Klasse 1 (DEATH). Bei -inf unter beiden Ketten ist
        der Quotient undefiniert (NaN).

        Raises:
            ValueError: wenn der Klassifikator nicht genau zwei Klassen hat.
        """
        werte = self.log_likelihoods(sequenzen)
        if len(self.klassen) != 2:
            raise ValueError("Der Log-Likelihood-Quotient ist nur fuer zwei Klassen definiert.")
        with np.errstate(invalid="ignore"):
            return werte[:, 1] - werte[:, 0]

    def predict(self, sequenzen: list[PatientSequence]) -> np.ndarray:
        """Ordnet jede Sequenz der Klasse mit der groessten Log-Likelihood zu (argmax).

        Gleichstand und unter allen Ketten unmoegliche Verlaeufe: Klasse mit dem kleinsten
        Label (NO_DEATH); letztere werden in n_unentscheidbar gezaehlt.
        """
        werte = self.log_likelihoods(sequenzen)
        unmoeglich = np.all(np.isneginf(werte), axis=1)
        werte[unmoeglich] = 0.0                    # alle gleich -> argmax waehlt Klasse 0
        return np.array(self.klassen)[np.argmax(werte, axis=1)]

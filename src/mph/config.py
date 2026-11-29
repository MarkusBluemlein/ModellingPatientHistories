# =======================
# Programm: config.py
# Datum: 20261007-1610
# Thema: Zentrale Laufkonfiguration (Params, load_params)
# Annahmen: params.json im Projektwurzelverzeichnis; fehlende optionale Felder erhalten Standardwerte.
# =======================
"""Zentrale Laufkonfiguration des Markov-Ketten-Klassifikators.

Alle Parameter eines Laufs stehen in einer unveraenderlichen dataclass und werden aus
einer params.json geladen. Optionale Parameter haben Standardwerte, die sowohl beim
direkten Erzeugen von Params als auch beim Laden aus params.json gelten:

- langlaufend_min = 3: Mindestzahl an Monatszustaenden je Patient (Kohortenfilter).
  Andere Werte sind fuer Experimente zulaessig (>= 1).
- glaettung_alpha = 0.0: keine Glaettung (Maximum-Likelihood-Schaetzung).
- exp_id = "": kein Experiment-Unterordner (wird von der CLI je Lauf gesetzt).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LANGLAUFEND_MIN_STANDARD = 3
GLAETTUNG_ALPHA_STANDARD = 0.0


@dataclass(frozen=True, slots=True)
class Params:
    """Unveraenderliche Laufkonfiguration.

    Attributes:
        daten_pfad: Verzeichnis der Zwischenartefakte (data/derived).
        ausgabe_pfad: Verzeichnis der Ergebnisse (output).
        seed: Startwert fuer alle Zufallsoperationen (Split, Faltungen, Auswahl).
        test_anteil: Anteil der Testdaten (0 < test_anteil < 1).
        n_splits: Zahl der Faltungen der Kreuzvalidierung (>= 2).
        langlaufend_min: Mindestzahl an Monatszustaenden je Patient; Standard 3.
        glaettung_alpha: Staerke einer Laplace-Glaettung der Uebergaenge; Standard 0.0.
        exp_id: Experiment-Unterordner exp<JJJJMMTT>-<n>; "" = kein Unterordner.
    """

    daten_pfad: Path
    ausgabe_pfad: Path
    seed: int
    test_anteil: float
    n_splits: int
    langlaufend_min: int = LANGLAUFEND_MIN_STANDARD
    glaettung_alpha: float = GLAETTUNG_ALPHA_STANDARD
    exp_id: str = ""

    def __post_init__(self) -> None:
        """Prueft die Werte und wandelt die Pfade in Path um."""
        object.__setattr__(self, "daten_pfad", Path(self.daten_pfad))
        object.__setattr__(self, "ausgabe_pfad", Path(self.ausgabe_pfad))
        if self.langlaufend_min < 1:
            raise ValueError("langlaufend_min muss >= 1 sein")
        if self.glaettung_alpha < 0:
            raise ValueError("glaettung_alpha muss >= 0 sein")
        if not 0.0 < self.test_anteil < 1.0:
            raise ValueError("test_anteil muss zwischen 0 und 1 liegen")
        if self.n_splits < 2:
            raise ValueError("n_splits muss >= 2 sein")

    def als_dict(self) -> dict:
        """Parametersatz als JSON-faehiges Dictionary (Pfade als Zeichenketten)."""
        return {
            "daten_pfad": str(self.daten_pfad),
            "ausgabe_pfad": str(self.ausgabe_pfad),
            "seed": self.seed,
            "test_anteil": self.test_anteil,
            "n_splits": self.n_splits,
            "langlaufend_min": self.langlaufend_min,
            "glaettung_alpha": self.glaettung_alpha,
        }


def load_params(pfad: Path) -> Params:
    """Liest params.json und liefert eine validierte Params-Instanz.

    Pflichtfelder: daten_pfad, ausgabe_pfad, seed, test_anteil, n_splits.
    Fehlen langlaufend_min oder glaettung_alpha, gelten die Standardwerte.

    Raises:
        KeyError: wenn ein Pflichtfeld fehlt.
        ValueError: bei unzulaessigen Werten.
    """
    daten = json.loads(Path(pfad).read_text(encoding="utf-8"))
    return Params(
        daten_pfad=Path(daten["daten_pfad"]),
        ausgabe_pfad=Path(daten["ausgabe_pfad"]),
        seed=int(daten["seed"]),
        test_anteil=float(daten["test_anteil"]),
        n_splits=int(daten["n_splits"]),
        langlaufend_min=int(daten.get("langlaufend_min", LANGLAUFEND_MIN_STANDARD)),
        glaettung_alpha=float(daten.get("glaettung_alpha", GLAETTUNG_ALPHA_STANDARD)),
        exp_id=str(daten.get("exp_id", "")),
    )

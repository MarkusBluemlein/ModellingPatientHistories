# =======================
# Programm: laengenregel.py
# Datum: 20261107-1100
# Thema: Laengen-Referenzregel (Zusatzanalyse O-B): Entscheidung allein ueber die Folgenlaenge T
# Annahmen: Labels als ganze Zahlen (0 = NO_DEATH, 1 = DEATH); Sequenzen enden am letzten Kontakt.
# Quelle: Durbin et al. 1998, S. 74 (Laengeneffekt des Log-Likelihood-Quotienten,
#         DOI 10.1017/CBO9780511790492); Brodersen et al. 2010 (balanced accuracy,
#         DOI 10.1109/ICPR.2010.764)
# =======================
"""Laengen-Referenzregel: Vergleichsmassstab, der nur die Laenge eines Verlaufs kennt.

Zweck: Der Log-Likelihood-Quotient des Markov-Ketten-Klassifikators summiert ueber alle
Uebergaenge eines Verlaufs und haengt nur von der Zahl der Kontaktmonate, der kontaktfreien
Monate und der Kontaktphasen ab. Unterscheiden sich die Klassen in der Folgenlaenge T, traegt
schon die Laenge zur Trennung bei. Die Referenzregel misst, wie weit man mit T allein kommt;
der Abstand des Klassifikators zu ihr zeigt, was die Zusammensetzung der Kontaktabfolge
darueber hinaus beitraegt (Forschungsfrage, Abschnitt 6.5.4).

Regel (vor dem finalen Test festgelegt):
- Richtung "kurz": DEATH, wenn T <= t*;  Richtung "lang": DEATH, wenn T > t*.
- Schwelle t* und Richtung werden NUR auf den Trainingsdaten (Dev bzw. Trainingsfaltung)
  gewaehlt: Kandidaten sind alle dort vorkommenden Laengen; gewaehlt wird die Kombination
  mit der hoechsten balanced accuracy. Gleichstand: Richtung "kurz" vor "lang", dann die
  kleinere Schwelle (deterministisch).
- Auf den Testteil wird die Regel genau einmal angewandt (Schritt des finalen Tests).

Die Regel hat keine unentscheidbaren Faelle; n_unentscheidbar ist immer 0. Damit passt sie
in dieselbe Kreuzvalidierung wie der Klassifikator (CrossValidator, fit/predict).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mph.preprocessing.sequences import PatientSequence

POSITIV = 1          # Label "DEATH"
RICHTUNGEN = ("kurz", "lang")
LAENGENREGEL_FORMAT = "laengen-referenzregel"   # Formatkennung des JSON (ohne Versionsnummer)


def folgenlaengen(sequenzen: list[PatientSequence]) -> np.ndarray:
    """Folgenlaenge T (Zahl der Monatszustaende) je Verlauf."""
    return np.array([len(s.zustaende) for s in sequenzen], dtype=int)


def _balanced_accuracy_je_schwelle(laengen: np.ndarray, y: np.ndarray,
                                   schwellen: np.ndarray) -> np.ndarray:
    """Balanced accuracy der Regel "DEATH, wenn T <= t" fuer jede Schwelle t (vektorisiert).

    Recall = Anteil der DEATH-Verlaeufe mit T <= t; Spezifitaet = Anteil der
    NO_DEATH-Verlaeufe mit T > t. Die Richtung "lang" ergibt 1 - Wert (Komplement).
    """
    t_death = np.sort(laengen[y == POSITIV])
    t_kein = np.sort(laengen[y != POSITIV])
    recall = np.searchsorted(t_death, schwellen, side="right") / len(t_death)
    spezifitaet = 1.0 - np.searchsorted(t_kein, schwellen, side="right") / len(t_kein)
    return (recall + spezifitaet) / 2


class LaengenRegel:
    """Referenzregel ueber die Folgenlaenge T mit Schwelle und Richtung aus den Trainingsdaten."""

    def __init__(self) -> None:
        """Legt eine noch nicht angepasste Regel an."""
        self.schwelle: int | None = None
        self.richtung: str | None = None
        self.balanced_accuracy_training: float | None = None
        self.n_unentscheidbar = 0           # Schnittstelle wie beim Klassifikator; stets 0

    def fit(self, sequenzen: list[PatientSequence], labels) -> "LaengenRegel":
        """Waehlt Schwelle und Richtung mit der hoechsten balanced accuracy auf den Trainingsdaten.

        Raises:
            ValueError: wenn eine der beiden Klassen in den Trainingsdaten fehlt.
        """
        laengen = folgenlaengen(sequenzen)
        y = np.array([int(label) for label in labels], dtype=int)
        if not ((y == POSITIV).any() and (y != POSITIV).any()):
            raise ValueError("Laengenregel braucht beide Klassen in den Trainingsdaten.")
        schwellen = np.unique(laengen)
        ba_kurz = _balanced_accuracy_je_schwelle(laengen, y, schwellen)
        ba_lang = 1.0 - ba_kurz
        # argmax liefert bei Gleichstand den ersten Index = kleinste Schwelle; "kurz" zuerst.
        i_kurz, i_lang = int(np.argmax(ba_kurz)), int(np.argmax(ba_lang))
        if ba_kurz[i_kurz] >= ba_lang[i_lang]:
            self.richtung, i, ba = "kurz", i_kurz, ba_kurz[i_kurz]
        else:
            self.richtung, i, ba = "lang", i_lang, ba_lang[i_lang]
        self.schwelle = int(schwellen[i])
        self.balanced_accuracy_training = float(ba)
        return self

    def predict(self, sequenzen: list[PatientSequence]) -> np.ndarray:
        """Vorhersage 1 (DEATH) oder 0 (NO_DEATH) allein aus der Folgenlaenge."""
        if self.schwelle is None:
            raise RuntimeError("Laengenregel ist nicht angepasst (fit aufrufen).")
        laengen = folgenlaengen(sequenzen)
        kurz = laengen <= self.schwelle
        return (kurz if self.richtung == "kurz" else ~kurz).astype(int)

    # --- Serialisierung -------------------------------------------------------
    def als_dict(self) -> dict:
        """Inhalt des JSON: Formatkennung, Schwelle, Richtung, balanced accuracy auf Dev."""
        return {"format": LAENGENREGEL_FORMAT, "schwelle": self.schwelle,
                "richtung": self.richtung,
                "balanced_accuracy_dev": self.balanced_accuracy_training}

    def speichern(self, pfad: Path) -> Path:
        """Speichert die angepasste Regel als JSON (nur Schwelle und Richtung, keine Patientendaten)."""
        if self.schwelle is None:
            raise RuntimeError("Laengenregel ist nicht angepasst (fit aufrufen).")
        pfad = Path(pfad)
        pfad.parent.mkdir(parents=True, exist_ok=True)
        pfad.write_text(json.dumps(self.als_dict(), indent=2, ensure_ascii=False),
                        encoding="utf-8")
        return pfad

    @classmethod
    def laden(cls, pfad: Path) -> "LaengenRegel":
        """Liest eine gespeicherte Regel und prueft Format, Schwelle und Richtung.

        Raises:
            ValueError: bei falscher Formatkennung, Richtung oder Schwelle.
        """
        inhalt = json.loads(Path(pfad).read_text(encoding="utf-8"))
        if inhalt.get("format") != LAENGENREGEL_FORMAT:
            raise ValueError(f"Unerwartetes Format der Laengenregel: {inhalt.get('format')!r}")
        if inhalt.get("richtung") not in RICHTUNGEN:
            raise ValueError(f"Unbekannte Richtung: {inhalt.get('richtung')!r}")
        if not isinstance(inhalt.get("schwelle"), int) or inhalt["schwelle"] < 1:
            raise ValueError(f"Ungueltige Schwelle: {inhalt.get('schwelle')!r}")
        regel = cls()
        regel.schwelle = int(inhalt["schwelle"])
        regel.richtung = inhalt["richtung"]
        regel.balanced_accuracy_training = inhalt.get("balanced_accuracy_dev")
        return regel

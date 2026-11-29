# =======================
# Programm: experiment.py
# Datum: 20260823-1322
# Thema: Experiment-Verwaltung (Ordnernamen exp<JJJJMMTT>-<n> erzeugen und finden)
# Annahmen: Experimente sind Unterordner unter daten_pfad (data/derived).
# =======================
"""Experiment-Verwaltung: Ordnernamen exp<JJJJMMTT>-<n> erzeugen und auffinden.

Ein Experiment ist ein Unterordner exp<JJJJMMTT>-<n> unter daten_pfad (und
gespiegelt unter ausgabe_pfad). Die laufende Nummer <n> zaehlt die Laeufe eines
Tages ab 1. Diese Funktionen kapseln das Ableiten der naechsten freien ID sowie
das Auffinden des juengsten bzw. aller Experimente; die eigentliche Pfadbildung
bleibt in mph.pipeline.artifacts.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

# exp<JJJJMMTT>-<n>, z. B. exp20260823-1
_MUSTER = re.compile(r"^exp(\d{8})-(\d+)$")


def heutiges_datum() -> str:
    """Heutiges Datum als JJJJMMTT (lokale Zeit)."""
    return datetime.now().strftime("%Y%m%d")


def _experiment_paare(basis: Path) -> list[tuple[str, int, str]]:
    """Liefert (datum, nummer, name) aller vorhandenen exp-Ordner unter basis."""
    basis = Path(basis)
    treffer: list[tuple[str, int, str]] = []
    if basis.exists():
        for eintrag in basis.iterdir():
            treffer_muster = _MUSTER.match(eintrag.name)
            if eintrag.is_dir() and treffer_muster:
                treffer.append((treffer_muster.group(1),
                                int(treffer_muster.group(2)),
                                eintrag.name))
    return treffer


def naechste_experiment_id(basis: Path, datum: "str | None" = None) -> str:
    """Naechste freie Experiment-ID exp<datum>-<n> (Nummer pro Tag ab 1).

    Args:
        basis: Basisverzeichnis der Experimente (in der Regel daten_pfad).
        datum: Datum als JJJJMMTT; Standard ist der heutige Tag.

    Returns:
        Die naechste freie ID, z. B. exp20260823-1 (erster Lauf des Tages).
    """
    datum = datum or heutiges_datum()
    nummern = [nummer for (d, nummer, _) in _experiment_paare(basis) if d == datum]
    return f"exp{datum}-{max(nummern, default=0) + 1}"


def juengstes_experiment(basis: Path) -> "str | None":
    """Name des juengsten Experiments (groesstes Datum, dann groesste Nummer).

    Returns:
        Der Ordnername oder None, wenn noch kein Experiment vorliegt.
    """
    paare = _experiment_paare(basis)
    if not paare:
        return None
    _, _, name = max(paare, key=lambda eintrag: (eintrag[0], eintrag[1]))
    return name


def verfuegbare_experimente(basis: Path) -> list[str]:
    """Alle Experiment-Ordnernamen, aufsteigend sortiert (Datum, dann Nummer)."""
    return [name for (_, _, name)
            in sorted(_experiment_paare(basis), key=lambda eintrag: (eintrag[0], eintrag[1]))]

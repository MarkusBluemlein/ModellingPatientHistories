# =============================================================================
# Programm:  io.py
# Datum:     20261105-0900
# Thema:     Ein- und Ausgabe Parquet; Abbildungen als png und pdf, auf Wunsch mit Daten als csv
# =============================================================================
"""Ein- und Ausgabe (I/O) fuer Zwischenergebnisse und Abbildungen.

Kapselt das Zwischenspeichern von Tabellen als Parquet (spaltenorientiert,
typerhaltend) und das Ablegen von Abbildungen in zwei Formaten:
PNG als Raster-Vorschau und PDF als Vektorgrafik fuer den LaTeX-Satz.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


def write_parquet(daten: pd.DataFrame, pfad: Path) -> Path:
    """Speichert einen DataFrame als Parquet und gibt den Zielpfad zurueck."""
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    daten.to_parquet(pfad, index=False)
    return pfad


def read_parquet(pfad: Path) -> pd.DataFrame:
    """Laedt einen zwischengespeicherten DataFrame aus Parquet."""
    return pd.read_parquet(Path(pfad))


def save_figure(figur: Figure, pfad: Path, dpi: int = 150,
                daten: "pd.DataFrame | None" = None) -> list[Path]:
    """Speichert eine Abbildung als png und pdf, auf Wunsch mit den Daten dahinter als csv.

    Args:
        figur: Die zu speichernde Matplotlib-Figur.
        pfad: Zielpfad; eine vorhandene Endung wird durch .png bzw. .pdf ersetzt.
        dpi: Aufloesung der png-Fassung (Standard 150).
        daten: optionale Tabelle der dargestellten Werte; sie wird unter demselben
            Basisnamen als csv abgelegt (Sandve et al. 2013, Regel 7). Nur aggregierte Werte.

    Returns:
        Liste der geschriebenen Pfade [png, pdf] bzw. [png, pdf, csv].
    """
    basis = Path(pfad).with_suffix("")
    basis.parent.mkdir(parents=True, exist_ok=True)
    png_pfad = basis.with_suffix(".png")
    pdf_pfad = basis.with_suffix(".pdf")
    figur.savefig(png_pfad, dpi=dpi, bbox_inches="tight")
    figur.savefig(pdf_pfad, bbox_inches="tight")
    pfade = [png_pfad, pdf_pfad]
    if daten is not None:
        csv_pfad = basis.with_suffix(".csv")
        daten.to_csv(csv_pfad, index=False)
        pfade.append(csv_pfad)
    return pfade

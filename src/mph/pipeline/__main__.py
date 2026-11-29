# =======================
# Programm: __main__.py
# Datum: 20261010-1415
# Thema: CLI-Runner der Pipeline - Modellbildung ohne Test; finaler Test getrennt
# Annahmen: params.json vorhanden; Extraktion nur mit --extract (DB-Zugang via mph.db).
# =======================
"""CLI-Runner der Pipeline.

Einstiegspunkt fuer die Modellbildung. Er enthaelt keine Fachlogik, sondern
laedt die Parameter und ruft die Schritte aus mph.pipeline.run auf. Datenanalyse
und Visualisierung sind nicht Teil des Stapellaufs; sie laufen ueber die Notebooks.

    python -m mph.pipeline --extract              # neues Experiment: DB-Extraktion + Modellbildung
    python -m mph.pipeline                        # Modellbildung im juengsten Experiment (Parquet-Cache)
    python -m mph.pipeline --exp exp20260823-1    # bestimmtes Experiment waehlen
    python -m mph.pipeline --test                 # finaler Test (juengstes Experiment)
    python -m mph.pipeline --test --force         # finalen Test bewusst wiederholen (ueberschreibt)

Experiment-Wahl: --extract legt automatisch das naechste exp<JJJJMMTT>-<n> unter
daten_pfad an (Nummer pro Tag ab 1). Ohne --extract wird das juengste vorhandene
Experiment verwendet; --exp waehlt ein bestimmtes.

Der finale Test ist bewusst vom Standardlauf getrennt und laeuft nur auf
ausdruecklichen Aufruf; ein vorhandenes Testergebnis wird nur mit --force ersetzt.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from mph.config import load_params
from mph.experiment import juengstes_experiment, naechste_experiment_id
from mph.pipeline import run


def _quelle():
    """Baut die MimicDataSource aus der DB-Engine (nur fuer Extraktion benoetigt)."""
    from mph.data.source import MimicDataSource
    from mph.db import get_engine

    return MimicDataSource(get_engine())


def _bestimme_exp_id(args, params) -> str:
    """Ermittelt die Experiment-ID gemaess Argumenten.

    --exp hat Vorrang; bei --extract wird ein neues Experiment angelegt; sonst wird
    das juengste vorhandene verwendet.

    Raises:
        SystemExit: wenn ohne --extract kein Experiment vorliegt und keines gewaehlt wurde.
    """
    if args.exp:
        return args.exp
    if args.extract:
        return naechste_experiment_id(params.daten_pfad)
    juengstes = juengstes_experiment(params.daten_pfad)
    if juengstes is None:
        raise SystemExit(
            "Kein Experiment gefunden. Erst mit --extract eines anlegen "
            "oder mit --exp exp<JJJJMMTT>-<n> ein bestehendes waehlen."
        )
    return juengstes


def main(argv: "list[str] | None" = None) -> None:
    """Parst die Argumente und fuehrt Modellbildung oder den finalen Test aus."""
    parser = argparse.ArgumentParser(prog="mph.pipeline", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.json",
                        help="Pfad zur params.json (Standard: params.json)")
    parser.add_argument("--extract", action="store_true",
                        help="neues Experiment: zuvor aus der DB extrahieren (sonst Parquet-Cache nutzen)")
    parser.add_argument("--exp", default=None,
                        help="Experiment-ID exp<JJJJMMTT>-<n>; Standard: neu bei --extract, sonst juengstes")
    parser.add_argument("--test", action="store_true",
                        help="nur den einmaligen finalen Test ausfuehren (getrennt vom Standardlauf)")
    parser.add_argument("--force", action="store_true",
                        help="mit --test ein vorhandenes Testergebnis bewusst ueberschreiben")
    args = parser.parse_args(argv)
    params = load_params(Path(args.params))

    exp_id = _bestimme_exp_id(args, params)
    params = replace(params, exp_id=exp_id)
    print(f"Experiment: {exp_id}  ->  {params.daten_pfad}/{exp_id}, {params.ausgabe_pfad}/{exp_id}")

    if args.test:
        run.run_final_test(params, ueberschreiben=args.force)
        return
    quelle = _quelle() if args.extract else None
    run.run_model_building(params, quelle)


if __name__ == "__main__":
    main()

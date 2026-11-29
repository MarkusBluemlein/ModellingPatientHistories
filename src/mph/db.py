# =======================
# Programm: db.py
# Datum: 20260821
# Thema: Datenbank-Engine-Factory aus .env (nur PG*-Variablen, aktiver Verbindungstest)
# Annahmen: .env im Projektwurzelverzeichnis mit PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD.
# =======================
"""Datenbank-Zugang (database access): Engine-Factory aus der .env.

Baut die SQLAlchemy-Engine fuer die lokale PostgreSQL aus den
Einzelvariablen der .env (PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD) und
prueft die Verbindung sofort.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError


def load_env(root: Path | None = None, env_filename: str = ".env") -> None:
    """Laedt die .env aus dem Projektwurzelverzeichnis."""
    root = root or Path(__file__).resolve().parents[2]
    load_dotenv(root / env_filename)


def _url_aus_env() -> str:
    """Setzt die Verbindungs-URL aus den PG*-Variablen der .env zusammen.

    Host und Port haben Defaults (localhost:5432); Datenbank, Benutzer und
    Passwort sind Pflicht.

    Raises:
        RuntimeError: "Zugangsdaten DB-System fehlerhaft", wenn PGDATABASE,
            PGUSER oder PGPASSWORD fehlen. Die Werte selbst werden nicht genannt.
    """
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    datenbank = os.getenv("PGDATABASE")
    benutzer = os.getenv("PGUSER")
    passwort = os.getenv("PGPASSWORD")
    if not all([datenbank, benutzer, passwort]):
        raise RuntimeError("Zugangsdaten DB-System fehlerhaft")
    return f"postgresql+psycopg://{benutzer}:{passwort}@{host}:{port}/{datenbank}"


def get_engine() -> Engine:
    """Erzeugt eine SQLAlchemy-Engine aus der .env und prueft die Verbindung.

    Die Engine wird aus den PG*-Variablen der .env gebaut und danach mit
    einem "SELECT 1" aktiv geprueft, damit ein Problem sofort und
    eindeutig auffaellt (statt erst spaeter in der Extraktion).

    Raises:
        RuntimeError:
            - "Zugangsdaten DB-System fehlerhaft": fehlende Angaben, abgelehnte
              Authentifizierung (SQLSTATE-Klasse 28) oder unbekannte Datenbank
              (SQLSTATE 3D000).
            - "DB-System nicht verfuegbar": der Server ist nicht erreichbar
              (Verbindungsaufbau scheitert, kein SQLSTATE).
    """
    load_env()
    engine = create_engine(_url_aus_env(), pool_pre_ping=True)
    try:
        with engine.connect() as verbindung:
            verbindung.execute(text("SELECT 1"))
    except OperationalError as fehler:
        sqlstate = getattr(getattr(fehler, "orig", None), "sqlstate", None)
        if sqlstate is not None and (sqlstate.startswith("28") or sqlstate == "3D000"):
            raise RuntimeError("Zugangsdaten DB-System fehlerhaft") from fehler
        raise RuntimeError("DB-System nicht verfuegbar") from fehler
    return engine

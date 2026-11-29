# =======================
# Programm: plots.py
# Datum: 20261108-1740
# Thema: Abbildungen (Histogramme, Heatmaps, Patientenverlaeufe, Lambda, Folgenlaengen, Notaufnahme)
# Annahmen: matplotlib; Figuren werden ueber io.save_figure abgelegt (PNG + PDF);
#           Beschriftungen englisch mit Dezimalpunkt (Abbildungen der Arbeit).
# =======================
"""Abbildungen fuer Analyse, Evaluation und Verlaufsdarstellung.

Jede Funktion liefert genau eine Matplotlib-Figur zurueck und legt sie nicht
selbst ab; das Speichern uebernimmt io.save_figure (PNG + PDF). So bleiben die
Funktionen einfach und gut testbar.

Sprache: Alle sichtbaren Beschriftungen sind englisch (Zustaende "no contact"/"contact",
Klassen "no death"/"death"); Zahlen mit Dezimalpunkt. Im Code heissen die Zustaende
CONTACT/NO_CONTACT und die Endpunkte DEATH/NO_DEATH; CSV-Spaltennamen sind deutsch.

Titel: Der Parameter titel ist optional. Fuer die Abbildungen der Arbeit bleibt er leer,
weil die LaTeX-Caption den Titel traegt; die Notebooks setzen Arbeitstitel.

Breite: Abbildungen fuer die volle Textbreite werden mit TEXTBREITE_ZOLL erzeugt (A4, ca.
16 cm), damit sie in LaTeX nicht skaliert werden und die Schrift lesbar bleibt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

TEXTBREITE_ZOLL = 6.3                       # ca. 16 cm Satzspiegelbreite
ZUSTAENDE_EN = ["no contact", "contact"]           # Reihenfolge wie State (NO_CONTACT=0, CONTACT=1)
FARBE_ZUSTAND = {0: "#009E73", 1: "#E69F00"}            # no contact gruen, contact orange (Okabe-Ito)
FARBE_KLASSE = {"no death": "#0072B2", "death": "#D55E00"}


def hist_events_per_patient(werte: pd.Series, quantil: float = 0.99,
                            titel: "str | None" = None) -> Figure:
    """Histogramm der Episoden je Patient (x-Achse auf Quantil begrenzt).

    Die Verteilung ist stark rechtsschief: wenige Patienten haben sehr viele
    Episoden, wodurch die Masse bei einer Achse ueber die volle Spannweite in
    einem einzigen Balken verschwindet. Daher wird die x-Achse am angegebenen
    Quantil (Standard 0.99) abgeschnitten; Werte oberhalb werden in den letzten
    Balken gepoolt (clip), damit keine Patienten verloren gehen.

    Args:
        werte: Episoden je Patient (eine Zahl je Patient).
        quantil: oberes Quantil fuer die Achsenbegrenzung (0 < quantil <= 1).
        titel: optionaler Titel (None = ohne Titel).
    """
    figur, achse = plt.subplots(figsize=(TEXTBREITE_ZOLL, 3.4))
    werte = pd.Series(werte).dropna()
    obergrenze = max(1, int(np.ceil(werte.quantile(quantil)))) if len(werte) else 1
    geclippt = werte.clip(upper=obergrenze)   # Ausreisser in den letzten Balken poolen
    if obergrenze <= 40:
        bins = range(1, obergrenze + 2)       # ganzzahlige Balken 1..obergrenze
    else:
        bins = np.linspace(0, obergrenze, 31)
    achse.hist(geclippt, bins=bins, color="#0072B2")
    achse.set_xlim(0.5, obergrenze + 0.5)
    achse.set_xlabel("Episodes per patient")
    achse.set_ylabel("Number of patients")
    if titel:
        achse.set_title(titel)
    n_ueber = int((werte > obergrenze).sum())
    if n_ueber:
        achse.text(0.98, 0.95,
                   f"Axis truncated at the {quantil:.0%} quantile ({obergrenze});\n"
                   f"{n_ueber:,} patients pooled in the last bar",
                   transform=achse.transAxes, ha="right", va="top", fontsize=8)
    return figur


def hist_states_per_patient(werte: pd.Series, schwelle: int = 3, quantil: float = 0.99,
                            log_y: bool = True, titel: "str | None" = None) -> Figure:
    """Histogramm der Monatszustaende je Patient mit der Schwelle 'langlaufend' (G1).

    Gebildet auf dem ungefilterten Bestand mit genau der Groesse, die auch der
    Kohortenfilter verwendet. Damit die Schwelle sichtbar wird:
    - ganzzahlige Balken (ein Balken je Folgenlaenge), Achse am Quantil abgeschnitten,
      Werte darueber im letzten Balken gepoolt;
    - Balken unter der Schwelle grau (ausgeschlossen), ab der Schwelle blau (Kohorte);
    - Schwellenlinie bei schwelle - 0.5, also genau zwischen den Balken;
    - logarithmische y-Achse, weil die Laenge 1 alle anderen Balken sonst flach drueckt.

    Args:
        werte: Monatszustaende je Patient (eine Zahl je Patient).
        schwelle: langlaufend_min des Experiments.
        quantil: oberes Quantil fuer die Achsenbegrenzung.
        log_y: logarithmische y-Achse (Standard True).
        titel: optionaler Titel (None = ohne Titel).
    """
    werte = pd.Series(werte).dropna().astype(int)
    obergrenze = max(schwelle, int(np.ceil(werte.quantile(quantil)))) if len(werte) else schwelle
    geclippt = werte.clip(upper=obergrenze)
    bins = np.arange(0.5, obergrenze + 1.5, 1.0)          # ganzzahlig zentriert
    figur, achse = plt.subplots(figsize=(TEXTBREITE_ZOLL, 3.4))
    achse.hist(geclippt[geclippt < schwelle], bins=bins, color="#BBBBBB",
               label=f"excluded (< {schwelle} monthly states)")
    achse.hist(geclippt[geclippt >= schwelle], bins=bins, color="#0072B2",
               label=f"cohort (≥ {schwelle} monthly states)")
    achse.axvline(schwelle - 0.5, color="black", linestyle="--", linewidth=1)
    if log_y:
        achse.set_yscale("log")
    achse.set_xlim(0.5, obergrenze + 0.5)
    schritt = 5 if obergrenze <= 60 else 10           # Marke 1, dann gerundet; die Schwelle zeigt die Linie
    achse.set_xticks([1] + list(range(schritt, obergrenze + 1, schritt)))
    achse.set_xlabel("Monthly states per patient")
    achse.set_ylabel("Number of patients" + (" (log scale)" if log_y else ""))
    achse.legend(frameon=False, loc="upper right")
    n_ueber = int((werte > obergrenze).sum())
    if n_ueber:
        achse.text(0.98, 0.70, f"Axis truncated at the {quantil:.0%} quantile ({obergrenze});\n"
                   f"{n_ueber:,} patients pooled in the last bar",
                   transform=achse.transAxes, ha="right", va="top", fontsize=8)
    if titel:
        achse.set_title(titel)
    return figur


def plot_transition_heatmap(matrix: np.ndarray, titel: "str | None" = None,
                            vmax: "float | None" = 1.0,
                            fmt: str = "{:.2f}") -> Figure:
    """Uebergangsmatrix als annotierte Heatmap.

    Args:
        matrix: 2x2-Matrix no contact/contact (Anteile mit vmax = 1.0 oder Zaehlungen mit vmax = None).
        titel: optionaler Titel (None = ohne Titel).
        vmax: obere Farbgrenze; None skaliert automatisch (fuer Zaehlmatrizen).
        fmt: Format der Zellbeschriftung (z. B. "{:.2f}" fuer Anteile, "{:.0f}" fuer Zaehlungen).
    """
    figur, achse = plt.subplots(figsize=(4.2, 3.4))
    bild = achse.imshow(matrix, cmap="Blues", vmin=0.0, vmax=vmax)
    achse.set_xticks(range(len(ZUSTAENDE_EN)), labels=ZUSTAENDE_EN)
    achse.set_yticks(range(len(ZUSTAENDE_EN)), labels=ZUSTAENDE_EN)
    achse.set_xlabel("Next state")
    achse.set_ylabel("Current state")
    if titel:
        achse.set_title(titel)
    obere = float(np.max(matrix)) if vmax is None else vmax
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            dunkel = obere > 0 and matrix[i, j] / obere > 0.6
            achse.text(j, i, fmt.format(matrix[i, j]), ha="center", va="center",
                       color="white" if dunkel else "black")
    figur.colorbar(bild, ax=achse)
    return figur


def plot_heatmaps_nebeneinander(matrizen: "dict[str, np.ndarray]", titel: "str | None" = None,
                                vmin: "float | None" = 0.0, vmax: "float | None" = 1.0,
                                fmt: str = "{:.2f}", cmap: str = "Blues",
                                farbleiste: "str | None" = None) -> Figure:
    """Mehrere 2x2-Matrizen no contact/contact als Heatmaps nebeneinander mit gemeinsamer Farbskala.

    Fuer den Vergleich der Ketten je Klasse (Abschnitt 6.3): Gleiche Farbe bedeutet in allen
    Teilbildern denselben Wert; daher genuegt eine gemeinsame Farbleiste.

    Args:
        matrizen: Teilbildtitel -> Matrix (z. B. {"no death": P0, "death": P1}).
        titel: optionaler Gesamttitel (None = ohne Titel).
        vmin, vmax: Farbgrenzen; None = Minimum bzw. Maximum ueber alle endlichen Werte.
        fmt: Format der Zellbeschriftung (z. B. "{:.2f}", "{:.0f}", "{:+.3f}").
        cmap: Matplotlib-Farbskala ("Blues" fuer Anteile/Zaehlungen, "RdBu_r" fuer Gewichte).
        farbleiste: optionale Beschriftung der Farbleiste.
    """
    werte = np.concatenate([np.asarray(m, dtype=float).ravel() for m in matrizen.values()])
    endlich = werte[np.isfinite(werte)]
    untere = float(endlich.min()) if vmin is None and endlich.size else vmin
    obere = float(endlich.max()) if vmax is None and endlich.size else vmax
    if untere is None:
        untere = 0.0
    if obere is None or obere <= untere:
        obere = untere + 1.0

    anzahl = len(matrizen)
    breite = min(TEXTBREITE_ZOLL, 3.0 * anzahl + 1.0)
    figur, achsen = plt.subplots(1, anzahl, figsize=(breite, 2.9),
                                 squeeze=False, constrained_layout=True)
    bild = None
    for spalte, (teiltitel, matrix) in enumerate(matrizen.items()):
        achse = achsen[0, spalte]
        matrix = np.asarray(matrix, dtype=float)
        bild = achse.imshow(matrix, cmap=cmap, vmin=untere, vmax=obere)
        achse.set_xticks(range(len(ZUSTAENDE_EN)), labels=ZUSTAENDE_EN)
        achse.set_yticks(range(len(ZUSTAENDE_EN)), labels=ZUSTAENDE_EN)
        achse.set_xlabel("Next state")
        if spalte == 0:
            achse.set_ylabel("Current state")
        achse.set_title(teiltitel)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                wert = matrix[i, j]
                anteil = (wert - untere) / (obere - untere) if np.isfinite(wert) else 0.5
                if cmap == "RdBu_r":          # divergierend: dunkel an beiden Enden
                    dunkel = abs(anteil - 0.5) > 0.3
                else:                         # sequenziell: dunkel am oberen Ende
                    dunkel = anteil > 0.6
                achse.text(j, i, fmt.format(wert), ha="center", va="center",
                           color="white" if dunkel else "black")
    leiste = figur.colorbar(bild, ax=achsen.ravel().tolist(), shrink=0.85)
    if farbleiste:
        leiste.set_label(farbleiste)
    if titel:
        figur.suptitle(titel)
    return figur


def plot_patient_trajectories(sequenzen, State, hinweis: "str | None" = None,
                              zeilentitel: "list[str] | None" = None,
                              max_monate: "int | None" = None,
                              breite_zoll: float = TEXTBREITE_ZOLL) -> Figure:
    """Stellt die monatlichen Zustandsverlaeufe mehrerer Patienten symbolisch dar.

    Erzeugt das Ergebnis 'Patientenverlaeufe': je Patient eine Reihe, je Monat ein
    Symbol (no contact = gruenes Viereck, contact = oranger Kreis), vom Erstkontakt bis zum
    letzten Kontakt. Der Endpunkt steht in der Zeilenbeschriftung; ein feiner Strich trennt
    die Klassen. Legende unter der Grafik.

    Layout fuer eine Druckseite: Die Breite ist fest (Standard Textbreite), die x-Achse
    reicht immer von 1 bis max_monate (alle Varianten gleich breit), die Markergroesse
    folgt aus dem Abstand der Monate, und ab 13 Monaten stehen Achsenmarken nur bei
    1, 6, 12, 18, ...

    Args:
        sequenzen: Liste von PatientSequence (Attribut .zustaende: Liste von int).
        State: Enum State (NO_CONTACT=0, CONTACT=1) zur Symbolzuordnung.
        hinweis: optionaler Fusszeilen-Hinweis (fuer die Arbeit leer lassen; Caption).
        zeilentitel: optionale Beschriftung je Reihe (z. B. Klassenzugehoerigkeit).
        max_monate: Laenge der x-Achse; None = laengste gezeigte Folge.
        breite_zoll: Breite der Abbildung in Zoll.

    Returns:
        Die fertige Matplotlib-Figur (noch nicht gespeichert).
    """
    symbol = {int(State.NO_CONTACT): "s", int(State.CONTACT): "o"}
    laengste = max(len(s.zustaende) for s in sequenzen)
    spalten = max(max_monate or laengste, laengste)
    zeilen = len(sequenzen)

    # Markergroesse aus dem Monatsabstand der Zeichenflaeche (ca. breite - 1.6 Zoll).
    abstand_pt = (breite_zoll - 1.6) / spalten * 72
    marker_groesse = float(min(130.0, (0.7 * abstand_pt) ** 2))

    figur, achse = plt.subplots(figsize=(breite_zoll, 0.32 * zeilen + 1.4))
    for reihe, sequenz in enumerate(sequenzen):
        y = reihe + 1
        for monat, zustand in enumerate(sequenz.zustaende, start=1):
            achse.scatter(monat, y, marker=symbol[int(zustand)], c=FARBE_ZUSTAND[int(zustand)],
                          s=marker_groesse, edgecolors="black", linewidths=0.4, zorder=3)

    achse.set_xlabel("Month since first contact")
    achse.set_ylabel("Patient")
    if spalten > 12:
        marken = [1] + list(range(6, spalten + 1, 6))
    else:
        marken = list(range(1, spalten + 1))
    achse.set_xticks(marken)
    achse.set_yticks(range(1, zeilen + 1))
    if zeilentitel is not None:
        achse.set_yticklabels(zeilentitel)
        for i in range(1, zeilen):                     # Trennlinie zwischen den Klassen
            if zeilentitel[i] != zeilentitel[i - 1]:
                achse.axhline(i + 0.5, color="grey", linewidth=0.6)
    else:
        achse.set_yticklabels([f"Patient {i}" for i in range(1, zeilen + 1)])
    achse.set_xlim(0.5, spalten + 0.5)
    achse.set_ylim(0.5, zeilen + 0.5)
    achse.invert_yaxis()
    achse.grid(True, axis="x", linestyle=":", alpha=0.4)

    legende = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=FARBE_ZUSTAND[0],
               markeredgecolor="black", markersize=9, label=ZUSTAENDE_EN[0]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FARBE_ZUSTAND[1],
               markeredgecolor="black", markersize=9, label=ZUSTAENDE_EN[1]),
    ]
    achse.legend(handles=legende, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                 ncol=2, frameon=False)
    if hinweis:
        figur.text(0.5, 0.005, hinweis, ha="center", fontsize=8, style="italic")
    figur.tight_layout()
    return figur


def hist_lambda_je_klasse(werte: "dict[str, np.ndarray]", quantile: tuple = (0.005, 0.995),
                          bins: int = 60, titel: "str | None" = None) -> Figure:
    """Verteilung des Log-Likelihood-Quotienten Lambda je wahrer Klasse (Abschnitt 6.4).

    Je Klasse ein Stufenhistogramm; die y-Achse zeigt den Anteil der Patienten der Klasse je
    Balken (Klassen unterschiedlicher Groesse bleiben vergleichbar). Die senkrechte Linie
    markiert die Entscheidungsschwelle Lambda = 0. Die Achse reicht vom unteren bis zum
    oberen Quantil aller Werte; Werte ausserhalb werden in die Randbalken gepoolt.
    Nicht endliche Werte (unter beiden Ketten unmoegliche Verlaeufe) werden nicht gezeichnet.

    Args:
        werte: Klassenname (englisch) -> Lambda-Werte der Patienten dieser Klasse.
        quantile: Achsenbereich als Quantile ueber alle endlichen Werte.
        bins: Zahl der Balken.
        titel: optionaler Titel (None = ohne Titel).
    """
    alle = np.concatenate([np.asarray(v, dtype=float) for v in werte.values()])
    alle = alle[np.isfinite(alle)]
    unten, oben = (np.quantile(alle, quantile) if alle.size else (-1.0, 1.0))
    unten, oben = min(float(unten), -0.1), max(float(oben), 0.1)   # 0 immer sichtbar
    kanten = np.linspace(unten, oben, bins + 1)

    figur, achse = plt.subplots(figsize=(TEXTBREITE_ZOLL, 3.8), constrained_layout=True)
    for name, lam in werte.items():
        lam = np.asarray(lam, dtype=float)
        lam = np.clip(lam[np.isfinite(lam)], unten, oben)
        if not lam.size:
            continue
        anteil_pos = float(np.mean(lam > 0))
        achse.hist(lam, bins=kanten, weights=np.full(lam.size, 1.0 / lam.size),
                   histtype="step", linewidth=1.6, color=FARBE_KLASSE.get(name),
                   label=f"{name} (n = {lam.size:,}; Λ > 0: {anteil_pos:.1%})")
    achse.axvline(0.0, color="black", linestyle="--", linewidth=1,
                  label="decision threshold Λ = 0")
    achse.set_xlabel(r"Log-likelihood ratio $\Lambda(x) = \ell_{\mathrm{death}}(x)"
                     r" - \ell_{\mathrm{no\ death}}(x)$")
    achse.set_ylabel("Share of patients per class")
    achse.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                 ncol=2)
    if titel:
        achse.set_title(titel)
    return figur


KENNGROESSEN_EN = {"laenge": "Sequence length (months)",
                   "kontaktmonate": "Months with contact",
                   "kontaktfreie_monate": "Months without contact",
                   "kontaktphasen": "Contact phases"}


def plot_laengen_je_klasse(tabelle: pd.DataFrame, titel: "str | None" = None) -> Figure:
    """Verteilung von Folgenlaenge und Kenngroessen je Klasse als Boxplots (Abb. Laengen).

    Die Boxen werden aus den aggregierten Quantilen gezeichnet (Box q25 bis q75, Linie
    Median, Antennen q05 bis q95); einzelne Patienten erscheinen nicht (DUA). Die x-Achse ist
    symmetrisch-logarithmisch, weil die Verteilungen stark rechtsschief sind.

    Args:
        tabelle: Ergebnis von analysis.laengen_je_klasse (Spalten klasse_en, kenngroesse,
            q05, q25, median, q75, q95, n).
        titel: optionaler Titel (None = ohne Titel).
    """
    groessen = [g for g in KENNGROESSEN_EN if g in set(tabelle["kenngroesse"])]
    figur, achsen = plt.subplots(len(groessen), 1, figsize=(TEXTBREITE_ZOLL, 1.25 * len(groessen) + 0.6),
                                 constrained_layout=True, squeeze=False)
    klassen = list(dict.fromkeys(tabelle["klasse_en"]))
    for achse, groesse in zip(achsen[:, 0], groessen):
        teil = tabelle[tabelle["kenngroesse"] == groesse].set_index("klasse_en")
        statistiken = [{"label": k, "whislo": teil.loc[k, "q05"], "q1": teil.loc[k, "q25"],
                        "med": teil.loc[k, "median"], "q3": teil.loc[k, "q75"],
                        "whishi": teil.loc[k, "q95"], "fliers": []} for k in klassen]
        boxen = achse.bxp(statistiken, orientation="horizontal", showfliers=False, patch_artist=True,
                          widths=0.6)
        for box, k in zip(boxen["boxes"], klassen):
            box.set_facecolor(FARBE_KLASSE.get(k, "#999999"))
            box.set_alpha(0.6)
        for median in boxen["medians"]:
            median.set_color("black")
        achse.set_xscale("symlog", linthresh=1)
        untergrenze, obergrenze = float(teil["q05"].min()), float(teil["q95"].max())
        marken = [m for m in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500)
                  if untergrenze <= m <= max(obergrenze, untergrenze + 1)]
        achse.set_xticks(marken, [str(m) for m in marken])
        achse.set_xlabel(KENNGROESSEN_EN[groesse], fontsize=9)
        achse.tick_params(labelsize=8)
    if titel:
        figur.suptitle(titel)
    return figur


def plot_abdeckung_notaufnahme(tabelle: pd.DataFrame, titel: "str | None" = None) -> Figure:
    """Notaufnahmeeintraege je Ankerjahresgruppe: edstays gegenueber transfers (Abb. Notaufnahme).

    Args:
        tabelle: Ergebnis von sql/abdeckung_notaufnahme.sql (Spalten anchor_year_group,
            ed_edstays, ed_transfers).
        titel: optionaler Titel (None = ohne Titel).
    """
    gruppen = list(tabelle["anchor_year_group"])
    x = np.arange(len(gruppen))
    breite = 0.38
    figur, achse = plt.subplots(figsize=(TEXTBREITE_ZOLL, 3.4), constrained_layout=True)
    achse.bar(x - breite / 2, tabelle["ed_edstays"], breite, color="#56B4E9",
              label="MIMIC-IV-ED edstays (2011-2019)")
    achse.bar(x + breite / 2, tabelle["ed_transfers"], breite, color="#0072B2",
              label="MIMIC-IV transfers, eventtype ED (2008-2022)")
    achse.set_xticks(x, gruppen)
    achse.set_xlabel("Anchor year group of the patient")
    achse.set_ylabel("Emergency department entries")
    achse.yaxis.set_major_formatter(lambda wert, _: f"{wert:,.0f}")
    achse.legend(frameon=False, fontsize=8)
    if titel:
        achse.set_title(titel)
    return figur

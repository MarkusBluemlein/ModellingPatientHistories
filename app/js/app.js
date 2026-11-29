/* =======================
   Programm: js/app.js
   Datum: 20261105-0900
   Thema: Bedienoberfläche der Demonstrations-App (Modell-JSON)
   Annahmen: Rechenkern js/modell.js ist geladen (globalThis.MarkovModell). Modellquelle in
             dieser Reihenfolge: window.MODELL (model/model.js, für file://), sonst
             ./model/model.json per fetch (localhost), sonst Dateiauswahl „Modell laden“.
             LANGLAUFEND_MIN = 3 entspricht dem Parameter langlaufend_min der Hauptanalyse;
             er steht nicht im Modell-JSON und ist hier nur für den Hinweis
             auf den Geltungsbereich fest eingetragen.
   ======================= */
"use strict";

const M = globalThis.MarkovModell;
const { NO_CONTACT, CONTACT } = M;
const LANGLAUFEND_MIN = 3;

let modell = null;   // validiertes Modell (siehe M.validiereModell)
let verlauf = [];    // Folge der Monatszustände (0 = kontaktfrei, 1 = Kontakt)

const el = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Formatierung
// ---------------------------------------------------------------------------
const zahl = new Intl.NumberFormat("de-DE", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const wahrsch = new Intl.NumberFormat("de-DE", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const monate = new Intl.NumberFormat("de-DE", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

function fmt(x, vorzeichen = false) {
  if (x === null || x === undefined) return "–";
  if (Number.isNaN(x)) return "undefiniert";
  if (!isFinite(x)) return x < 0 ? "−∞" : "+∞";
  const s = zahl.format(x).replace("-", "−");
  return vorzeichen && x > 0 ? "+" + s : s;
}
const klassenName = (k) => k.name.toUpperCase();
const zustandName = (z) => (z === NO_CONTACT ? "kontaktfrei" : "Kontakt");

// ---------------------------------------------------------------------------
// Modell laden
// ---------------------------------------------------------------------------
function setzeModell(inhalt, quelle) {
  const status = el("modell-status");
  try {
    modell = M.validiereModell(inhalt);
    status.textContent = `Modell geladen (${quelle}; ${modell.klassen.length} Ketten, α = ${modell.alpha}).`;
    status.className = "status status--ok";
    const hinweis = el("modell-hinweis");
    if (inhalt._hinweis) { hinweis.textContent = inhalt._hinweis; hinweis.hidden = false; }
    else { hinweis.hidden = true; }
  } catch (fehler) {
    modell = null;
    status.textContent = `Modell ungültig: ${fehler.message}`;
    status.className = "status status--fehler";
    el("modell-hinweis").hidden = true;
  }
  zeigeModellParameter();
  zuruecksetzenErgebnis();
  aktualisiere();
}

async function ladeModellAutomatisch() {
  if (globalThis.MODELL) { setzeModell(globalThis.MODELL, "model/model.js"); return; }
  try {
    const antwort = await fetch("./model/model.json", { cache: "no-store" });
    if (!antwort.ok) throw new Error("HTTP " + antwort.status);
    setzeModell(await antwort.json(), "model/model.json");
  } catch (e) {
    el("modell-status").textContent = "Kein Modell gefunden. Bitte über „Modell laden“ eine JSON-Datei wählen.";
    el("modell-status").className = "status status--unbekannt";
  }
}

el("modell-datei").addEventListener("change", (ereignis) => {
  const datei = ereignis.target.files[0];
  if (!datei) return;
  const leser = new FileReader();
  leser.onload = () => {
    try { setzeModell(JSON.parse(leser.result), datei.name); }
    catch (e) {
      el("modell-status").textContent = "Datei ist kein gültiges JSON.";
      el("modell-status").className = "status status--fehler";
    }
  };
  leser.readAsText(datei);
});

// ---------------------------------------------------------------------------
// Verlauf bearbeiten und anzeigen
// ---------------------------------------------------------------------------
function zeichneVerlauf() {
  const anzeige = el("verlauf-anzeige");
  anzeige.innerHTML = "";
  el("verlauf-laenge").textContent = verlauf.length ? `(${verlauf.length} Monat${verlauf.length === 1 ? "" : "e"})` : "";
  if (!verlauf.length) {
    const leer = document.createElement("span");
    leer.className = "verlauf-leer";
    leer.textContent = "— noch leer — beginne mit dem Erstkontaktmonat („Kontakt“) —";
    anzeige.appendChild(leer);
    return;
  }
  verlauf.forEach((z, i) => {
    const perle = document.createElement("span");
    perle.className = "perle " + (z === NO_CONTACT ? "perle--no-contact" : "perle--contact");
    if ((i + 1) % 12 === 0) perle.classList.add("perle--jahr");
    perle.title = `Monat ${i + 1}: ${zustandName(z)}`;
    anzeige.appendChild(perle);
  });
}

/** Hinweise zum Regelwerk und zum Geltungsbereich des Modells (blockieren nicht). */
function zeigeRegelHinweise() {
  const liste = el("regel-hinweise");
  liste.innerHTML = "";
  const hinweise = [];
  if (verlauf.length) {
    if (verlauf[0] !== CONTACT) {
      const unmoeglich = modell && modell.klassen.every((k) => k.pi[verlauf[0]] === 0);
      hinweise.push("Laut Regelwerk beginnt jede Folge im Erstkontaktmonat, also mit „Kontakt“." +
        (unmoeglich ? " Mit π(kontaktfrei) = 0 ist dieser Verlauf unter beiden Ketten unmöglich." : ""));
    }
    if (verlauf[verlauf.length - 1] !== CONTACT) {
      hinweise.push("Laut Regelwerk endet jede Folge im Monat des letzten Kontakts, also mit „Kontakt“. " +
        "Der Verlauf ist berechenbar, entspricht aber nicht dem Regelwerk.");
    }
    if (verlauf.length < LANGLAUFEND_MIN) {
      hinweise.push(`Die Ketten wurden nur aus Verläufen mit mindestens ${LANGLAUFEND_MIN} Monatszuständen ` +
        "geschätzt. Kürzere Verläufe liegen außerhalb des Geltungsbereichs des Modells.");
    }
  }
  for (const text of hinweise) {
    const li = document.createElement("li");
    li.textContent = text;
    liste.appendChild(li);
  }
}

function aktualisiere() {
  zeichneVerlauf();
  zeigeRegelHinweise();
  el("btn-pruefe").disabled = !(modell && verlauf.length > 0);
  el("btn-zurueck").disabled = verlauf.length === 0;
}

function aendereVerlauf(neu) {
  verlauf = neu;
  zuruecksetzenErgebnis();
  aktualisiere();
}

el("btn-contact").addEventListener("click", () => aendereVerlauf(verlauf.concat(CONTACT)));
el("btn-no-contact").addEventListener("click", () => aendereVerlauf(verlauf.concat(NO_CONTACT)));
el("btn-zurueck").addEventListener("click", () => aendereVerlauf(verlauf.slice(0, -1)));
el("btn-reset").addEventListener("click", () => { el("eingabe-text").value = ""; aendereVerlauf([]); });

function uebernimmText() {
  const folge = M.parseFolge(el("eingabe-text").value);
  if (folge === null) {
    el("ergebnis").textContent = "Die Zeichenfolge darf nur „k“ (Kontakt) und „f“ (kontaktfrei) enthalten.";
    el("ergebnis").className = "ergebnis-text ergebnis-text--fehler";
    return;
  }
  aendereVerlauf(folge);
}
el("btn-text").addEventListener("click", uebernimmText);
el("eingabe-text").addEventListener("keydown", (e) => { if (e.key === "Enter") uebernimmText(); });

// ---------------------------------------------------------------------------
// Klassifikation und Ergebnisanzeige
// ---------------------------------------------------------------------------
function zuruecksetzenErgebnis() {
  el("ergebnis").textContent = "— noch kein Verlauf geprüft —";
  el("ergebnis").className = "ergebnis-text";
  el("ll-zeilen").innerHTML = '<tr><td colspan="2">–</td></tr>';
  el("ll-lambda").textContent = "–";
  el("zerlegung-zeilen").innerHTML = '<tr><td colspan="4">–</td></tr>';
  el("zerlegung-summe").textContent = "–";
}

function pruefe() {
  if (!modell || !verlauf.length) return;
  const r = M.klassifiziere(modell, verlauf);
  const name = klassenName(r.entscheidung);
  const box = el("ergebnis");
  box.innerHTML = "";

  const kopf = document.createElement("div");
  kopf.className = "ergebnis-kopf";
  kopf.textContent = `„${name}“`;
  const text = document.createElement("div");

  if (r.unentscheidbar) {
    text.textContent = "Der Verlauf ist unter beiden Ketten unmöglich (ℓ = −∞). Nach der Konvention des " +
      "Klassifikators wird er „NO_DEATH“ zugeordnet; in der Evaluation zählt er zu n_unentscheidbar.";
    box.className = "ergebnis-text ergebnis-text--unentscheidbar";
  } else if (r.lambda !== null && r.lambda === 0) {
    text.textContent = "Gleichstand (Λ = 0): Beide Ketten erklären den Verlauf gleich gut. " +
      "Nach der Konvention entscheidet der Klassifikator für „NO_DEATH“.";
    box.className = "ergebnis-text";
  } else {
    const andere = modell.klassen.find((k) => k !== r.entscheidung);
    text.textContent = `Der Verlauf hat unter der Kette „${name}“ die größere Log-Likelihood als unter der Kette ` +
      `„${klassenName(andere)}“` + (r.lambda !== null ? ` (Λ = ${fmt(r.lambda, true)}).` : ".");
    box.className = "ergebnis-text" + (r.entscheidung.label === 1 ? " death" : "");
  }
  box.appendChild(kopf);
  box.appendChild(text);

  // Log-Likelihoods
  el("ll-zeilen").innerHTML = "";
  modell.klassen.forEach((k, i) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${klassenName(k)}</td><td>${fmt(r.logLikelihoods[i])}</td>`;
    el("ll-zeilen").appendChild(tr);
  });
  el("ll-lambda").textContent = r.lambda === null ? "nur bei zwei Klassen" : fmt(r.lambda, true);

  // Zerlegung von Lambda
  const zerlegung = M.zerlegeLambda(modell, verlauf);
  el("zerlegung-zeilen").innerHTML = "";
  if (zerlegung) {
    let summe = 0;
    for (const z of zerlegung) {
      const tr = document.createElement("tr");
      const term = z.art === "start" ? `Start in „${zustandName(z.von)}“ (π)` :
        `${zustandName(z.von)} → ${zustandName(z.nach)}`;
      if (z.anzahl === 0) tr.className = "zeile-leer";
      tr.innerHTML = `<td>${term}</td><td>${z.anzahl}</td><td>${fmt(z.gewicht, true)}</td><td>${fmt(z.beitrag, true)}</td>`;
      el("zerlegung-zeilen").appendChild(tr);
      summe += z.beitrag;
    }
    el("zerlegung-summe").textContent = fmt(summe, true);
  }
}
el("btn-pruefe").addEventListener("click", pruefe);

// ---------------------------------------------------------------------------
// Anzeige der Modellparameter (Bezug zu Aktivität B1 / Abschnitt 6.3)
// ---------------------------------------------------------------------------
function matrixTabelle(titel, matrix, format) {
  const z = ["kontaktfrei", "Kontakt"];
  return `<table class="matrix"><caption>${titel}</caption>
    <thead><tr><th>von \\ nach</th><th>${z[0]}</th><th>${z[1]}</th></tr></thead>
    <tbody>${matrix.map((zeile, i) => `<tr><th>${z[i]}</th>${zeile.map((v) => `<td>${format(v)}</td>`).join("")}</tr>`).join("")}</tbody>
  </table>`;
}

function zeigeModellParameter() {
  const ziel = el("modell-parameter");
  if (!modell) { ziel.textContent = "–"; return; }
  const teile = modell.klassen.map((k) => {
    const pi = k.pi.map((v) => wahrsch.format(v)).join("; ");
    const vd = `Verweildauer kontaktfrei ${monate.format(M.verweildauer(k, NO_CONTACT))} Mon., Kontakt ${monate.format(M.verweildauer(k, CONTACT))} Mon.`;
    return `<div class="kette"><h3>Kette „${klassenName(k)}“</h3>
      <p>π = (${pi})</p>${matrixTabelle("Übergangsmatrix P", k.P, (v) => wahrsch.format(v))}
      <p class="hinweis-klein">${vd} (erwartet, 1 / (1 − p<sub>ii</sub>))</p></div>`;
  });
  const W = M.gewichtsMatrix(modell);
  if (W) {
    teile.push(`<div class="kette"><h3>Gewichtsmatrix W = ln(P<sub>DEATH</sub> / P<sub>NO_DEATH</sub>)</h3>
      ${matrixTabelle("Beitrag je Übergang zu Λ", W, (v) => fmt(v, true))}</div>`);
  }
  ziel.innerHTML = teile.join("");
}

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------
aktualisiere();
ladeModellAutomatisch();

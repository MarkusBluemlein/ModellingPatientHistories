/* =======================
   Skript: tests/selbsttest.js
   Datum: 20261105-0900
   Thema: Selbsttest des Rechenkerns js/modell.js gegen Python-Erwartungswerte
   Annahmen: Node.js >= 18; Aufruf aus dem App-Ordner: node tests/selbsttest.js
             Erwartungswerte in tests/testfaelle.json (Python-Nachbildung von
             DiscreteMarkovChain.log_likelihood/predict, Beispielmodell tests/beispielmodell.json).
   ======================= */
"use strict";
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const M = require("../js/modell.js");

const modell = M.validiereModell(JSON.parse(fs.readFileSync(path.join(__dirname, "beispielmodell.json"), "utf8")));
const { faelle } = JSON.parse(fs.readFileSync(path.join(__dirname, "testfaelle.json"), "utf8"));

let ok = 0;
for (const f of faelle) {
  const folge = M.parseFolge(f.folge);
  const r = M.klassifiziere(modell, folge);
  r.logLikelihoods.forEach((v, i) => {
    const soll = f.ll[i] === null ? -Infinity : f.ll[i];
    if (soll === -Infinity) assert.strictEqual(v, -Infinity, `${f.folge}: ll[${i}]`);
    else assert.ok(Math.abs(v - soll) < 1e-12, `${f.folge}: ll[${i}] ${v} != ${soll}`);
  });
  assert.strictEqual(r.entscheidung.label, f.entscheidung_label, `${f.folge}: Entscheidung`);
  assert.strictEqual(r.unentscheidbar, f.unentscheidbar, `${f.folge}: unentscheidbar`);
  // Zerlegung muss Lambda exakt ergeben (nur bei entscheidbaren Folgen mit endlichem Lambda)
  if (isFinite(r.lambda)) {
    const summe = M.zerlegeLambda(modell, folge).reduce((a, z) => a + z.beitrag, 0);
    assert.ok(Math.abs(summe - r.lambda) < 1e-12, `${f.folge}: Zerlegung ${summe} != ${r.lambda}`);
  }
  ok += 1;
}

// Validierung: falsches Format, falsche Zeilensumme
assert.throws(() => M.validiereModell({ format: "markov-klassifikator/v3" }), /Modell-Format/);
const kaputt = JSON.parse(fs.readFileSync(path.join(__dirname, "beispielmodell.json"), "utf8"));
kaputt.klassen[1].uebergangsmatrix[0] = [0.5, 0.4];
assert.throws(() => M.validiereModell(kaputt), /Summe/);
assert.strictEqual(M.parseFolge("k f x"), null);

console.log(`Selbsttest bestanden: ${ok} Testfälle + 3 Validierungsfälle.`);

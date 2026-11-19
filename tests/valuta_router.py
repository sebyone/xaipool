"""Valuta il classificatore di richieste (simple-jev) sul dataset del router, chiamando il server direttamente.

Uso (nel venv jev, con un server simple-jev gia' avviato):
  PYTHONPATH=src python tests/valuta_router.py --url http://127.0.0.1:8000 --csv data/router/richieste_sintetiche.csv \
      --split sviluppo --out /tmp/valutazione.json

Riporta accuratezza per classe e per difficolta', matrice di confusione, accuratezza per fascia di confidenza e
latenza. Il dataset e' SINTETICO e non rivisto: i numeri sono indicativi, non un verdetto.
"""
import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict

from aipool.classifier.jev import ISTRUZIONI, JevClient, analizza, costruisci_richiesta

NEUTRA = ("Classifica il tipo di richiesta dell'utente scegliendo la categoria piu' adatta fra quelle elencate. "
          "Considera sia il testo sia l'elenco degli allegati (di cui conosci solo tipo e formato, non il contenuto).")

ETICHETTE = {
    "chat": "conversazione o domanda generica: spiegazioni, scrittura, codice, traduzioni, consigli, senza lavorare su un allegato",
    "ocr": "estrarre o trascrivere il testo presente in un'immagine o in un documento allegato",
    "moderazione": "verificare se un contenuto (testo, immagine o entrambi) e' appropriato: nudita', violenza, armi, dati personali, offese, spam, coerenza fra testo e immagine",
    "tool_call": "richiesta che chiede un'operazione specifica con un risultato che il modello non puo' dare da solo: dati aggiornati o riservati, un servizio esterno, un'azione da compiere (inviare, prenotare, registrare) o un calcolo esatto",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", default="sviluppo", choices=["sviluppo", "test", "tutti"])
    ap.add_argument("--modello", default="classificatore")
    ap.add_argument("--soglia", type=float, default=0.5)
    ap.add_argument("--margine", type=float, default=0.15)
    ap.add_argument("--out")
    ap.add_argument("--per-classe", type=int, default=0, help="sottoinsieme stratificato: N richieste per classe (0 = tutte)")
    ap.add_argument("--ordine", help="ordine delle etichette, es. agent,moderazione,ocr,chat (per misurare il bias di posizione)")
    ap.add_argument("--istruzioni", default="default", help="default | neutra | testo libero")
    ap.add_argument("--rotazioni", type=int, default=1, help="media le probabilita' su N rotazioni cicliche dell'ordine delle etichette (contro il bias di posizione)")
    ap.add_argument("--senza-descrizioni", action="store_true", help="solo i nomi delle etichette")
    a = ap.parse_args()

    righe = [r for r in csv.DictReader(open(a.csv, encoding="utf-8")) if r["etichetta"] in ETICHETTE and (a.split == "tutti" or r["split"] == a.split)]
    if a.per_classe:
        scelte, visti = [], Counter()
        for r in righe:
            if visti[r["etichetta"]] < a.per_classe:
                visti[r["etichetta"]] += 1
                scelte.append(r)
        righe = scelte
    ordine = a.ordine.split(",") if a.ordine else list(ETICHETTE)
    etichette = {k: (None if a.senza_descrizioni else ETICHETTE[k]) for k in ordine}
    istruzioni = ISTRUZIONI if a.istruzioni == "default" else NEUTRA if a.istruzioni == "neutra" else a.istruzioni
    c = JevClient(a.url, timeout=300)
    esiti = []
    for r in righe:
        allegati = [x for x in r["allegati"].split("|") if x]
        t0 = time.monotonic()
        nomi = list(etichette)
        somma = dict.fromkeys(nomi, 0.0)
        for k in range(a.rotazioni):
            rot = nomi[k % len(nomi):] + nomi[:k % len(nomi)]
            ris = c.classifica(costruisci_richiesta(r["testo"], allegati, {n: etichette[n] for n in rot}, a.modello, istruzioni))
            for n, v in ris["answers"]["tipo"]["probabilities"].items():
                somma[n] += float(v) / a.rotazioni
        out = analizza({"answers": {"tipo": {"choice": max(somma, key=somma.get), "probabilities": somma}}}, a.soglia, a.margine)
        esiti.append({**r, **out, "ms": 1000 * (time.monotonic() - t0), "giusto": out["classe"] == r["etichetta"]})

    n = len(esiti)
    acc = sum(e["giusto"] for e in esiti) / n
    print(f"{n} richieste ({a.split}): accuratezza {acc:.3f}")
    classi = list(ETICHETTE)
    print("\nper classe (precision / recall su", n, "richieste):")
    for k in classi:
        tp = sum(1 for e in esiti if e["etichetta"] == k and e["classe"] == k)
        pred = sum(1 for e in esiti if e["classe"] == k)
        real = sum(1 for e in esiti if e["etichetta"] == k)
        print(f"  {k:12} P={tp / pred if pred else 0:.2f} R={tp / real if real else 0:.2f}  (n={real})")
    print("\nmatrice di confusione (righe = etichetta, colonne = predetta):")
    print("  " + " " * 12 + "".join(f"{k[:6]:>8}" for k in classi))
    for k in classi:
        cnt = Counter(e["classe"] for e in esiti if e["etichetta"] == k)
        print("  " + f"{k:12}" + "".join(f"{cnt[j]:>8}" for j in classi))
    print("\nper difficolta':")
    per = defaultdict(list)
    for e in esiti:
        per[e["difficolta"]].append(e["giusto"])
    for d, v in per.items():
        print(f"  {d:10} {sum(v) / len(v):.2f} (n={len(v)})")
    print("\nconfidenza (probabilita' della classe scelta) -> accuratezza:")
    for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        v = [e["giusto"] for e in esiti if lo <= e["confidenza"] < hi]
        if v:
            print(f"  [{lo:.1f}, {min(hi, 1):.1f}) n={len(v):3} accuratezza {sum(v) / len(v):.2f}")
    inc = [e for e in esiti if e["incerto"]]
    sic = [e for e in esiti if not e["incerto"]]
    print(f"\nincerto (soglia {a.soglia}, margine {a.margine}): {len(inc)}/{n}; accuratezza sui sicuri "
          f"{sum(e['giusto'] for e in sic) / max(1, len(sic)):.2f}, sugli incerti {sum(e['giusto'] for e in inc) / max(1, len(inc)):.2f}")
    ms = sorted(e["ms"] for e in esiti)
    print(f"latenza: p50 {statistics.median(ms):.0f} ms, p95 {ms[int(0.95 * (n - 1))]:.0f} ms")
    print("\nerrori:")
    for e in esiti:
        if not e["giusto"]:
            print(f"  {e['id']} [{e['etichetta']}->{e['classe']} {e['confidenza']:.2f}] ({e['difficolta']}) {e['testo'][:70]}")
    if a.out:
        json.dump(esiti, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

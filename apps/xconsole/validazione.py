"""Interpretazione e controlli sui dati estratti dai documenti: tutto codice deterministico, nessun modello.

Il modello copia i valori COSI' COME SONO STAMPATI ("1.234,56 EUR", "16 ottobre 2026"); qui si convertono in
numeri e mesi, si controllano e si sommano. L'aritmetica non la fa mai l'LLM.
"""
from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

TOLLERANZA = Decimal("0.02")   # differenza ammessa fra imponibile + IVA e totale (arrotondamenti)

MESI = {m: i for i, nomi in enumerate([
    ("gennaio", "gen", "january", "jan"), ("febbraio", "feb", "february"), ("marzo", "mar", "march"),
    ("aprile", "apr", "april"), ("maggio", "mag", "may"), ("giugno", "giu", "june", "jun"),
    ("luglio", "lug", "july", "jul"), ("agosto", "ago", "august", "aug"), ("settembre", "set", "sett", "september", "sep"),
    ("ottobre", "ott", "october", "oct"), ("novembre", "nov", "november"), ("dicembre", "dic", "december", "dec")], 1)
    for m in nomi}


def parse_importo(testo) -> Decimal | None:
    """'1.234,56 €' / '1,234.56' / '€ 12,50' / '12.50 EUR' / '-45,00' -> Decimal; None se non e' un importo."""
    if not isinstance(testo, str):
        return None
    s = re.sub(r"[^\d.,\-+()]", "", testo.replace("−", "-").replace("\xa0", " "))
    negativo = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = s.strip("-+()")
    if not s or not re.search(r"\d", s):
        return None
    if "," in s and "." in s:                       # l'ultimo separatore e' il decimale
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        mig = "." if dec == "," else ","
        s = s.replace(mig, "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        parti = s.split(sep)
        if len(parti) > 2 or len(parti[-1]) == 3 and len(parti[0]) <= 3 and len(parti) == 2 and len(parti[0]) > 0 and sep == ".":
            s = "".join(parti)                       # 1.234.567 / 1.234 -> migliaia
        elif sep == "," and len(parti[-1]) == 3 and len(parti) == 2 and len(parti[0]) <= 3 and parti[0] != "0":
            s = "".join(parti)                       # 1,234 (stile inglese) -> migliaia
        else:
            s = ".".join(parti)
    try:
        v = Decimal(s)
    except InvalidOperation:
        return None
    return -v if negativo else v


def parse_mese(testo) -> str | None:
    """Mese 'YYYY-MM' da una data stampata: 16/10/2026, 2026-10-16, 16 ottobre 2026, ott 2026, 10/2026."""
    if not isinstance(testo, str) or not testo.strip():
        return None
    s = testo.strip().lower()
    m = re.search(r"\b(20\d{2}|19\d{2})[-/.](0?[1-9]|1[0-2])(?:[-/.](?:0?[1-9]|[12]\d|3[01]))?\b", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = re.search(r"\b(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.](\d{4}|\d{2})\b", s)
    if m:
        anno = int(m.group(3)) + (2000 if len(m.group(3)) == 2 else 0)
        return f"{anno}-{int(m.group(2)):02d}"
    m = re.search(r"\b(0?[1-9]|1[0-2])[-/.](20\d{2}|19\d{2})\b", s)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    m = re.search(r"([a-zà-ú]{3,})\.?\s+(?:del\s+|di\s+)?(\d{4})", s)
    if m and m.group(1) in MESI:
        return f"{m.group(2)}-{MESI[m.group(1)]:02d}"
    return None


def valuta_norm(testo) -> str | None:
    if not isinstance(testo, str):
        return None
    t = testo.strip().upper()
    if "€" in t or "EUR" in t:
        return "EUR"
    if "$" in t or "USD" in t:
        return "USD"
    if "£" in t or "GBP" in t:
        return "GBP"
    return t[:3] or None


def interpreta(doc: dict) -> dict:
    """Dal JSON del modello a valori tipizzati + segnalazioni. Non scarta nulla: i dubbi restano visibili."""
    def campo(nome):
        c = doc.get(nome) or {}
        return parse_importo(c.get("valore")) if isinstance(c, dict) else None

    totale, imponibile, iva = campo("totale"), campo("imponibile"), campo("iva")
    mese_comp = parse_mese(doc.get("periodo_competenza"))
    mese_doc = parse_mese(doc.get("data_documento"))
    segnalazioni = []
    mese = mese_comp or mese_doc
    origine_mese = "periodo_competenza" if mese_comp else "data_documento" if mese_doc else None
    if mese_comp and mese_doc and mese_comp != mese_doc:
        segnalazioni.append(f"mese: competenza {mese_comp} diversa dalla data documento {mese_doc} (uso la competenza)")
    if totale is None:
        segnalazioni.append("totale mancante o non leggibile")
    if mese is None:
        segnalazioni.append("mese non determinabile")
    if imponibile is not None and iva is not None and totale is not None and abs(imponibile + iva - totale) > TOLLERANZA:
        segnalazioni.append(f"imponibile {imponibile} + IVA {iva} = {imponibile + iva}, diverso dal totale {totale}")
    valuta = valuta_norm(doc.get("valuta")) or ("EUR" if isinstance(doc.get("totale"), dict) and "€" in str(doc["totale"].get("valore", "")) else None)
    if valuta is None:
        segnalazioni.append("valuta non indicata")
    return {"totale": totale, "imponibile": imponibile, "iva": iva, "mese": mese, "origine_mese": origine_mese,
            "valuta": valuta, "segnalazioni": segnalazioni}


def aggrega(documenti: list[dict]) -> dict:
    """Somma per mese e valuta i documenti con totale, mese e valuta noti; gli altri finiscono in `esclusi`
    con il motivo (non si indovina mai un mese o una valuta)."""
    per_mese: dict = defaultdict(lambda: defaultdict(lambda: Decimal("0")))
    conteggio: dict = defaultdict(lambda: defaultdict(int))
    esclusi = []
    for d in documenti:
        i = d["interpretato"]
        manca = [k for k in ("totale", "mese", "valuta") if i[k] is None]
        if manca:
            esclusi.append({"documento": d["nome"], "mancano": manca})
            continue
        per_mese[i["mese"]][i["valuta"]] += i["totale"]
        conteggio[i["mese"]][i["valuta"]] += 1
    righe = [{"mese": m, "valuta": v, "totale": str(tot), "documenti": conteggio[m][v]}
             for m in sorted(per_mese) for v, tot in sorted(per_mese[m].items())]
    return {"per_mese": righe, "esclusi": esclusi}

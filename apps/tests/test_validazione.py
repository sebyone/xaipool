"""Test delle funzioni pure: importi, mesi, controlli, aggregazione. Uso: PYTHONPATH=apps python apps/tests/test_validazione.py"""
from decimal import Decimal as D

from xconsole.validazione import aggrega, interpreta, parse_importo, parse_mese


def test_importi():
    casi = {"1.234,56 €": D("1234.56"), "€ 12,50": D("12.50"), "12.50 EUR": D("12.50"), "1,234.56": D("1234.56"),
            "-45,00": D("-45.00"), "(45,00)": D("-45.00"), "1.234": D("1234"), "1.234.567,89": D("1234567.89"),
            "0,99": D("0.99"), "EUR 1 234,50": D("1234.50"), "980": D("980"), "12.5": D("12.5"), "3,5": D("3.5")}
    for s, atteso in casi.items():
        assert parse_importo(s) == atteso, (s, parse_importo(s), atteso)
    for s in ("", "abc", None, "€", "--", 12):
        assert parse_importo(s) is None, s


def test_mesi():
    casi = {"16/10/2026": "2026-10", "2026-10-16": "2026-10", "16 ottobre 2026": "2026-10", "ott 2026": "2026-10",
            "10/2026": "2026-10", "3.1.2026": "2026-01", "Settembre 2025": "2025-09", "1 Mar 2026": "2026-03",
            "05/11/26": "2026-11", "gennaio del 2027": "2027-01"}
    for s, atteso in casi.items():
        assert parse_mese(s) == atteso, (s, parse_mese(s), atteso)
    for s in ("", "boh", None, "32/13/2026", "2026"):
        assert parse_mese(s) is None, s


def doc(tot, data="16/10/2026", comp="", imp="", iva="", valuta="EUR"):
    c = lambda v: {"etichetta_originale": "x", "valore": v, "evidenza": v}  # noqa: E731
    return {"totale": c(tot), "imponibile": c(imp), "iva": c(iva), "data_documento": data,
            "periodo_competenza": comp, "valuta": valuta}


def test_interpreta_e_controlli():
    i = interpreta(doc("1.220,00", imp="1.000,00", iva="220,00"))
    assert i["totale"] == D("1220.00") and i["mese"] == "2026-10" and not i["segnalazioni"], i
    i = interpreta(doc("1.250,00", imp="1.000,00", iva="220,00"))
    assert any("diverso dal totale" in s for s in i["segnalazioni"]), i
    i = interpreta(doc("100,00", data="16/10/2026", comp="settembre 2026"))
    assert i["mese"] == "2026-09" and i["origine_mese"] == "periodo_competenza" and any("competenza" in s for s in i["segnalazioni"])
    i = interpreta(doc("", data=""))
    assert i["totale"] is None and i["mese"] is None and len(i["segnalazioni"]) >= 2
    i = interpreta({**doc("10,00"), "valuta": ""})                         # senza simbolo la valuta resta dubbia
    assert i["valuta"] is None and "valuta non indicata" in i["segnalazioni"], i
    assert interpreta({**doc("10 €"), "valuta": ""})["valuta"] == "EUR"


def test_aggregazione():
    docs = [{"nome": n, "interpretato": interpreta(d)} for n, d in [
        ("a", doc("100,10")), ("b", doc("200,20", data="30/10/2026")), ("c", doc("50,00", data="01/11/2026")),
        ("d", doc("10,00", valuta="USD")), ("e", doc("", data="01/11/2026")), ("f", doc("5,00", data=""))]]
    r = aggrega(docs)
    assert r["per_mese"] == [
        {"mese": "2026-10", "valuta": "EUR", "totale": "300.30", "documenti": 2},
        {"mese": "2026-10", "valuta": "USD", "totale": "10.00", "documenti": 1},
        {"mese": "2026-11", "valuta": "EUR", "totale": "50.00", "documenti": 1}], r
    assert {e["documento"]: e["mancano"] for e in r["esclusi"]} == {"e": ["totale"], "f": ["mese"]}, r
    assert str(D("0.1") + D("0.2")) == "0.3"   # aritmetica decimale, non float


if __name__ == "__main__":
    for t in (test_importi, test_mesi, test_interpreta_e_controlli, test_aggregazione):
        t()
        print("ok", t.__name__)
    print("TUTTO OK")

#!/usr/bin/env python3
"""Rigenera docs/XAI.pdf da docs/XAI.md.

Uso:  python3 docs/genera_pdf.py [docs/XAI.md [docs/XAI.pdf]]      (serve reportlab: pip install reportlab)

Il sorgente e' il Markdown. Si riconosce solo il sottoinsieme che il documento usa: titolo (#), sezioni (##, ###), paragrafi,
elenchi (- e 1.), tabelle, blocchi di codice, citazioni (>), **grassetto** e `codice`. Il testo e' controllato prima di
impaginare: i caratteri fuori da Windows-1252 non si stampano con i font standard del PDF (verrebbero riquadri neri).
"""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

AQUI = Path(__file__).parent
SORGENTE = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI / "XAI.md"
DESTINAZIONE = Path(sys.argv[2]) if len(sys.argv) > 2 else SORGENTE.with_suffix(".pdf")

INCHIOSTRO, GRIGIO, ACCENTO = colors.HexColor("#1b1f27"), colors.HexColor("#5b6472"), colors.HexColor("#1f3a8a")
RIGA, SFONDO_TH, SFONDO_COD, SFONDO_NOTA = (colors.HexColor("#d5d9e0"), colors.HexColor("#e8ecf6"),
                                            colors.HexColor("#f3f4f6"), colors.HexColor("#fff7e0"))
MARGINE = 1.8 * cm
LARGHEZZA = A4[0] - 2 * MARGINE

SOSTITUZIONI = {"→": "->", "≥": ">=", "≤": "<=", "≈": "~", "✓": "si", "‑": "-", " ": " "}


def stile(nome, **kw):
    base = dict(fontName="Helvetica", fontSize=9.5, leading=13.2, textColor=INCHIOSTRO, alignment=TA_LEFT)
    base.update(kw)
    return ParagraphStyle(nome, **base)


S = {
    "titolo": stile("Titolo", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=ACCENTO, spaceAfter=4),
    "meta": stile("Meta", fontSize=9.5, textColor=GRIGIO, spaceAfter=10),
    "h2": stile("H2", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=ACCENTO, spaceBefore=16, spaceAfter=6, keepWithNext=1),
    "h3": stile("H3", fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "p": stile("P", spaceAfter=6),
    "li": stile("LI", leftIndent=16, bulletIndent=4, spaceAfter=2.5),
    "cella": stile("Cella", fontSize=8, leading=10.4),
    "cella_th": stile("CellaTH", fontName="Helvetica-Bold", fontSize=8, leading=10.4),
    "nota": stile("Nota", fontSize=9, leading=12.4),
    "codice": ParagraphStyle("Codice", fontName="Courier", fontSize=7, leading=8.6, textColor=INCHIOSTRO),
    "indice_titolo": stile("IndiceTitolo", fontName="Helvetica-Bold", fontSize=13, textColor=ACCENTO, spaceBefore=14, spaceAfter=6),
}


# ------------------------------------------------------------------ testo
def normalizza(testo: str) -> str:
    for a, b in SOSTITUZIONI.items():
        testo = testo.replace(a, b)
    return testo


APRI, CHIUDI = "\ue000", "\ue001"      # segnaposto del grassetto: puo' contenere `codice` (**testo `x`**)


def inline(testo: str) -> str:
    """Markdown in linea -> markup di reportlab. Il grassetto si marca prima di spezzare sui backtick."""
    testo = re.sub(r"\*\*(.+?)\*\*", lambda m: APRI + m.group(1) + CHIUDI, testo)
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    out = []
    for i, parte in enumerate(testo.split("`")):
        if i % 2:   # dentro i backtick
            out.append(f'<font face="Courier" color="#7a1f4d">{esc(parte)}</font>')
        else:
            out.append(esc(parte))
    return "".join(out).replace(APRI, "<b>").replace(CHIUDI, "</b>")


def celle_riga(riga: str) -> list[str]:
    """Spezza una riga di tabella sui `|` che non stanno dentro un `codice`."""
    celle, corrente, nel_codice = [], "", False
    for ch in riga.strip().strip("|"):
        if ch == "`":
            nel_codice = not nel_codice
        if ch == "|" and not nel_codice:
            celle.append(corrente.strip())
            corrente = ""
        else:
            corrente += ch
    celle.append(corrente.strip())
    return celle


# ------------------------------------------------------------------ elementi
def tabella(righe: list[str]):
    dati = [celle_riga(r) for i, r in enumerate(righe) if i != 1]          # la riga 1 e' il separatore
    n = len(dati[0])
    dati = [(r + [""] * n)[:n] for r in dati]
    pesi = [min(max(len(re.sub(r"[`*]", "", dati[r][c])) for r in range(len(dati))), 60) for c in range(n)]
    # larghezza minima di una colonna: la parola piu' lunga (monospazio ~4.9 pt a 8 pt) senza andare a capo a meta' parola
    minimi = [max(len(w) for r in range(len(dati)) for w in re.sub(r"[`*]", "", dati[r][c]).split() or [""]) * 4.9 + 10 for c in range(n)]
    totale = sum(max(p, 6) for p in pesi)
    larghezze = [max(m, LARGHEZZA * max(p, 6) / totale) for m, p in zip(minimi, pesi)]
    eccesso = sum(larghezze) - LARGHEZZA
    if eccesso > 0:      # si toglie spazio alle colonne che ne hanno oltre il minimo
        morbide = [max(w - m, 0) for w, m in zip(larghezze, minimi)]
        tot = sum(morbide) or 1
        larghezze = [w - eccesso * mo / tot for w, mo in zip(larghezze, morbide)]
    else:
        larghezze = [w * LARGHEZZA / sum(larghezze) for w in larghezze]
    celle = [[Paragraph(inline(c), S["cella_th" if r == 0 else "cella"]) for c in riga] for r, riga in enumerate(dati)]
    t = Table(celle, colWidths=larghezze, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), SFONDO_TH), ("GRID", (0, 0), (-1, -1), 0.4, RIGA),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 8)]


def blocco_codice(righe: list[str]):
    lunga = max((len(r) for r in righe), default=0)
    if lunga > 112:
        print(f"ATTENZIONE: riga di codice di {lunga} caratteri, potrebbe uscire dal riquadro", file=sys.stderr)
    t = Table([[Preformatted("\n".join(righe), S["codice"])]], colWidths=[LARGHEZZA], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SFONDO_COD), ("BOX", (0, 0), (-1, -1), 0.4, RIGA),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [t, Spacer(1, 8)]


def citazione(righe: list[str]):
    p = Paragraph(inline(" ".join(righe)), S["nota"])
    t = Table([[p]], colWidths=[LARGHEZZA], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SFONDO_NOTA), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#e0a100")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [t, Spacer(1, 8)]


def converti(md: str) -> tuple[str, str, list]:
    """(titolo, riga_meta, flowables)"""
    righe = md.split("\n")
    titolo, meta, storia, i = "", "", [], 0
    while i < len(righe):
        r = righe[i]
        if not r.strip():
            i += 1
        elif r.startswith("# ") and not titolo:
            titolo = r[2:].strip()
            i += 1
        elif titolo and not meta and not r.startswith(("#", ">", "|", "```", "- ")):
            meta = r.strip()
            i += 1
        elif r.startswith("```"):
            blocco, i = [], i + 1
            while i < len(righe) and not righe[i].startswith("```"):
                blocco.append(righe[i])
                i += 1
            storia += blocco_codice(blocco)
            i += 1
        elif r.startswith("## "):
            storia.append(Paragraph(inline(r[3:].strip()), S["h2"]))
            i += 1
        elif r.startswith("### "):
            storia.append(Paragraph(inline(r[4:].strip()), S["h3"]))
            i += 1
        elif r.startswith("|"):
            blocco = []
            while i < len(righe) and righe[i].startswith("|"):
                blocco.append(righe[i])
                i += 1
            storia += tabella(blocco)
        elif r.startswith(">"):
            blocco = []
            while i < len(righe) and righe[i].startswith(">"):
                blocco.append(righe[i].lstrip("> ").strip())
                i += 1
            storia += citazione(blocco)
        elif re.match(r"^(- |\d+\. )", r):
            while i < len(righe) and re.match(r"^(- |\d+\. )", righe[i]):
                m = re.match(r"^(- |(\d+)\. )(.*)", righe[i])
                storia.append(Paragraph(inline(m.group(3)), S["li"], bulletText="•" if m.group(2) is None else m.group(2) + "."))
                i += 1
            storia.append(Spacer(1, 4))
        else:
            par = []
            while i < len(righe) and righe[i].strip() and not re.match(r"^(#|>|\||```|- |\d+\. )", righe[i]):
                par.append(righe[i].strip())
                i += 1
            storia.append(Paragraph(inline(" ".join(par)), S["p"]))
    return titolo, meta, storia


# ------------------------------------------------------------------ documento
class NumeratoCanvas(canvas.Canvas):
    """Intestazione con 'n / N': il totale si conosce solo a fine impaginazione."""
    intestazione = ""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._pagine = []

    def showPage(self):
        self._pagine.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._pagine)
        for stato in self._pagine:
            self.__dict__.update(stato)
            self.setFont("Helvetica", 8)
            self.setFillColor(GRIGIO)
            self.drawString(MARGINE, A4[1] - 1.1 * cm, self.intestazione)
            self.drawRightString(A4[0] - MARGINE, A4[1] - 1.1 * cm, f"{self._pageNumber} / {n}")
            self.setStrokeColor(RIGA)
            self.line(MARGINE, A4[1] - 1.3 * cm, A4[0] - MARGINE, A4[1] - 1.3 * cm)
            super().showPage()
        super().save()


class Documento(BaseDocTemplate):
    def __init__(self, nome, **kw):
        super().__init__(nome, pagesize=A4, leftMargin=MARGINE, rightMargin=MARGINE, topMargin=1.9 * cm, bottomMargin=1.6 * cm, **kw)
        self.addPageTemplates([PageTemplate("p", frames=[Frame(MARGINE, 1.6 * cm, LARGHEZZA, A4[1] - 3.5 * cm, id="f", leftPadding=0,
                                                                 rightPadding=0, topPadding=0, bottomPadding=0)])])

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "H2":
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))


def main():
    md = normalizza(SORGENTE.read_text(encoding="utf-8"))
    cattivi = sorted({c for c in md if not c.encode("cp1252", errors="ignore")})
    if cattivi:
        sys.exit("Caratteri non stampabili con i font standard del PDF: " + " ".join(f"{c!r} (U+{ord(c):04X})" for c in cattivi))
    titolo, meta, corpo = converti(md)
    NumeratoCanvas.intestazione = f"{titolo.split(':')[0]} · documento tecnico (prototipo)"

    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOC0", fontName="Helvetica", fontSize=10, leading=15, textColor=INCHIOSTRO, leftIndent=4, rightIndent=12)]
    toc.dotsMinLevel = 0
    # prima pagina: titolo, riga di versione, nota di stato (il primo blocco `>`), indice; poi le sezioni
    nota = next((f for f in corpo if isinstance(f, Table) and f._cellvalues and isinstance(f._cellvalues[0][0], Paragraph)
                 and f._cellvalues[0][0].style.name == "Nota"), None)
    resto = [f for f in corpo if f is not nota]
    storia = [Paragraph(inline(titolo), S["titolo"]), Paragraph(inline(meta), S["meta"])]
    if nota is not None:
        storia += [nota, Spacer(1, 8)]
    storia += [Paragraph("Indice", S["indice_titolo"]), toc, PageBreak()] + [f for f in resto if not (isinstance(f, Spacer) and f is resto[0])]
    doc = Documento(str(DESTINAZIONE), title=titolo, author="Claude per l'AI Model Pool", subject=meta)
    doc.multiBuild(storia, canvasmaker=NumeratoCanvas)
    print(f"{DESTINAZIONE} generato")


if __name__ == "__main__":
    main()

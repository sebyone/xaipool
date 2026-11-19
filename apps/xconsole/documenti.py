"""Documenti in ingresso -> pagine. PDF (testo nativo + immagine di pagina) e immagini, con limiti: sono input non fidato."""
from __future__ import annotations

import io
from dataclasses import dataclass

MAX_BYTE = 20 * 1024 * 1024
MAX_PIXEL = 40_000_000
MAX_PAGINE = 8            # per documento: oltre, si avvisa e si taglia (il contesto del modello e' limitato)
LATO_MAX = 2200           # px del lato lungo mandato all'OCR
MIN_CARATTERI_NATIVI = 40  # sotto, il PDF e' una scansione: serve l'OCR


class DocumentoNonValido(ValueError):
    pass


@dataclass
class Pagina:
    n: int
    png: bytes
    testo_nativo: str = ""


def _png(img) -> bytes:
    from PIL import Image

    img = img.convert("RGB")
    lato = max(img.size)
    if lato > LATO_MAX:
        s = LATO_MAX / lato
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def apri(nome: str, dati: bytes, max_pagine: int = MAX_PAGINE) -> tuple[list[Pagina], list[str]]:
    """(pagine, avvisi). Solleva DocumentoNonValido se non e' ne' un PDF ne' un'immagine entro i limiti."""
    if len(dati) > MAX_BYTE:
        raise DocumentoNonValido(f"{nome}: oltre {MAX_BYTE // (1024 * 1024)} MB")
    avvisi: list[str] = []
    if dati[:5] == b"%PDF-":
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(dati)
        except Exception as e:  # noqa: BLE001
            raise DocumentoNonValido(f"{nome}: PDF non leggibile ({e})") from e
        totale = len(pdf)
        if totale > max_pagine:
            avvisi.append(f"{nome}: {totale} pagine, elaboro solo le prime {max_pagine}")
        pagine = []
        for i in range(min(totale, max_pagine)):
            p = pdf[i]
            testo = p.get_textpage().get_text_range() or ""
            pagine.append(Pagina(i + 1, _png(p.render(scale=2.0).to_pil()), testo.strip()))
            p.close()
        pdf.close()
        return pagine, avvisi
    from PIL import Image

    try:
        with Image.open(io.BytesIO(dati)) as img:
            if img.width * img.height > MAX_PIXEL:
                raise DocumentoNonValido(f"{nome}: {img.width}x{img.height} pixel, oltre il limite")
            img.load()
            return [Pagina(1, _png(img))], avvisi
    except DocumentoNonValido:
        raise
    except Exception as e:  # noqa: BLE001
        raise DocumentoNonValido(f"{nome}: non e' un PDF ne' un'immagine ({e})") from e

"""Le immagini in entrata e in uscita: limiti, decodifica, JPEG.

Input non fidato: byte e pixel si controllano prima di decodificare, contro le
decompression bomb (un processo senza memoria lascia i contenuti bloccati).
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re

# Coprono ogni foto da telefono; il tetto di OpenCV si allinea qui.
MAX_BYTE = 16 * 1024 * 1024
MAX_PIXEL = 40_000_000
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_PIXEL))

_DATA_URL_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.S)


class ImmagineNonValida(ValueError):
    """L'immagine supera i limiti o non è un'immagine."""


def spezza_data_url(valore: str) -> tuple[str, bytes]:
    """(mime, byte) di una data URL base64, entro MAX_BYTE."""
    trovato = _DATA_URL_RE.match(valore.strip())
    if not trovato:
        raise ImmagineNonValida("data URL non riconosciuta")
    dati = trovato.group(2)
    if len(dati) * 3 // 4 > MAX_BYTE:
        raise ImmagineNonValida(f"immagine oltre {MAX_BYTE // (1024 * 1024)} MB")
    try:
        return trovato.group(1), base64.b64decode(dati, validate=False)
    except (binascii.Error, ValueError) as errore:
        raise ImmagineNonValida(f"base64 non valido: {errore}") from None


def controlla(dati: bytes) -> None:
    """Byte e pixel entro i limiti, letti dall'intestazione senza decodificare."""
    if len(dati) > MAX_BYTE:
        raise ImmagineNonValida(f"immagine oltre {MAX_BYTE // (1024 * 1024)} MB")
    from PIL import Image

    try:
        with Image.open(io.BytesIO(dati)) as img:
            larghezza, altezza = img.size
    except Exception as errore:
        raise ImmagineNonValida(f"formato non riconosciuto: {errore}") from None
    if larghezza * altezza > MAX_PIXEL:
        raise ImmagineNonValida(f"immagine di {larghezza}x{altezza} pixel, oltre il limite")


def decodifica(dati: bytes, lato_max: int):
    """Il frame BGR, ridotto a `lato_max` sul lato lungo."""
    import cv2
    import numpy as np

    controlla(dati)
    frame = cv2.imdecode(np.frombuffer(dati, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ImmagineNonValida("immagine non decodificabile")
    altezza, larghezza = frame.shape[:2]
    lungo = max(altezza, larghezza)
    if lungo > lato_max:
        scala = lato_max / lungo
        frame = cv2.resize(frame, (int(larghezza * scala), int(altezza * scala)),
                           interpolation=cv2.INTER_AREA)
    return frame


def codifica_jpeg(frame, qualita: int = 90) -> bytes | None:
    """Il frame in JPEG, o None se non è codificabile."""
    import cv2

    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, qualita])
    return buffer.tobytes() if ok else None

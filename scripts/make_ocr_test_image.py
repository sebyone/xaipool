"""Genera un'immagine PNG con testo noto, per provare i modelli OCR/VLM senza avere un'immagine.

Uso: venv/llm/bin/python scripts/make_ocr_test_image.py /tmp/ocr_test.png
Richiede Pillow (presente nel venv llm insieme a vLLM).
"""
import sys

from PIL import Image, ImageDraw, ImageFont

LINES = ["Fattura n. 2026/0457", "Totale: 1.234,56 EUR", "Data: 16/10/2026"]


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ocr_test.png"
    img = Image.new("RGB", (900, 300), "white")
    d = ImageDraw.Draw(img)
    f = font(40)
    for i, line in enumerate(LINES):
        d.text((30, 40 + i * 80), line, fill="black", font=f)
    img.save(out)
    print(out)


if __name__ == "__main__":
    main()

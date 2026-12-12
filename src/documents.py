"""Turn downloaded bytes into pages: images, multi-page TIFFs and PDFs."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterator

from PIL import Image, ImageOps

PDF_DPI = 150
MAX_PIXELS = 40_000_000          # refuse decompression bombs
MAX_SIDE = 3000                  # larger images are scaled down before OCR
MIN_TEXT_LAYER_CHARS = 10

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class DocumentError(Exception):
    """Unreadable document; message is safe to show to the user."""


@dataclass
class Page:
    number: int                  # 1-based
    total: int                   # pages in the document
    image: Image.Image | None    # RGB image to OCR (None when text layer is used)
    text_layer: str | None = None


def sniff(content: bytes) -> str:
    head = content[:16]
    if head.startswith(b"%PDF") or b"%PDF" in content[:1024]:
        return "pdf"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG"):
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:2] == b"BM":
        return "bmp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return "unknown"


def _normalize(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return img


def _usable_text(text: str) -> bool:
    chars = [c for c in text if not c.isspace()]
    if len(chars) < MIN_TEXT_LAYER_CHARS:
        return False
    bad = sum(1 for c in chars if c == "�" or "" <= c <= "" or ord(c) < 32)
    return bad < 0.05 * len(chars)


def iter_pages(content: bytes, max_pages: int, use_text_layer: bool = True) -> tuple[int, Iterator[Page]]:
    """Return (total pages in document, iterator over at most max_pages pages)."""
    kind = sniff(content)
    if kind == "pdf":
        return _pdf_pages(content, max_pages, use_text_layer)
    if kind == "unknown":
        raise DocumentError("unsupported file type (expected PDF, JPEG, PNG, WEBP, TIFF, BMP or GIF)")
    try:
        img = Image.open(io.BytesIO(content))
        n = getattr(img, "n_frames", 1) if kind == "tiff" else 1
    except Image.DecompressionBombError:
        raise DocumentError("image is too large") from None
    except Exception:
        raise DocumentError("could not decode image") from None

    def gen():
        for i in range(min(n, max_pages)):
            try:
                img.seek(i)
                img.load()
                frame = _normalize(img.copy())
            except Image.DecompressionBombError:
                raise DocumentError("image is too large") from None
            except Exception:
                raise DocumentError("could not decode image") from None
            yield Page(number=i + 1, total=n, image=frame)

    return n, gen()


def _pdf_pages(content: bytes, max_pages: int, use_text_layer: bool):
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(content)
    except pdfium.PdfiumError as e:
        msg = str(e).lower()
        if "password" in msg:
            raise DocumentError("PDF is password protected") from None
        raise DocumentError("could not open PDF") from None
    n = len(pdf)

    def gen():
        try:
            for i in range(min(n, max_pages)):
                page = pdf[i]
                try:
                    if use_text_layer:
                        tp = page.get_textpage()
                        text = tp.get_text_bounded()
                        tp.close()
                        if _usable_text(text):
                            yield Page(number=i + 1, total=n, image=None,
                                       text_layer=text.replace("\r\n", "\n").strip())
                            continue
                    w, h = page.get_size()
                    scale = PDF_DPI / 72
                    if w * h * scale * scale > MAX_PIXELS:
                        scale = (MAX_PIXELS / (w * h)) ** 0.5
                    bitmap = page.render(scale=scale)
                    img = _normalize(bitmap.to_pil())
                    bitmap.close()
                    yield Page(number=i + 1, total=n, image=img)
                finally:
                    page.close()
        finally:
            pdf.close()

    return n, gen()

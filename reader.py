"""Split a file into text and page images, then name the keys that hold them."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from PIL import Image

import constants

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".gif", ".bmp"}


class Page:
    """One page or one picture. Text is kept whole. A drawing also has a PNG."""

    def __init__(
        self,
        number: int,
        role: str,
        text: str = "",
        image_png: bytes | None = None,
        width: int = 0,
        height: int = 0,
    ) -> None:
        self.number = number
        self.role = role
        self.text = text
        self.image_png = image_png
        self.width = width
        self.height = height


class Document:
    """A file after it has been split. Pages stay in order."""

    def __init__(self, path: str, pages: list[Page]) -> None:
        self.path = path
        self.pages = pages

    def plain_text(self) -> str:
        """The text layer only. Drawing pixels are not in here."""
        parts = []
        for page in self.pages:
            if page.text:
                parts.append(f"Page {page.number}\n{page.text}")
        return "\n\n".join(parts)


class Reader:
    """Read PDF and image bytes into pages. Other files stay text."""

    def read(self, path: str, data: bytes) -> Document:
        suffix = Path(path).suffix.lower()
        if suffix == ".pdf" or data.startswith(b"%PDF-"):
            return Document(path, self._pdf(data))
        if suffix in IMAGE_SUFFIXES:
            return Document(path, [self._image(data)])
        return Document(path, [self._text(data)])

    def _pdf(self, data: bytes) -> list[Page]:
        pdf = pdfium.PdfDocument(data)
        pages: list[Page] = []
        try:
            for index in range(len(pdf)):
                page = pdf[index]
                try:
                    pages.append(self._pdf_page(page, index + 1))
                finally:
                    page.close()
        finally:
            pdf.close()
        return pages

    def _pdf_page(self, page, number: int) -> Page:
        text = self._page_text(page)
        paths, images = self._graphics(page)
        if text and (paths or images):
            role = "mixed"
        elif text:
            role = "text"
        else:
            role = "drawing"
        image_png = None
        width = height = 0
        if role != "text":
            image_png, width, height = self._render(page)
        return Page(number, role, text, image_png, width, height)

    def _page_text(self, page) -> str:
        textpage = page.get_textpage()
        try:
            text = textpage.get_text_bounded() or ""
        finally:
            textpage.close()
        return text.strip()

    def _graphics(self, page) -> tuple[int, int]:
        paths = images = 0
        for obj in page.get_objects(max_depth=2):
            try:
                drawn = (
                    pdfium_raw.FPDF_PAGEOBJ_PATH,
                    pdfium_raw.FPDF_PAGEOBJ_SHADING,
                )
                if obj.type in drawn:
                    paths += 1
                elif obj.type == pdfium_raw.FPDF_PAGEOBJ_IMAGE:
                    images += 1
            finally:
                close = getattr(obj, "close", None)
                if close:
                    close()
        return paths, images

    def _render(self, page) -> tuple[bytes, int, int]:
        width, height = page.get_size()
        long_side = max(width, height, 1)
        scale = min(2.0, constants.IMAGE_MAX_PX / long_side)
        bitmap = page.render(scale=scale)
        try:
            image = bitmap.to_pil()
            return _png(image), image.width, image.height
        finally:
            bitmap.close()

    def _image(self, data: bytes) -> Page:
        image = Image.open(io.BytesIO(data))
        image = image.convert("RGB")
        image.thumbnail((constants.IMAGE_MAX_PX, constants.IMAGE_MAX_PX))
        return Page(1, "drawing", "", _png(image), image.width, image.height)

    def _text(self, data: bytes) -> Page:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        if text.count("\ufffd") > 20:
            text = ""
        role = "text" if text.strip() else "drawing"
        return Page(1, role, text.strip())


def file_key(path: str) -> str:
    """Stable pad key for a project path."""
    raw = path.strip().lstrip("/") or "file"
    cleaned = raw.replace("/", "__")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in cleaned)
    return f"file:{safe}"


def image_file(key: str) -> str:
    """Where a rendered page is stored in box 1."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key)
    return os.path.join(constants.PAGE_DIR, safe + ".png")


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

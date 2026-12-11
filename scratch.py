"""The scratch graph for one task, and the answer file written from it."""

from __future__ import annotations

import os

import constants
import place
import taskbridge as tb
from guard import Guard, GuardError
from pad import Pad
from reader import Document, file_key, image_file


class Scratch:
    """Prior, problem notes, and the saved pad. Harness calls this object."""

    def __init__(
        self,
        session: tb.Session,
        guard: Guard,
        path: str = constants.SCRATCH_PATH,
    ) -> None:
        self.session = session
        self.guard = guard
        self.pad = Pad(guard, path)

    def write_prior(self, text: str) -> None:
        """Store what the model knows before it reads the problem."""
        self.pad.write_prior(text)

    def add_fact(self, key: str, note: str, links: list[str] | None = None) -> None:
        """Keep a problem fact on its key. Old text on that key stays."""
        self.pad.add_fact(key, note, links)

    def edit_fact(self, key: str, note: str, links: list[str] | None = None) -> None:
        """Replace one note with the task's fact. The graph is saved."""
        self.pad.replace_fact(key, note, links)

    def prompt_view(self) -> str:
        """Mind map sent with the next file. Older notes collapse when it is long."""
        return self.pad.prompt_view(constants.MAP_PROMPT_CHARS)

    def keys(self) -> list[str]:
        """The names the model sees. Opening a key is what recalls the note."""
        return self.pad.keys()

    def mind_map(self) -> str:
        """The pad as one tree. Built again after every stored fact."""
        return self.pad.mind_map()

    def open_key(self, key: str) -> dict:
        """Recall one node: the note, the links, and the page image if it has one."""
        record = self.pad.open(key)
        path = image_file(key)
        if os.path.isfile(path):
            record["image_path"] = path
        return record

    def store_document(self, document: Document) -> list[str]:
        """Put each page's text and drawing into the pad. Text is stored whole."""
        parent = file_key(document.path)
        children: list[str] = []
        lines = [document.path, f"pages: {len(document.pages)}"]
        for page in document.pages:
            text_key = f"{parent}:p{page.number}:text"
            drawing_key = f"{parent}:p{page.number}:drawing"
            lines.append(f"page {page.number}: {page.role}")
            if page.text:
                links = [parent]
                if page.image_png:
                    links.append(drawing_key)
                self.add_fact(text_key, page.text, links)
                children.append(text_key)
            if page.image_png:
                path = image_file(drawing_key)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as handle:
                    handle.write(page.image_png)
                note = (
                    f"Page {page.number} of {document.path} is a {page.role} page. "
                    f"Image {page.width}x{page.height} px, file {path}."
                )
                if page.text:
                    note += f" The text layer is on {text_key}."
                else:
                    note += " This page has no text layer. Read the image."
                links = [parent]
                if page.text:
                    links.append(text_key)
                self.add_fact(drawing_key, note, links)
                children.append(drawing_key)
        self.add_fact(parent, "\n".join(lines), children)
        return [parent, *children]

    def write_scratch(self) -> str:
        """Save the graph in box 1. The answer file may be written after this."""
        if not self.guard.prior_done:
            raise GuardError("write what you know before saving the scratch pad")
        self.pad.save()
        self.guard.mark_scratch()
        return self.pad.path

    async def write_answer(self, path: str, text: str) -> bytes | str:
        """Write one answer file in box 2, only after the scratch pad exists.

        Returns what was written, in the format the file name calls for.
        """
        if not self.guard.answer_written:
            self.guard.allow_answer()
        payload = place.file_bytes(path, text)
        await self.session.write_file(path, payload)
        self.guard.mark_answer()
        return payload

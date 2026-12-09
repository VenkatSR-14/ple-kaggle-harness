"""Where the answer file goes. The model writes the contents. This picks the path."""

from __future__ import annotations

import re
from pathlib import Path

import constants

# A file path in the task text. A folder has no suffix, so it does not match.
_FILE = re.compile(r"(?<![\w.-])(/[\w./~+-]+\.[A-Za-z0-9]{1,8})")
_WRITE_WORDS = ("write", "save", "answer to")


def answer_path(instruction: str, workdir: str, given: str) -> str:
    """Absolute path inside the project. A path the task names wins."""
    named = _named_target(instruction)
    if named:
        return _inside(workdir, named)
    if not given.strip():
        return ""
    placed = _collapse(workdir, given.strip().strip("`\"'"))
    folder = _answer_folder(instruction, workdir)
    if folder and not _under(folder, placed):
        placed = folder.rstrip("/") + "/" + Path(placed).name
    return _inside(workdir, placed)


def answer_folder(instruction: str, workdir: str) -> str:
    """The folder the task told us to write into."""
    return _answer_folder(instruction, workdir) or _root(workdir)


def fit_notes(blocks: list[str], limit: int = constants.DOSSIER_CHARS) -> str:
    """Every note, cut evenly when the whole set would be too long to send."""
    text = "\n\n".join(blocks)
    if len(text) <= limit:
        return text
    room = max(200, limit // max(1, len(blocks)))
    cut = []
    for block in blocks:
        if len(block) <= room:
            cut.append(block)
        else:
            cut.append(block[:room] + "\n[note cut here]")
    return "\n\n".join(cut)


def _named_target(instruction: str) -> str:
    """The one file a write sentence names. Two names means the model chooses."""
    found: list[str] = []
    for line in instruction.splitlines():
        low = line.lower()
        for word in _WRITE_WORDS:
            at = low.find(word)
            if at < 0:
                continue
            for path in _FILE.findall(line[at:]):
                if path not in found:
                    found.append(path)
    if len(found) == 1:
        return found[0]
    return ""


def _answer_folder(instruction: str, workdir: str) -> str:
    """output/ when the task says the answer files go there."""
    text = instruction.lower()
    marks = ("under `output/`", "under output/", "in output/", "into output/")
    if any(mark in text for mark in marks):
        return _root(workdir) + "/output"
    return ""


def _collapse(workdir: str, given: str) -> str:
    """Join a relative path. A second copy of the project folder is removed."""
    root = _root(workdir)
    tail = root.lstrip("/")
    path = given
    if not path.startswith("/"):
        if tail and (path == tail or path.startswith(tail + "/")):
            path = "/" + path
        else:
            path = root + "/" + path.lstrip("./")
    doubled = root + "/" + tail
    while tail and (path == doubled or path.startswith(doubled + "/")):
        path = root + path[len(doubled) :]
    return path


def _inside(workdir: str, path: str) -> str:
    """Keep the file in the project. A path outside it keeps only the file name."""
    root = _root(workdir)
    if _under(root, path):
        return path
    return root + "/" + Path(path).name


def _under(root: str, path: str) -> bool:
    base = root.rstrip("/") or "/"
    target = path.rstrip("/") or "/"
    return target == base or target.startswith(base + "/")


def _root(workdir: str) -> str:
    return workdir.rstrip("/") or "/"

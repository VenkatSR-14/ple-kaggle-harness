"""One model reply, parsed into one action."""

from __future__ import annotations

import json

ACTIONS = (
    "PRIOR",
    "COMMAND",
    "CAT",
    "READ",
    "FACT",
    "EDIT",
    "MAP",
    "TREE",
    "OPEN",
    "ANSWER",
    "FINISH",
)


class Action:
    """The action name and the text under it."""

    def __init__(
        self,
        name: str,
        body: str,
        adds: list[tuple[str, str, list[str]]] | None = None,
        edits: list[tuple[str, str, list[str]]] | None = None,
    ) -> None:
        self.name = name
        self.body = body
        self.adds = list(adds or [])
        self.edits = list(edits or [])

    def fact(self) -> tuple[str, str, list[str]]:
        """key, note, and links from a FACT body."""
        key = ""
        links: list[str] = []
        note: list[str] = []
        started = False
        for line in self.body.splitlines():
            lower = line.lower()
            if not started and lower.startswith("key:"):
                key = line.split(":", 1)[1].strip()
            elif not started and lower.startswith("links:"):
                raw = line.split(":", 1)[1]
                links = [part.strip() for part in raw.split(",") if part.strip()]
            else:
                started = True
                note.append(line)
        return key, "\n".join(note).strip(), links

    def answer(self) -> tuple[str, str]:
        """Path and file body from an ANSWER body."""
        lines = self.body.splitlines()
        if lines and lines[0].lower().startswith("path:"):
            path = lines[0].split(":", 1)[1].strip()
            rest = lines[1:]
            if rest and rest[0] == "":
                rest = rest[1:]
            return path, "\n".join(rest)
        return "", self.body


def parse_reply(text: str) -> Action:
    """Read one action from JSON, or from a first line that is its name."""
    cleaned = _strip_fence(text.strip())
    if not cleaned:
        return Action("", "")
    parsed = _from_json(cleaned)
    if parsed is not None:
        return parsed
    lines = cleaned.splitlines()
    name = _action_name(lines[0])
    body = "\n".join(lines[1:]).strip()
    if not name:
        return Action("", cleaned)
    return Action(name, body)


def parse_answer(text: str) -> Action:
    """The answer turn. The reply is the file, unless it came back as JSON."""
    cleaned = _strip_fence(text.strip())
    if cleaned.startswith("{"):
        parsed = _from_json(cleaned)
        if parsed is not None and parsed.name == "ANSWER":
            return parsed
    lines = cleaned.splitlines()
    if lines and _action_name(lines[0]) == "ANSWER":
        cleaned = "\n".join(lines[1:]).strip()
    return Action("ANSWER", "path: \n" + cleaned)


def _from_json(text: str) -> Action | None:
    start = text.find("{")
    if start < 0:
        return None
    try:
        data, _end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    name = str(data.get("action") or "").strip().upper()
    if name not in ACTIONS:
        return Action("", text)
    raw_body = data.get("body")
    body = "" if raw_body is None else str(raw_body).strip()
    if name == "MAP":
        return Action(
            name,
            body,
            _map_items(data.get("add")),
            _map_items(data.get("edit")),
        )
    if name in ("FACT", "EDIT"):
        links = data.get("links") or []
        if isinstance(links, str):
            links = [links]
        joined = ", ".join(str(item).strip() for item in links if str(item).strip())
        key = str(data.get("key") or "").strip()
        body = f"key: {key}\nlinks: {joined}\n{body}"
    elif name == "ANSWER":
        path = str(data.get("path") or "").strip()
        body = f"path: {path}\n{body}"
    return Action(name, body)


def _map_items(raw: object) -> list[tuple[str, str, list[str]]]:
    """Keys, notes, and links from a MAP add or edit array."""
    if not isinstance(raw, list):
        return []
    items = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        links = item.get("links") or []
        if isinstance(links, str):
            links = [links]
        items.append(
            (
                str(item.get("key") or "").strip(),
                str(item.get("body") or "").strip(),
                [str(link).strip() for link in links if str(link).strip()],
            )
        )
    return items


def _action_name(line: str) -> str:
    """The action, when the line is that name and nothing else."""
    text = line.strip()
    if text.startswith(("* ", "- ", "> ")):
        text = text[2:].strip()
    text = text.strip("*`")
    head, _, rest = text.partition(":")
    head = head.strip().upper()
    if head in ACTIONS and not rest.strip():
        return head
    return ""


def _strip_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()

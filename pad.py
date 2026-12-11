"""Adjacency list for one task. Each key is a node. Its links are the edges."""

from __future__ import annotations

import json
import os

import constants
from guard import Guard, GuardError


class Node:
    """One stored fact. The note is kept whole. Links are the next keys."""

    def __init__(
        self,
        key: str,
        note: str = "",
        links: list[str] | None = None,
    ) -> None:
        self.key = key
        self.note = note
        self.links = list(links or [])

    def add_note(self, note: str) -> str:
        """Append text. Returns the bytes that were new."""
        extra = note.strip()
        if not extra:
            return ""
        if not self.note:
            self.note = extra
            return extra
        if extra in self.note.split("\n"):
            return ""
        self.note = self.note + "\n" + extra
        return "\n" + extra

    def add_links(self, links: list[str]) -> list[str]:
        """Add edges that are not already stored. Returns the new ones."""
        added = []
        for link in links:
            name = link.strip()
            if not name or name == self.key or name in self.links:
                continue
            self.links.append(name)
            added.append(name)
        return added

    def to_dict(self) -> dict:
        return {"note": self.note, "links": list(self.links)}


class Pad:
    """The scratch graph. Lookup by key is one dictionary read."""

    def __init__(self, guard: Guard, path: str = constants.SCRATCH_PATH) -> None:
        self.guard = guard
        self.path = path
        self.prior = ""
        self.nodes: dict[str, Node] = {}
        self.load()

    def write_prior(self, text: str) -> None:
        """Store what the model knows before it reads the problem."""
        self.guard.allow_prior()
        extra = text.strip()
        if not extra:
            raise GuardError("prior is empty")
        if self.prior:
            added = "" if extra in self.prior.split("\n") else "\n" + extra
            combined = self.prior if not added else self.prior + added
        else:
            added = extra
            combined = extra
        self.guard.charge(len(added.encode("utf-8")))
        self.prior = combined
        self.guard.mark_prior()
        self.save()

    def add_fact(self, key: str, note: str, links: list[str] | None = None) -> None:
        """Store a fact. An existing key keeps its old note and gains the new one."""
        self.guard.allow_fact()
        name = key.strip()
        if not name or name == constants.PRIOR_KEY:
            raise GuardError("a fact needs its own key")
        body = note.strip()
        edges = list(links or [])
        if not body and not edges:
            raise GuardError("a fact needs a note or a link")
        node = self.nodes.get(name)
        if node is None:
            node = Node(name)
            self.nodes[name] = node
        added_note = node.add_note(body)
        added_links = node.add_links(edges)
        extra = added_note + "".join(added_links)
        try:
            self.guard.charge(len(extra.encode("utf-8")))
        except GuardError:
            self._undo(node, added_note, added_links)
            raise
        self.guard.mark_noted()
        self.save()

    def replace_fact(
        self,
        key: str,
        note: str,
        links: list[str] | None = None,
    ) -> None:
        """Replace one note. Empty links keep the edges already stored."""
        self.guard.allow_fact()
        name = key.strip()
        node = self.nodes.get(name)
        if node is None:
            raise GuardError(f"{name} is not in the pad")
        body = note.strip()
        if not body:
            raise GuardError("an edit needs the new note")
        new_links = list(node.links if not links else links)
        old_size = len((node.note + "".join(node.links)).encode("utf-8"))
        new_size = len((body + "".join(new_links)).encode("utf-8"))
        delta = new_size - old_size
        if delta > 0:
            self.guard.charge(delta)
        elif delta < 0:
            self.guard.release(-delta)
        node.note = body
        node.links = new_links
        self.guard.mark_noted()
        self.save()

    def prompt_view(self, budget: int) -> str:
        """The map for the next file. Past the budget, older notes collapse."""
        if not self.nodes:
            return "(none)"
        blocks = []
        for key, node in self.nodes.items():
            links = ", ".join(node.links)
            blocks.append((key, f"{key}\n{node.note}\nlinks: {links}"))
        whole = "\n\n".join(block for _key, block in blocks)
        if len(whole) <= budget:
            return whole
        kept: list[str] = []
        used = 0
        seen: set[str] = set()
        for key, block in reversed(blocks):
            if used + len(block) > budget:
                break
            kept.append(block)
            seen.add(key)
            used += len(block) + 2
        older = []
        for key, node in self.nodes.items():
            if key in seen:
                continue
            line = node.note.split("\n", 1)[0].strip()
            if len(line) > 80:
                line = line[:80] + "..."
            older.append(f"{key}: {line}" if line else key)
        head = "Earlier keys\n" + "\n".join(older) if older else ""
        body = "\n\n".join(reversed(kept))
        return "\n\n".join(part for part in (head, body) if part)

    def keys(self) -> list[str]:
        """Names only. The notes stay in the pad until a key is opened."""
        names = [constants.PRIOR_KEY] if self.prior else []
        names.extend(self.nodes)
        return names

    def mind_map(self) -> str:
        """Each key once, under the first key that links to it."""
        if not self.prior and not self.nodes:
            return "(none)"
        pointed = set()
        for node in self.nodes.values():
            for link in node.links:
                if link in self.nodes:
                    pointed.add(link)
        roots = [key for key in self.nodes if key not in pointed]
        lines: list[str] = []
        seen: set[str] = set()

        def emit(key: str, depth: int) -> None:
            if key not in self.nodes or key in seen:
                return
            seen.add(key)
            node = self.nodes[key]
            cross = [
                link for link in node.links if link in seen and link in self.nodes
            ]
            fresh = [
                link
                for link in node.links
                if link in self.nodes and link not in seen
            ]
            suffix = f" -> {', '.join(cross)}" if cross else ""
            lines.append(f"{'  ' * depth}{key}{suffix}")
            for link in fresh:
                emit(link, depth + 1)

        depth = 0
        if self.prior:
            lines.append("prior")
            depth = 1
        for key in roots:
            emit(key, depth)
        for key in self.nodes:
            emit(key, depth)
        return "\n".join(lines)

    def open(self, key: str) -> dict:
        """Recall one node: the full note and the keys it links to."""
        name = key.strip()
        if name == constants.PRIOR_KEY:
            if not self.prior:
                raise GuardError("prior has not been written")
            return {
                "key": constants.PRIOR_KEY,
                "note": self.prior,
                "links": list(self.nodes),
            }
        node = self.nodes.get(name)
        if node is None:
            raise GuardError(f"{name} is not in the pad")
        return {"key": node.key, "note": node.note, "links": list(node.links)}

    def save(self) -> None:
        """Write the whole graph. A failed write leaves the previous file."""
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        payload = {
            "prior": self.prior,
            "nodes": {key: node.to_dict() for key, node in self.nodes.items()},
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2)
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(raw)
        os.replace(temporary, self.path)

    def load(self) -> None:
        """Reload a pad already on disk so a saved fact is still there."""
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            payload = json.loads(handle.read())
        prior = payload.get("prior") or ""
        if prior:
            self.guard.charge(len(prior.encode("utf-8")))
            self.prior = prior
            self.guard.mark_prior()
        nodes = payload.get("nodes") or {}
        for key, raw in nodes.items():
            note = raw.get("note") or ""
            links = [str(item) for item in raw.get("links") or []]
            self.nodes[key] = Node(key, note, links)
            self.guard.charge(len((note + "".join(links)).encode("utf-8")))
            self.guard.noted = True

    def _undo(self, node: Node, added_note: str, added_links: list[str]) -> None:
        if added_note:
            if node.note == added_note:
                node.note = ""
            elif node.note.endswith(added_note):
                node.note = node.note[: -len(added_note)]
        for link in added_links:
            if link in node.links:
                node.links.remove(link)
        if not node.note and not node.links:
            self.nodes.pop(node.key, None)

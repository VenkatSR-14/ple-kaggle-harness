"""Agent loop. Calls the model, and asks the kit to read, write, and run commands."""

from __future__ import annotations

from pathlib import Path

import actions
import constants
import place
import prompt
import taskbridge as tb
from actions import Action
from guard import Guard, GuardError, Phase
from model import ModelClient, ModelError
from reader import IMAGE_SUFFIXES, Document, Reader
from scratch import Scratch


class ModelReply:
    """One reply from the model. FINISH means the answer file is already written."""

    def __init__(self, text: str) -> None:
        self.text = text.strip()

    @property
    def is_finished(self) -> bool:
        return self.text.startswith(constants.FINISH)

    @property
    def closing_note(self) -> str:
        if not self.is_finished:
            return ""
        return self.text[len(constants.FINISH) :].strip()


class Harness:
    """One task. Holds the kit session and stops only when the model says FINISH."""

    def __init__(
        self,
        session: tb.Session,
        scratch_path: str = constants.SCRATCH_PATH,
    ) -> None:
        self.session = session
        self.guard = Guard(session)
        self.scratch = Scratch(session, self.guard, scratch_path)
        self.read_paths: set[str] = set()
        self.opened_keys: set[str] = set()
        self.repeats = 0
        self.writing = False
        self.answer_at = ""

    async def run_command(
        self,
        command: str,
        timeout_sec: int = constants.DEFAULT_TIMEOUT_SEC,
    ) -> dict:
        """Run one shell command in box 2. The shell starts in session.workdir."""
        self.guard.allow_look()
        if self.guard.must_stop():
            raise GuardError("no time left for another command")
        timeout_sec = self.guard.command_timeout(timeout_sec)
        return await self.session.exec(command, timeout_sec=timeout_sec)

    async def read_bytes(self, path: str) -> bytes:
        """Read one file from box 2. One read returns at most 10 MB."""
        self.guard.allow_look()
        return await self.session.read_file(path)

    async def read_text(self, path: str) -> str:
        """Read one text file. A PDF or image is split and stored first."""
        if self._is_visual(path):
            document = await self.read_source(path)
            text = document.plain_text()
            return text or f"{path} is an image. Open its drawing key."
        data = await self.read_bytes(path)
        return data.decode("utf-8", errors="replace")

    async def read_source(self, path: str) -> Document:
        """Read a file, split text from drawings, and store both in the pad."""
        data = await self.read_bytes(path)
        document = Reader().read(path, data)
        self.scratch.store_document(document)
        return document

    def _is_visual(self, path: str) -> bool:
        suffix = Path(path).suffix.lower()
        return suffix == ".pdf" or suffix in IMAGE_SUFFIXES

    async def write_bytes(self, path: str, data: bytes, append: bool = False) -> int:
        """Write bytes into box 2. Returns the size. Missing folders are created."""
        return await self.session.write_file(path, data, append=append)

    async def write_text(self, path: str, text: str, append: bool = False) -> int:
        """Write text into box 2. A file past 10 MB is sent in parts."""
        return await self.session.write_file(path, text, append=append)

    async def call_http(
        self,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        timeout_sec: int = constants.DEFAULT_TIMEOUT_SEC,
    ) -> dict:
        """Send HTTP from inside box 2 to one of this task's local apps."""
        self.guard.allow_look()
        return await self.session.http(
            url,
            method=method,
            headers=headers,
            body=body,
            timeout_sec=timeout_sec,
        )

    async def open_app(self, url: str) -> tb.MCPClient:
        """Connect to a local app. Then call list_tools and call_tool on it."""
        self.guard.allow_look()
        client = tb.MCPClient(self.session, url)
        await client.initialize()
        return client

    async def report_tokens(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """Tell the kit how many tokens a model call used."""
        await self.session.usage(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
        )

    async def ask_model(
        self,
        user: str,
        image: bytes | None,
        allowed: tuple[str, ...],
    ) -> ModelReply:
        """Send one turn. Attach a page image when the opened key has one."""
        text, incoming, outgoing = await self.model.complete(
            prompt.system(),
            user,
            image,
            allowed,
        )
        await self.report_tokens(self.model.name, incoming, outgoing)
        return ModelReply(text)

    async def run(self) -> str:
        """Run the task. Return only after the model says FINISH."""
        self.model = ModelClient()
        workdir = self.session.workdir
        remaining = self.session.time_left()
        left = "no time limit" if remaining is None else f"{int(remaining)}s left"
        await self.session.log(f"started in {workdir}, {left}")

        state = _Turn(self.session.instruction)
        note = constants.DEFAULT_CLOSING_NOTE
        turns = 0
        while True:
            if self.guard.must_stop():
                break
            if self._local_cap(turns):
                note = "Stopped after the local turn cap."
                break
            user = prompt.turn(
                state.instruction,
                self.scratch.keys(),
                _clip(state.result),
                state.opened,
                state.guide,
                prompt.required(
                    self.guard.prior_done,
                    self.guard.answer_written,
                    state.last,
                    self.repeats,
                    self.writing,
                    self.answer_at,
                ),
            )
            try:
                reply = await self.ask_model(
                    user,
                    state.image,
                    prompt.allowed(
                        self.guard.prior_done,
                        self.guard.answer_written,
                        state.last,
                        self.repeats,
                        self.writing,
                    ),
                )
            except ModelError as exc:
                note = str(exc)
                break
            turns += 1
            closing = await self._apply(actions.parse_reply(reply.text), state)
            if closing is not None:
                note = closing
                break

        self.session.final_message = note
        return self.session.final_message

    def _local_cap(self, turns: int) -> bool:
        """The kit clock is the stop. A local run has no clock, so cap the turns."""
        if self.session.time_left() is not None:
            return False
        return turns >= constants.LOCAL_MAX_TURNS

    def _known_file(self, command: str) -> str:
        """A path already on the pad, when this command names it."""
        for path in self.read_paths:
            name = Path(path).name
            if path in command or (name and name in command):
                return path
        return ""

    def _dossier(self) -> str:
        """Every stored note. The model does not open these one by one."""
        blocks = []
        if self.scratch.pad.prior:
            blocks.append(f"prior\n{self.scratch.pad.prior}")
        for key, node in self.scratch.pad.nodes.items():
            links = ", ".join(node.links)
            blocks.append(f"{key}\n{node.note}\nlinks: {links}")
        return place.fit_notes(blocks)

    def _start_write(self, state: "_Turn", why: str) -> None:
        """Load the notes and name the file. The next turn writes the body."""
        self.writing = True
        self.answer_at = place.answer_path(
            self.session.instruction,
            self.session.workdir,
            "",
        )
        state.opened = self._dossier()
        state.guide = ""
        state.image = None
        state.last = ""
        folder = place.answer_folder(self.session.instruction, self.session.workdir)
        where = self.answer_at or folder
        state.result = f"{why} The file will be written to {where}."

    async def _cat(self, paths: list[str], state: "_Turn") -> bool:
        """Put whole files on the turn. False when each path was already read."""
        fresh = [path for path in paths if path and path not in self.read_paths]
        if not fresh:
            shown = paths[0] if paths else "that file"
            self._start_write(state, f"{shown} is already on the pad.")
            return False
        chunks = []
        for path in fresh:
            self.read_paths.add(path)
            document = await self.read_source(path)
            text = document.plain_text()
            if text:
                chunks.append(f"{path}\n{text}")
            else:
                chunks.append(
                    f"Stored {path}. Open its drawing key to see the image."
                )
        state.result = "\n\n".join(chunks)
        state.guide = prompt.guide_for(prompt.kind_for(fresh[0]))
        return True

    async def _apply(self, action: Action, state: "_Turn") -> str | None:
        """Run the action. Return the closing note when the task ends."""
        try:
            return await self._one(action, state)
        except GuardError as exc:
            return str(exc)

    async def _one(self, action: Action, state: "_Turn") -> str | None:
        name = action.name
        if name == "PRIOR":
            self.scratch.write_prior(action.body)
            state.result = "Stored prior."
        elif name == "COMMAND":
            command = action.body.strip()
            known = self._known_file(command)
            if known and not command.startswith("ls"):
                self._start_write(state, f"{known} is already on the pad.")
                return None
            paths = _cat_paths(command)
            if paths is not None:
                if not await self._cat(paths, state):
                    return None
            else:
                result = await self.run_command(command)
                output = result.get("output") or ""
                state.result = output or f"exit {result.get('exit_code')}"
                if command.startswith("ls"):
                    state.guide = prompt.guide_for("listing")
                else:
                    state.guide = ""
        elif name in ("CAT", "READ"):
            path = action.body.strip()
            if path.startswith("cat "):
                path = path[4:].strip()
            if not await self._cat([path], state):
                return None
        elif name == "FACT":
            key, note, links = action.fact()
            self.scratch.add_fact(key, note, links)
            state.result = f"Stored {key}."
            state.guide = ""
        elif name == "OPEN":
            key = action.body.strip()
            if key in self.opened_keys:
                self.repeats += 1
                state.result = (
                    f"{key} is already open. "
                    "Cat a file you have not read, or write the answer."
                )
                state.guide = ""
                state.last = ""
                return None
            try:
                record = self.scratch.open_key(key)
            except GuardError:
                state.result = "That key is not on the pad."
                state.guide = ""
                state.last = ""
                return None
            image_path = record.get("image_path")
            if not image_path:
                state.result = (
                    f"{key} is stored. It will be in the prompt "
                    "when the answer is written."
                )
                state.guide = ""
                state.last = ""
                return None
            self.opened_keys.add(key)
            links = ", ".join(record["links"])
            state.opened = f"{record['key']}\n{record['note']}\nlinks: {links}"
            state.result = f"Opened {record['key']}."
            state.image = Path(image_path).read_bytes()
            state.guide = prompt.guide_for("drawing")
        elif name == "ANSWER":
            if not self.writing:
                self._start_write(state, "The notes are loaded.")
                return None
            _given, text = action.answer()
            path = place.answer_path(
                self.session.instruction,
                self.session.workdir,
                _given,
            )
            if not path:
                folder = place.answer_folder(
                    self.session.instruction,
                    self.session.workdir,
                )
                state.result = f"Name the file. It will be written under {folder}."
                state.last = ""
                return None
            if not text.strip():
                state.result = "The answer was empty. Send the entire file."
                state.last = ""
                return None
            if self.guard.phase is not Phase.SCRATCH:
                self.scratch.write_scratch()
            await self.scratch.write_answer(path, text)
            self.answer_at = path
            state.result = f"Wrote {path}."
            state.image = None
        elif name == "FINISH":
            if not self.guard.answer_written:
                return "FINISH arrived before the answer file was written."
            return action.body or "Wrote the answer file."
        else:
            return "The reply was not one action."
        state.last = name
        if name != "OPEN":
            state.image = None
        return None


class _Turn:
    """What the next prompt includes, besides the key names."""

    def __init__(self, instruction: str) -> None:
        self.instruction = instruction
        self.result = ""
        self.opened = ""
        self.guide = ""
        self.image: bytes | None = None
        self.last = ""


def _clip(text: str) -> str:
    if len(text) <= constants.RESULT_CHARS:
        return text
    return text[: constants.RESULT_CHARS] + "\n[result cut here]"


def _cat_paths(command: str) -> list[str] | None:
    """Paths from a plain cat command. Flags and shell syntax are not cat."""
    text = command.strip()
    if text != "cat" and not text.startswith("cat "):
        return None
    if any(ch in text for ch in ";|&$`><"):
        return None
    parts = text.split()[1:]
    if not parts or any(part.startswith("-") for part in parts):
        return None
    return parts


async def solve(session: tb.Session) -> str:
    """Entry point serve.py hands to taskbridge."""
    return await Harness(session).run()

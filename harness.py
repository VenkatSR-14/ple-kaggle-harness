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
        self.memo_tries = 0
        self.pending_read = ""
        self.seen_files: list[str] = []
        self.files: list[str] = []
        self.file_index = 0
        self.indexed = False
        self.current_path = ""
        self.current_text = ""
        self.current_image: bytes | None = None
        self.retry_note = ""
        self.walk_cleared = False
        self.file_tries = 0
        self.hold_kind = ""
        self.hold_path = ""
        self.hold_text = ""
        self.hold_image: bytes | None = None
        self.calc_run = 0
        self.checked = False
        self.planned = False
        self.targets: list[tuple[str, str]] = []
        self.target_index = 0
        self.bundle = ""
        self.written: dict[str, bytes | str] = {}
        self.looks = 0
        self.reopens: dict[str, int] = {}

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
        mode: str = "",
    ) -> ModelReply:
        """Send one turn. Attach a page image when the opened key has one."""
        text, incoming, outgoing, cached = await self.model.complete(
            prompt.system(),
            user,
            image,
            allowed,
            mode=mode,
        )
        await self.report_tokens(
            self.model.name,
            incoming,
            outgoing,
            cache_read_tokens=cached,
        )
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
        sent: set[str] = set()
        while True:
            if self.guard.must_stop():
                break
            if self._local_cap(turns):
                note = "Stopped after the local turn cap."
                break
            await self._prepare_turn(state)
            user = self._turn_user(state)
            if user in sent:
                self.repeats += 1
                if self._on_file() and self.repeats >= 3:
                    await self._skip_file()
                    continue
                if self._memo_due():
                    await self._begin_memo(state)
                    continue
                if self.writing and not self._answer_done():
                    self.memo_tries += 1
                    if self.memo_tries >= 3:
                        note = "The memo turn repeated before a file was written."
                        break
                    self.retry_note = (
                        f"Answer attempt {self.memo_tries}. "
                        "Write the entire file as plain text."
                    )
                    continue
                self.retry_note = (
                    "Send the map update for this file. Do not list the folder."
                )
                await self._prepare_turn(state)
                user = self._turn_user(state)
                if user in sent:
                    if self._on_file():
                        await self._skip_file()
                        continue
                    note = "Stopped after the same turn repeated."
                    break
            sent.add(user)
            allowed = self._allowed()
            if allowed == ("ANSWER",):
                try:
                    note = await self._deliver(state)
                except (GuardError, tb.TaskError) as exc:
                    note = f"Stopped while writing the answer. {exc}"
                break
            try:
                reply = await self.ask_model(user, state.image, allowed)
            except ModelError as exc:
                if self.writing and not self._answer_done():
                    self.memo_tries += 1
                    if self.memo_tries >= 3:
                        note = str(exc)
                        break
                    self.retry_note = (
                        f"Answer attempt {self.memo_tries}. The last reply was empty. "
                        "Write the entire file as plain text."
                    )
                    continue
                if self._memo_due():
                    await self._begin_memo(state)
                    continue
                note = str(exc)
                break
            turns += 1
            if allowed == ("ANSWER",):
                parsed = actions.parse_answer(reply.text)
            else:
                parsed = actions.parse_reply(reply.text)
            if parsed.name not in allowed:
                self.repeats += 1
                if self._memo_due():
                    await self._begin_memo(state)
                    continue
                self.retry_note = (
                    f"{parsed.name or 'That reply'} is not the action for this turn."
                )
                continue
            self.retry_note = ""
            self.repeats = 0
            closing = await self._apply(parsed, state)
            if closing is not None:
                note = closing
                break

        self.session.final_message = note
        return self.session.final_message

    def _turn_user(self, state: "_Turn") -> str:
        """The prompt for this turn, including the one action it asks for."""
        if self.hold_text:
            ask = prompt.look_turn(
                self.hold_kind,
                self.hold_path,
                self.retry_note,
                self._calc_capped(),
            )
            shown = self.hold_text
        elif self._on_file():
            path = self.files[self.file_index]
            ask = prompt.map_turn(
                self.file_index + 1,
                len(self.files),
                path,
                self.retry_note,
            )
            shown = self.current_text
        else:
            ask = self._after_files(state)
            shown = _clip(state.result)
            if self._looks_spent() and not self.writing:
                ask = ask + (
                    "\nThe looks allowed after the pass are used. Do not open a"
                    " file or run a program. Store what remains as FACT or"
                    " EDIT, or reply ANSWER to write the files."
                )
            if self.retry_note:
                ask = ask + "\n" + self.retry_note
        return prompt.turn(
            state.instruction,
            self.scratch.prompt_view(),
            shown,
            state.opened,
            state.guide,
            ask,
        )

    def _after_files(self, state: "_Turn") -> str:
        """The action once every file has been shown once."""
        if not self.guard.prior_done:
            return prompt.required(False, False, "", 0, False, "")
        if self._answer_done():
            return prompt.required(True, True, state.last, self.repeats, False, "")
        if self.writing:
            return self._file_ask()
        if self.indexed:
            return prompt.done_turn()
        return prompt.required(True, False, state.last, self.repeats, False, "")

    def _allowed(self) -> tuple[str, ...]:
        """One action. A file can be opened again. The same look cannot repeat."""
        if not self.guard.prior_done:
            return ("PRIOR",)
        if self._answer_done():
            return ("FINISH",)
        if self.writing:
            return ("ANSWER",)
        if self.hold_kind == "calc" and not self._on_file():
            names = ("FACT", "EDIT", "MAP", "COMMAND", "CAT", "READ", "TREE", "ANSWER")
        elif self.hold_text or self._on_file():
            names = ("MAP", "CAT", "READ", "TREE", "COMMAND")
        elif self.indexed:
            names = ("FACT", "EDIT", "CAT", "READ", "TREE", "COMMAND", "ANSWER")
        else:
            return prompt.allowed(True, False, "", 0, False)
        if self._calc_capped():
            names = tuple(name for name in names if name != "COMMAND")
        if self._looks_spent():
            closed = ("COMMAND", "CAT", "READ", "TREE")
            names = tuple(name for name in names if name not in closed)
        return names

    def _looks_spent(self) -> bool:
        """The pass is over and the later looks have used their allowance."""
        return (
            self.indexed
            and not self._on_file()
            and self.looks >= constants.MAX_LOOKS_AFTER_PASS
        )

    def _answer_done(self) -> bool:
        """Every file the task asks for is written."""
        if not self.guard.answer_written:
            return False
        return self.target_index >= len(self.targets)

    def _file_ask(self) -> str:
        """The answer turn for the next file on the list."""
        if not self.targets:
            return prompt.solve_turn(self.answer_at)
        index = min(self.target_index, len(self.targets) - 1)
        path, holds = self.targets[index]
        others = [
            Path(other).name
            for at, (other, _h) in enumerate(self.targets)
            if at != index
        ]
        return prompt.solve_turn(path, index + 1, len(self.targets), holds, others)

    def _calc_capped(self) -> bool:
        """Several programs ran in a row and none of their numbers was stored."""
        return self.calc_run >= constants.MAX_CALC_RUN

    def _on_file(self) -> bool:
        """True while an input file is still waiting for its one turn."""
        return self.indexed and self.file_index < len(self.files)

    def _advance_file(self) -> None:
        """Drop the file that was just shown. It is not put in a later prompt."""
        self.file_index += 1
        self.current_path = ""
        self.current_text = ""
        self.current_image = None

    def _memo_due(self) -> bool:
        """The file pass is finished and the memo has not been started."""
        return (
            self.indexed
            and not self._on_file()
            and not self.writing
            and not self._answer_done()
        )

    async def _skip_file(self) -> None:
        """Leave a file whose turn did not change, and keep the pass moving."""
        skipped = self.files[self.file_index]
        self._advance_file()
        self.retry_note = ""
        self.repeats = 0
        await self.session.log(f"skipped {skipped}")

    async def _begin_memo(self, state: "_Turn") -> None:
        """Start the answer. A repeated look does not end the task."""
        calculation = self.hold_text if self.hold_kind == "calc" else ""
        self._clear_hold()
        self._start_write(state, "The file pass is done. Write the answer file.")
        if calculation.strip():
            state.opened = (
                f"{state.opened}\n\ncalculation\n{calculation.strip()}"
            )
        self.retry_note = ""
        self.repeats = 0
        self.memo_tries = 0
        await self.session.log("starting the answer")

    async def _plan_files(self, state: "_Turn") -> None:
        """One turn names the files to write. A guess is used only as a fallback."""
        if self.planned:
            return
        self.planned = True
        workdir = self.session.workdir
        guess = place.default_target(self.session.instruction, workdir)
        listing = "Indexed files\n" + "\n".join(self.files)
        user = prompt.turn(
            state.instruction,
            self.scratch.prompt_view(),
            listing,
            state.opened,
            "",
            prompt.plan_turn(workdir, guess),
        )
        files: list[tuple[str, str]] = []
        bundle = ""
        try:
            reply = await self.ask_model(user, None, ("ANSWER",))
            _path, text = actions.parse_answer(reply.text).answer()
            files, bundle = place.parse_plan(text, workdir)
        except ModelError as exc:
            await self.session.log(f"file plan skipped: {exc}")
        if not files:
            files = [(guess, "")]
        self.targets = files
        self.bundle = bundle
        self.target_index = 0
        self.answer_at = files[0][0]
        names = ", ".join(path for path, _holds in files)
        await self.session.log(
            f"files to write: {names}" + (f"; bundle {bundle}" if bundle else "")
        )

    async def _add_checks(self, state: "_Turn") -> None:
        """One turn tests the notes. Its findings join them for the answer."""
        self.checked = True
        listing = "Indexed files\n" + "\n".join(self.files)
        user = prompt.turn(
            state.instruction,
            self.scratch.prompt_view(),
            listing,
            state.opened,
            "",
            prompt.check_turn(),
        )
        try:
            reply = await self.ask_model(user, None, ("ANSWER",), "think")
        except ModelError as exc:
            await self.session.log(f"checks skipped: {exc}")
            return
        _path, text = actions.parse_answer(reply.text).answer()
        text = text.strip()
        if not text:
            await self.session.log("checks skipped: empty reply")
            return
        state.opened = f"{state.opened}\n\nchecks before writing\n{text}"
        await self.session.log(f"checks before writing, {len(text)} chars\n{text}")

    # ---- delivery: plan, check, solve, write, test, fix -------------------

    async def _deliver(self, state: "_Turn") -> str:
        """Write every file the task asks for, then test them and fix defects.

        The loop hands over here once. Each step has its own turn, so the
        thinking is stored before a file is written, and a written file is
        tested while there is still time to correct it.
        """
        await self._plan_files(state)
        if not self.checked:
            await self._add_checks(state)
        if not self._short_of_time():
            await self._add_design(state)
        for index in range(len(self.targets)):
            if self.guard.must_stop() and self.guard.answer_written:
                await self.session.log("no time left for the remaining files")
                break
            await self._write_one(state, index)
        await self._write_bundle()
        if not self.written:
            return "No answer file could be written."
        await self._verify(state)
        names = ", ".join(self.written)
        return f"Wrote {names}." + (f" Bundle {self.bundle}." if self.bundle else "")

    def _short_of_time(self) -> bool:
        """True when the clock leaves room only for writing the files."""
        left = self.session.time_left()
        if left is None:
            return False
        return left <= constants.RESERVE_SEC + constants.MODEL_CALL_TIMEOUT_SEC

    async def _plain_turn(
        self,
        state: "_Turn",
        shown: str,
        ask: str,
        mode: str,
    ) -> str:
        """One plain-text turn with the notes loaded. Empty when the call fails."""
        user = prompt.turn(
            state.instruction,
            self.scratch.prompt_view(),
            _clip(shown),
            state.opened,
            "",
            ask,
        )
        try:
            reply = await self.ask_model(user, None, ("ANSWER",), mode)
        except ModelError as exc:
            await self.session.log(f"turn failed: {exc}")
            return ""
        _path, text = actions.parse_answer(reply.text).answer()
        return text.strip()

    async def _add_design(self, state: "_Turn") -> None:
        """One turn works the solution out. The writing turns copy from it."""
        listing = "Indexed files\n" + "\n".join(self.files)
        text = await self._plain_turn(
            state, listing, prompt.design_turn(self.targets), "think"
        )
        if not text:
            await self.session.log("worked solution skipped")
            return
        state.opened = f"{state.opened}\n\nworked solution\n{text}"
        await self.session.log(f"worked solution, {len(text)} chars\n{text}")

    async def _write_one(
        self,
        state: "_Turn",
        index: int,
        defects: str = "",
    ) -> bool:
        """Write one file: typed text, or a program that builds it."""
        path, holds = self.targets[index]
        others = [
            Path(other).name
            for at, (other, _h) in enumerate(self.targets)
            if at != index
        ]
        suffix = Path(path).suffix.lower()
        prose = suffix in ("", ".txt", ".md", ".docx", ".pdf", ".rtf", ".html")
        shown = "The notes are loaded."
        note = ""
        if defects:
            shown = (
                f"The file {path} as it is now\n"
                f"{await self._file_text(path)}"
            )
            note = (
                "This file was written and then tested. Write the whole file"
                " again with these defects corrected, and keep every part"
                f" that was right:\n{defects}"
            )
        best = ""
        program_ok = True
        for attempt in range(1, constants.MAX_WRITE_TRIES + 1):
            if attempt > 1 and self.guard.must_stop():
                break
            ask = prompt.solve_turn(
                path, index + 1, len(self.targets), holds, others, note, program_ok
            )
            text = await self._plain_turn(state, shown, ask, "write")
            if not text:
                note = f"Attempt {attempt} came back empty. Send the whole file."
                continue
            code = _program(text)
            if code is not None:
                if not program_ok:
                    note = "Programs are not available now. Send the file itself."
                    continue
                error = await self._build(path, code, index)
                if not error:
                    await self.session.log(
                        f"built {path} with a program, {len(code)} chars"
                    )
                    return True
                await self.session.log(f"program for {path} failed: {error[:300]}")
                shown = f"Output of the program for {path}\n{error}"
                note = (
                    f"Attempt {attempt}: the program did not produce {path}."
                    " Its output is in Last result. Correct the program, or"
                    " send the file itself when it can be typed."
                )
                if "No module named" in error or "not found" in error:
                    note += " Use only what is installed."
                continue
            if suffix in prompt.untyped():
                note = (
                    f"A {suffix} file cannot be typed. Reply with a first line"
                    " PROGRAM and then the Python program that writes it."
                )
                continue
            best = text if len(text) > len(best) else best
            if (
                prose
                and len(text) < constants.MIN_ANSWER_CHARS
                and attempt < constants.MAX_WRITE_TRIES
            ):
                note = (
                    f"Attempt {attempt} was only {len(text)} characters."
                    " Write the complete document, not a title."
                )
                await self.session.log(f"answer too short, {len(text)} chars")
                continue
            await self._save_text(path, text)
            return True
        if best:
            await self._save_text(path, best)
            return True
        await self.session.log(f"could not write {path}")
        return False

    async def _save_text(self, path: str, text: str) -> None:
        """Save a typed file in the format its name calls for."""
        if self.guard.phase is Phase.ASSIMILATE:
            self.scratch.write_scratch()
        self.written[path] = await self.scratch.write_answer(path, text)
        self.answer_at = path
        await self.session.log(f"answer text {len(text)} chars for {path}")

    async def _build(self, path: str, code: str, index: int) -> str:
        """Run a program that writes `path`. Empty means the file is there."""
        script = f"/tmp/harness_build_{index}.py"
        try:
            await self.session.write_file(script, code)
            folder = str(Path(path).parent)
            result = await self.run_command(
                f"mkdir -p {_quote(folder)} && python3 {script}",
                constants.BUILD_TIMEOUT_SEC,
            )
            output = _clip(str(result.get("output") or ""))
            if result.get("exit_code") not in (0, None):
                return output or f"exit {result.get('exit_code')}"
            probe = await self.run_command(
                f"test -s {_quote(path)} && echo present || echo absent"
            )
            if "present" not in str(probe.get("output") or ""):
                return (
                    f"{output}\nThe program ended without an error but"
                    f" {path} is missing or empty."
                )
            data = await self.session.read_file(path)
        except (tb.TaskError, GuardError) as exc:
            return f"The program could not be run. {exc}"
        if self.guard.phase is Phase.ASSIMILATE:
            self.scratch.write_scratch()
        self.guard.mark_answer()
        self.written[path] = data
        self.answer_at = path
        return ""

    async def _write_bundle(self) -> None:
        """Zip the written files when the task asks for one archive."""
        if not self.bundle or not self.written:
            return
        members = {
            place.member_name(self.bundle, name): data
            for name, data in self.written.items()
        }
        try:
            await self.session.write_file(self.bundle, place.zip_bytes(members))
        except tb.TaskError as exc:
            await self.session.log(f"bundle not written: {exc}")
            return
        await self.session.log(f"bundle {self.bundle} with {len(members)} file(s)")

    async def _file_text(self, path: str) -> str:
        """A written file as text, for the turn that tests or corrects it."""
        data = self.written.get(path)
        if data is None:
            return "(not written)"
        if isinstance(data, str):
            text = data
        else:
            try:
                text = Reader().read(path, data).plain_text().strip()
            except Exception:  # A file the reader cannot parse is still shown.
                text = ""
            if not text:
                text = data.decode("utf-8", errors="replace")
        if len(text) > constants.VERIFY_FILE_CHARS:
            half = constants.VERIFY_FILE_CHARS // 2
            text = (
                text[:half]
                + f"\n[{len(text) - 2 * half} characters not shown]\n"
                + text[-half:]
            )
        return text

    async def _verify(self, state: "_Turn") -> None:
        """Test the written files against the task. Rewrite a file with a defect."""
        runs_left = constants.MAX_VERIFY_RUNS
        for round_no in range(1, constants.MAX_FIX_ROUNDS + 1):
            output = ""
            fixes: dict[str, list[str]] = {}
            while True:
                if self._short_of_time():
                    await self.session.log("no time left to test the files")
                    return
                blocks = []
                for path in self.written:
                    blocks.append(f"{path}\n{await self._file_text(path)}")
                shown = "\n\n".join(blocks)
                if output:
                    shown = f"Output of the last test\n{output}\n\n{shown}"
                text = await self._plain_turn(
                    state, shown, prompt.verify_turn(runs_left, round_no), "think"
                )
                if not text:
                    return
                command, fixes = _verdict(text, list(self.written))
                if command and runs_left > 0:
                    runs_left -= 1
                    try:
                        result = await self.run_command(command)
                        output = str(result.get("output") or "") or (
                            f"exit {result.get('exit_code')}"
                        )
                    except (tb.TaskError, GuardError) as exc:
                        output = f"The command could not be run. {exc}"
                    output = f"$ {command}\n{_clip(output)}"
                    await self.session.log(f"test run: {command[:200]}")
                    continue
                break
            if not fixes:
                await self.session.log(f"files tested, round {round_no}: pass")
                return
            await self.session.log(
                f"files tested, round {round_no}: "
                + "; ".join(f"{p}: {len(d)} defect(s)" for p, d in fixes.items())
            )
            paths = [path for path, _holds in self.targets]
            for path, defects in fixes.items():
                if self._short_of_time():
                    break
                if path not in paths:
                    continue
                before = self.written.get(path)
                done = await self._write_one(
                    state, paths.index(path), "\n".join(defects)
                )
                if not done and before is not None:
                    # A failed correction leaves the first file in place.
                    self.written[path] = before
                    await self.session.write_file(path, before)
            await self._write_bundle()

    def _finish_look(self) -> None:
        """A map update ends the look. The pass moves on only for its own file."""
        other = self.hold_kind == "file" and self.hold_path != self.current_path
        tree = self.hold_kind == "tree"
        self.calc_run = 0
        self._clear_hold()
        if self._on_file() and not other and not tree:
            self._advance_file()

    def _clear_hold(self) -> None:
        """Drop the tree list or the file that was opened on purpose."""
        self.hold_kind = ""
        self.hold_path = ""
        self.hold_text = ""
        self.hold_image = None

    def _hold_tree(self, state: "_Turn") -> None:
        """Show the indexed paths. This does not walk the disk again."""
        lines = [f"{index}. {path}" for index, path in enumerate(self.files, 1)]
        self.hold_kind = "tree"
        self.hold_path = ""
        self.hold_text = "Indexed files\n" + "\n".join(lines)
        self.hold_image = None
        state.result = self.hold_text
        state.image = None
        state.guide = ""

    async def _open_file(self, path: str, state: "_Turn") -> bool:
        """Read one file. The same path stays closed until the map changes."""
        full = self._abs_path(path)
        if self.indexed and not self._on_file():
            seen = self.reopens.get(full, 0)
            if seen >= constants.MAX_REOPENS:
                state.result = (
                    f"{path} has been opened {seen} times since the pass. "
                    "Its facts are on the mind map. Use them, or write the answer."
                )
                state.last = ""
                return False
            self.reopens[full] = seen + 1
            self.looks += 1
        if self.hold_kind == "file" and self.hold_path == full:
            state.result = (
                "That file is already open. Update the map, or CAT a different path."
            )
            state.last = ""
            return False
        text, image = await self._load_file(full)
        self.hold_kind = "file"
        self.hold_path = full
        self.hold_text = text
        self.hold_image = image
        state.result = text
        state.image = image
        state.guide = prompt.guide_for("step")
        state.last = "CAT"
        return True

    async def _prepare_turn(self, state: "_Turn") -> None:
        """Put the next unread file into this turn. A held look stays up."""
        if self.hold_text:
            state.result = self.hold_text
            state.image = self.hold_image
            state.guide = (
                prompt.guide_for("step") if self.hold_kind == "file" else ""
            )
            state.opened = ""
            return
        if not self._on_file():
            state.image = None
            if self.indexed and not self.walk_cleared:
                state.result = "Every input file has been read once."
                state.guide = ""
                self.current_path = ""
                self.current_text = ""
                self.current_image = None
                self.walk_cleared = True
            elif self.indexed:
                state.guide = ""
            return
        path = self.files[self.file_index]
        if self.current_path != path:
            text, image = await self._load_file(path)
            self.current_path = path
            self.current_text = text
            self.current_image = image
            self.file_tries = 0
            self.read_paths.add(path)
            await self.session.log(
                f"file {self.file_index + 1}/{len(self.files)} {path}"
            )
        state.result = self.current_text
        state.guide = prompt.guide_for("step")
        state.image = self.current_image
        state.opened = ""

    async def _index_files(self) -> None:
        """One directory walk. The model does not list the tree."""
        if self.indexed:
            return
        result = await self.run_command("find . -type f -not -path '*/.*' | sort")
        self._note_files(result.get("output") or "")
        self.files = _task_order(self.seen_files)
        self.indexed = True
        self.file_index = 0
        await self.session.log(f"indexed {len(self.files)} files once")

    async def _load_file(self, path: str) -> tuple[str, bytes | None]:
        """Text of one file. A PDF, Word file, or workbook is read here."""
        try:
            data = await self.read_bytes(path)
        except tb.TaskError as exc:
            return f"{path}\nCould not read this file. {exc}", None
        document = Reader().read(path, data)
        text = document.plain_text().strip()
        if text:
            if len(text) > constants.FILE_CHARS:
                text = text[: constants.FILE_CHARS] + "\n[this file is cut here]"
            return f"{path}\n{text}", None
        image = None
        for page in document.pages:
            if page.image_png:
                image = page.image_png
                break
        note = "No text layer. The image is attached." if image else "No text layer."
        return f"{path}\n{note}", image

    def _note_error(self, key: str, note: str) -> str:
        """Reject a note that is a file list or longer than a task fact."""
        if not key:
            return "each item needs a key"
        if not note:
            return f"{key or 'a fact'} needs the fact the task uses"
        lines = [line.strip() for line in note.splitlines() if line.strip()]
        paths = [
            line
            for line in lines
            if line.startswith(("/", "./")) or line.count("/") >= 2
        ]
        if len(paths) >= 3:
            return f"{key} lists files. Store the fact the task needs."
        if len(note) > constants.KEY_NOTE_CHARS:
            return (
                f"{key} is too long. Keep the number, unit, name, date, or criterion."
            )
        return ""

    def _reads_needed(self) -> int:
        """How many source files to read before the answer can be written."""
        if not self.seen_files:
            return 1
        return min(3, len(self.seen_files))

    def _abs_path(self, path: str) -> str:
        """One absolute path inside the project. A repeated project folder is removed."""
        root = self.session.workdir.rstrip("/") or "/"
        tail = root.lstrip("/")
        text = path.strip().strip("`\"'")
        if text.startswith("./"):
            text = text[2:]
        if tail and (text == tail or text.startswith(tail + "/")):
            text = "/" + text
        doubled = root + "/" + tail
        while tail and (text == doubled or text.startswith(doubled + "/")):
            text = root + text[len(doubled):]
        if not text.startswith("/"):
            text = root + "/" + text.lstrip("/")
        return text

    def _note_files(self, output: str) -> None:
        """Remember file paths printed by a listing."""
        for line in output.splitlines():
            name = line.strip()
            if not name or name.endswith("/") or name in (".", ".."):
                continue
            full = self._abs_path(name)
            if full not in self.seen_files:
                self.seen_files.append(full)

    def _unread_file(self) -> str:
        """One listed file that is not on the pad yet."""
        def rank(path: str) -> tuple[int, str]:
            low = path.lower()
            keys = (
                "validation",
                "correspondence",
                "qa",
                "reports",
                "geometry",
                "standards",
            )
            for index, key in enumerate(keys):
                if key in low:
                    return index, path
            return len(keys), path

        unread = [path for path in self.seen_files if path not in self.read_paths]
        unread.sort(key=rank)
        return unread[0] if unread else ""

    def _ask_for_file(self, state: "_Turn", fallback: str = "") -> None:
        """Point the next turn at an unread file instead of repeating itself."""
        nxt = self._unread_file()
        if nxt and len(self.read_paths) < self._reads_needed():
            self.pending_read = nxt
            state.result = f"CAT this file before writing the answer.\n{nxt}"
        else:
            self.pending_read = ""
            state.result = fallback or (
                "That action changed nothing. Choose a different action."
            )
        state.last = ""

    def _map_error(
        self,
        adds: list[tuple[str, str, list[str]]],
        edits: list[tuple[str, str, list[str]]],
    ) -> str:
        """Why this map update is refused. Empty means it can be stored."""
        if len(adds) > constants.MAX_MAP_ITEMS or len(edits) > constants.MAX_MAP_ITEMS:
            return (
                f"Keep this file to {constants.MAX_MAP_ITEMS} new facts "
                f"and {constants.MAX_MAP_ITEMS} edits."
            )
        for key, note, _links in edits:
            error = self._note_error(key, note)
            if error:
                return error
            if key not in self.scratch.pad.nodes:
                return f"{key} is not on the mind map. Add it, or edit a key that is."
        for key, note, _links in adds:
            error = self._note_error(key, note)
            if error:
                return error
        return ""

    def _store_map(
        self,
        adds: list[tuple[str, str, list[str]]],
        edits: list[tuple[str, str, list[str]]],
    ) -> None:
        """Apply edits, then adds. A repeated key is rewritten, not copied."""
        for key, note, links in edits:
            self.scratch.edit_fact(key, note, links)
        for key, note, links in adds:
            if key in self.scratch.pad.nodes:
                self.scratch.edit_fact(key, note, links)
            else:
                self.scratch.add_fact(key, note, links)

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
        """The mind map, then every stored note."""
        blocks = [self.scratch.mind_map()]
        if self.scratch.pad.prior:
            blocks.append(f"prior\n{self.scratch.pad.prior}")
        for key, node in self.scratch.pad.nodes.items():
            links = ", ".join(node.links)
            blocks.append(f"{key}\n{node.note}\nlinks: {links}")
        return place.fit_notes(blocks)

    def _start_write(self, state: "_Turn", why: str) -> None:
        """Load the notes and name the file. The next turn writes the body."""
        self.writing = True
        state.opened = self._dossier()
        state.guide = ""
        state.image = None
        state.last = ""
        state.result = f"{why} The notes are loaded."

    async def _cat(self, paths: list[str], state: "_Turn") -> bool:
        """Put whole files on the turn. False when each path was already read."""
        fresh = []
        for path in paths:
            full = self._abs_path(path)
            if full and full not in self.read_paths and full not in fresh:
                fresh.append(full)
        if not fresh:
            shown = paths[0] if paths else "that file"
            self._start_write(state, f"{shown} is already on the pad.")
            return False
        chunks = []
        for path in fresh:
            try:
                document = await self.read_source(path)
            except tb.TaskError as exc:
                self.seen_files = [item for item in self.seen_files if item != path]
                if self.pending_read == path:
                    self.pending_read = ""
                nxt = self._unread_file()
                state.result = f"Could not read {path}. {exc}"
                if nxt:
                    self.pending_read = nxt
                    state.result = f"Could not read {path}. CAT {nxt}."
                state.last = ""
                state.guide = ""
                return True
            self.read_paths.add(path)
            text = document.plain_text()
            if text:
                chunks.append(f"{path}\n{text}")
            else:
                chunks.append(
                    f"Stored {path}. Open its drawing key to see the image."
                )
        state.result = "\n\n".join(chunks)
        state.guide = prompt.guide_for(prompt.kind_for(fresh[0]))
        if self.pending_read in self.read_paths:
            self.pending_read = ""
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
            await self._index_files()
            state.result = (
                f"Stored prior. {len(self.files)} files will be read once, in order."
            )
        elif name == "MAP":
            error = self._map_error(action.adds, action.edits)
            if error:
                self.file_tries += 1
                path = self.current_path
                if self.file_tries >= 3:
                    self._advance_file()
                    self.retry_note = ""
                    await self.session.log(f"skipped {path}")
                    state.result = (
                        f"Left {path}. Three updates were not task facts."
                    )
                    state.last = "MAP"
                    return None
                self.retry_note = error
                state.result = error
                state.last = ""
                return None
            path = self.hold_path or self.current_path or (
                self.files[self.file_index] if self._on_file() else ""
            )
            self._store_map(action.adds, action.edits)
            self.scratch.write_scratch()
            self._finish_look()
            state.result = f"Mind map updated from {path}."
            state.guide = ""
            state.image = None
        elif name == "TREE":
            if self.hold_kind == "tree":
                state.result = (
                    "The file list is already on this turn. "
                    "CAT one path, or update the map."
                )
                state.last = ""
                return None
            self._hold_tree(state)
            state.last = "TREE"
            return None
        elif name == "COMMAND":
            command = action.body.strip()
            if _lists_files(command):
                if self.hold_kind == "tree":
                    state.result = (
                        "The file list is already on this turn. "
                        "CAT one path, or update the map."
                    )
                    state.last = ""
                    return None
                self._hold_tree(state)
                state.last = "TREE"
                return None
            known = self._known_file(command)
            if known and not self.indexed and not command.startswith("ls"):
                self._start_write(state, f"{known} is already on the pad.")
                return None
            paths = _cat_paths(command)
            if paths is not None:
                if not await self._open_file(paths[0], state):
                    return None
                return None
            else:
                result = await self.run_command(command)
                output = result.get("output") or ""
                text = output or f"exit {result.get('exit_code')}"
                self.calc_run += 1
                if self.indexed and not self._on_file():
                    self.looks += 1
                self.hold_kind = "calc"
                self.hold_path = ""
                self.hold_text = text
                self.hold_image = None
                state.result = text
                state.guide = ""
                state.image = None
                state.last = "COMMAND"
                return None
        elif name in ("CAT", "READ"):
            path = action.body.strip()
            if path.startswith("cat "):
                path = path[4:].strip()
            await self._open_file(path, state)
            return None
        elif name == "EDIT":
            key, note, links = action.fact()
            error = self._note_error(key, note)
            if error:
                state.result = error
                state.last = ""
                return None
            if key not in self.scratch.pad.nodes:
                state.result = f"{key} is not on the mind map."
                state.last = ""
                return None
            self.scratch.edit_fact(key, note, links)
            self.scratch.write_scratch()
            self._finish_look()
            state.result = f"Edited {key}. Graph saved."
            state.guide = ""
        elif name == "FACT":
            key, note, links = action.fact()
            error = self._note_error(key, note)
            if error:
                state.result = error
                state.last = ""
                return None
            if key in self.scratch.pad.nodes:
                self.scratch.edit_fact(key, note, links)
                state.result = f"Edited {key}. Graph saved."
            else:
                self.scratch.add_fact(key, note, links)
                state.result = f"Stored {key}. Graph saved."
            self.scratch.write_scratch()
            self._finish_look()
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
            if self._on_file():
                self.writing = False
                state.result = "Finish the file pass before the answer."
                state.last = ""
                return None
            if not self.writing:
                self._start_write(state, "The notes are loaded.")
                return None
            _given, text = action.answer()
            if not self.targets:
                self.targets = [
                    (place.default_target(self.session.instruction, self.session.workdir), "")
                ]
                self.target_index = 0
            index = min(self.target_index, len(self.targets) - 1)
            path = self.targets[index][0]
            if not text.strip():
                state.result = "The answer was empty. Send the entire file."
                state.last = ""
                return None
            prose = Path(path).suffix.lower() in ("", ".txt", ".md", ".docx", ".pdf")
            thin = prose and len(text.strip()) < constants.MIN_ANSWER_CHARS
            if thin and self.memo_tries < 2:
                self.memo_tries += 1
                self.retry_note = (
                    f"Attempt {self.memo_tries} was only {len(text.strip())} "
                    "characters. Write the complete document, not a title."
                )
                await self.session.log(f"answer too short, {len(text.strip())} chars")
                state.last = ""
                return None
            await self.session.log(f"answer text {len(text)} chars for {path}")
            if self.guard.phase is Phase.ASSIMILATE:
                self.scratch.write_scratch()
            self.written[path] = await self.scratch.write_answer(path, text)
            self.answer_at = path
            self.target_index = index + 1
            self.memo_tries = 0
            self.retry_note = ""
            left = len(self.targets) - self.target_index
            state.result = f"Wrote {path}." + (f" {left} file(s) left." if left else "")
            if not left and self.bundle:
                members = {
                    place.member_name(self.bundle, name): data
                    for name, data in self.written.items()
                }
                await self.session.write_file(self.bundle, place.zip_bytes(members))
                await self.session.log(
                    f"bundle {self.bundle} with {len(members)} file(s)"
                )
                state.result += f" Wrote {self.bundle}."
            state.image = None
        elif name == "FINISH":
            if not self.guard.answer_written:
                return "FINISH arrived before the answer file was written."
            return action.body or "Wrote the answer file."
        else:
            return "The reply was not one action."
        state.last = name
        if name not in ("OPEN", "CAT", "READ"):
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


def _task_order(paths: list[str]) -> list[str]:
    """Each file once. Material the task is likely to use comes first."""

    def rank(path: str) -> tuple[int, str]:
        low = path.lower()
        keys = (
            "validation",
            "correspondence",
            "qa",
            "reports",
            "standards",
            "geometry",
        )
        for index, key in enumerate(keys):
            if key in low:
                return index, path
        return len(keys), path

    return sorted(paths, key=rank)


def _lists_files(command: str) -> bool:
    """True when a command would walk the tree again."""
    text = command.strip()
    if not text:
        return False
    head = text.split()[0]
    if head in {"find", "ls", "tree", "du"}:
        return True
    lowered = text.lower()
    return any(token in lowered for token in ("os.walk", "listdir", "glob.glob"))


def _program(text: str) -> str | None:
    """The Python program in a reply that starts with PROGRAM, else None."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    head = lines[0].strip().strip("*#`: ").upper()
    if head != "PROGRAM":
        return None
    body = "\n".join(lines[1:]).strip()
    if body.startswith("```"):
        inner = body.splitlines()[1:]
        for at in range(len(inner) - 1, -1, -1):
            if inner[at].strip().startswith("```"):
                inner = inner[:at]
                break
        body = "\n".join(inner)
    return body.strip() + "\n" if body.strip() else None


def _verdict(text: str, written: list[str]) -> tuple[str, dict[str, list[str]]]:
    """A test command, or the defects by file. Both empty means the files pass."""
    command = ""
    fixes: dict[str, list[str]] = {}
    names = {Path(path).name: path for path in written}
    for raw in text.splitlines():
        line = raw.strip().lstrip("-*• ").strip()
        head = line.split(":", 1)[0].strip().strip("*`").upper()
        if head == "RUN" and ":" in line and not command:
            command = line.split(":", 1)[1].strip().strip("`")
        elif head == "FIX" and ":" in line:
            rest = line.split(":", 1)[1].strip()
            given, _bar, what = rest.partition("|")
            given = given.strip().strip("`\"'")
            path = given if given in written else names.get(Path(given).name, "")
            if not path and len(written) == 1:
                path = written[0]
                what = what or rest
            if path and (what.strip() or given):
                fixes.setdefault(path, []).append(what.strip() or rest)
    if fixes:
        command = ""
    return command, fixes


def _quote(text: str) -> str:
    """One shell word."""
    return "'" + text.replace("'", "'\\''") + "'"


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

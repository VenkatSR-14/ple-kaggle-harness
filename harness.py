"""Agent loop. Calls the model, and asks the kit to read, write, and run commands in the project box."""

from __future__ import annotations

import constants
import taskbridge as tb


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

    def __init__(self, session: tb.Session) -> None:
        self.session = session

    async def run_command(self, command: str, timeout_sec: int = constants.DEFAULT_TIMEOUT_SEC) -> dict:
        """Run one shell command in box 2. The shell starts in session.workdir."""
        return await self.session.exec(command, timeout_sec=timeout_sec)

    async def read_bytes(self, path: str) -> bytes:
        """Read one file from box 2. One read returns at most 10 MB."""
        return await self.session.read_file(path)

    async def read_text(self, path: str) -> str:
        """Read one text file from box 2."""
        data = await self.read_bytes(path)
        return data.decode("utf-8", errors="replace")

    async def write_bytes(self, path: str, data: bytes, append: bool = False) -> int:
        """Write bytes into box 2. Returns the file size. Missing folders are created."""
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
        return await self.session.http(
            url,
            method=method,
            headers=headers,
            body=body,
            timeout_sec=timeout_sec,
        )

    async def open_app(self, url: str) -> tb.MCPClient:
        """Connect to a local app and finish its handshake. Then call list_tools and call_tool."""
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

    async def ask_model(self) -> ModelReply:
        """One model reply. The real call replaces this."""
        raise NotImplementedError("ask_model is the next piece")

    async def run(self) -> str:
        """Run the task. Return only after the model says FINISH."""
        workdir = self.session.workdir
        remaining = self.session.time_left()
        left = "no time limit" if remaining is None else f"{int(remaining)}s left"
        await self.session.log(f"started in {workdir}, {left}")

        note = constants.DEFAULT_CLOSING_NOTE
        while True:
            reply = await self.ask_model()
            if reply.is_finished:
                note = reply.closing_note or note
                break
            # Not finished. Run the tool the model asked for:
            # read_text, write_text, run_command, or open_app.
            # After a model call, report_tokens.
            # Then loop again. Do not return here.

        self.session.final_message = note
        return self.session.final_message


async def solve(session: tb.Session) -> str:
    """Entry point serve.py hands to taskbridge."""
    return await Harness(session).run()

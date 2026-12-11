"""Stops for one task: time, scratch size, and the order of the work."""

from __future__ import annotations

from enum import Enum

import constants
import taskbridge as tb


class Phase(Enum):
    ASSIMILATE = "assimilate"
    SCRATCH = "scratch"
    PRODUCE = "produce"


class GuardError(Exception):
    """Raised when a step would break a stop or skip a phase."""


class Guard:
    """Clock and phase for one task.

    The model writes what it knows first, then reads the project into the pad.
    The answer file in box 2 is allowed only after that pad is saved.
    """

    def __init__(self, session: tb.Session) -> None:
        self.session = session
        self.phase = Phase.ASSIMILATE
        self.answer_written = False
        self.prior_done = False
        self.looked = False
        self.noted = False
        self.scratch_bytes = 0

    def must_stop(self) -> bool:
        """True when only the reserve remains, so no new model turn starts."""
        left = self.session.time_left()
        return left is not None and left <= constants.RESERVE_SEC

    def command_timeout(self, requested: int) -> int:
        """Clamp a shell timeout to the kit cap and the time still reserved."""
        cap = min(requested, constants.KIT_EXEC_TIMEOUT_SEC)
        left = self.session.time_left()
        if left is None:
            return max(1, cap)
        room = int(left) - constants.RESERVE_SEC
        return max(1, min(cap, room))

    def allow_prior(self) -> None:
        """What the model knows is written before any look at the problem."""
        if self.looked or self.noted:
            raise GuardError("prior stays what you knew before the problem notes")

    def mark_prior(self) -> None:
        self.prior_done = True

    def allow_look(self) -> None:
        """A file, command, or app is a look at the problem."""
        if not self.prior_done:
            raise GuardError("write what you know before reading the problem")
        self.looked = True

    def allow_fact(self) -> None:
        """A problem note is stored after prior, and not after the answer file."""
        if not self.prior_done:
            raise GuardError(
                "write what you know before taking notes on the problem"
            )
        if self.answer_written:
            raise GuardError("the answer file is already written")

    def mark_noted(self) -> None:
        self.noted = True

    def charge(self, extra: int) -> None:
        """Count new bytes. A full pad refuses the new note. Old notes stay whole."""
        if extra < 0:
            raise GuardError("a note would shrink the pad")
        if extra == 0:
            return
        if self.scratch_bytes + extra > constants.SCRATCH_MAX_BYTES:
            raise GuardError(
                f"scratch pad would pass {constants.SCRATCH_MAX_BYTES} bytes"
            )
        self.scratch_bytes += extra

    def release(self, amount: int) -> None:
        """Return bytes when an edit replaces a note with a shorter one."""
        if amount < 0:
            raise GuardError("a release cannot be negative")
        self.scratch_bytes = max(0, self.scratch_bytes - amount)

    def mark_scratch(self) -> None:
        """The pad is on disk in box 1. The answer file may be written next."""
        self.phase = Phase.SCRATCH

    def allow_answer(self) -> None:
        """The answer file is allowed only after the scratch pad exists."""
        if self.phase is not Phase.SCRATCH:
            raise GuardError("write the scratch pad before the answer file")

    def mark_answer(self) -> None:
        """The answer file is in box 2. FINISH is allowed after this."""
        self.phase = Phase.PRODUCE
        self.answer_written = True

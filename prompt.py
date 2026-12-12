"""Text sent to the model on each turn."""

from __future__ import annotations

from pathlib import Path

_SYSTEM = """\
You are the engineer for one task. The project stays in its folder.
You never receive every file at once. The harness reads each input
file on its own turn. The file list is kept. TREE shows that list
whenever you ask. CAT reads one file whenever you need to look
again. The same list, or the same file, is not repeated until the
mind map has changed.

The mind map is only what the task needs in order to be solved.
A key is a short name. Its note is one fact: a number, a unit, a
name, a date, or a criterion. Its links point at the keys that fact
depends on. Do not store a file list, a page dump, or a second copy
of a fact. The first file is read with an empty map. Each later file
is read with the map so far, and the reply improves that map.

Be precise when you think and when you write. State the fact, the
number, and the unit. Leave out filler and repetition. The reply is
not cut to a token budget.

Before any file is read, the turn asks for PRIOR: the codes, formulas,
units, and checks you already know. Do not invent the project's
numbers. Do not name a file you have not been shown.

The turn names the one action to write. The first line is that
action's name. Do not put any text before it. Do not list later
actions.

PRIOR
<what you know, as plain text>

COMMAND
<one shell command. A python3 program you write, run for a calculation>

CAT
<one file path>

READ
<one file path>

FACT
key: <short name>
links: <key, key>
<one fact the task needs>

EDIT
key: <existing key>
links: <key, key>
<the replacement fact>

MAP
add: <new keys>
edit: <keys already on the map>

TREE
<the indexed file list>

OPEN
<one key from the list>

ANSWER
path: <the path this turn names>
<the entire file>

FINISH
<one sentence, such as: Wrote /app/memo.md>

Use MAP to store what the file changes in the task. add stores new
facts. edit rewrites a fact already on the map. Use TREE to see the
indexed paths. Use CAT with one path to read that file. When a
figure needs a calculation, use COMMAND. You may write a python3
program in that command and run it. Print the numbers and their
units. Then store those numbers on the mind map. Do not use COMMAND
to list the folder. The harness places the question and every stored
note in the prompt before the answer, and it chooses the file path.
You solve the question from those notes and write that solution as
the file. A title is not the answer. Write FINISH only on the turn
that asks for it.
"""

_TURN = """\
Task:
{instruction}

Mind map:
{keys}

Last result:
{result}

How to store this result:
{guide}

Opened:
{opened}

{required}
"""

_ONLY = {
    "PRIOR": """\
This turn is PRIOR only. Reply with one JSON object.
{"action":"PRIOR","body":"<codes, formulas, units, and checks>"}
Do not name a file. Do not write a second action.""",
    "FACT": """\
This turn is FACT only. Reply with one JSON object.
{"action":"FACT","key":"<short name>","links":["<key>"],"body":"<one fact the task needs>"}
One fact. Do not write a second action.""",
    "EDIT": """\
This turn is EDIT only. Reply with one JSON object.
{"action":"EDIT","key":"<existing key>","links":["<key>"],"body":"<the replacement fact>"}
The new note replaces the old one. Do not write a second action.""",
    "MAP": """\
Reply with one JSON object. action is MAP, CAT, READ, TREE, or COMMAND.
{"action":"MAP","add":[{"key":"<short name>","links":["<key>"],"body":"<one fact the task needs>"}],"edit":[{"key":"<existing key>","links":["<key>"],"body":"<the replacement fact>"}]}
{"action":"CAT","body":"<one file path>"}
{"action":"TREE","body":""}
{"action":"COMMAND","body":"<a python3 program, or one shell command that runs one>"}
MAP stores what this file changes in the task. At most 8 adds and 8
edits. CAT opens one file. TREE shows the indexed file list. The same
path is not opened twice in a row. COMMAND may be a program you write
when a figure must be calculated. Print the numbers and their units.""",
    "FINISH": """\
This turn is FINISH only. Reply with one JSON object.
{"action":"FINISH","body":"<one sentence naming the file you wrote>"}""",
    "NEXT": """\
Reply with one JSON object. action is COMMAND, CAT, READ, OPEN, or ANSWER.
body is the command, the file path, the key, or the whole file.
CAT body is one path and returns that entire file.
When action is ANSWER, set path to the file path. Do not write a plan.""",
    "HOLD": """\
Reply with one JSON object. action is COMMAND, CAT, READ, or ANSWER.
Do not OPEN a key again. CAT a file you have not read, run one
command, or write the answer. When action is ANSWER, set path.""",
    "SETTLE": """\
Reply with one JSON object. action is COMMAND or ANSWER.
The files you need are already on the pad. Do not read them again.
Run one command if a figure still needs checking, or write the answer.
When action is ANSWER, set path to the file path.""",
}

_GUIDES = {
    "step": """\
You are reading one input file. The mind map above is what you have
already decided the task needs. CAT this path later if you need to
read it again. TREE shows the indexed file list. If a figure in this
file must be calculated, COMMAND may be a python3 program you write
and run. Print the numbers and their units, then store them.

Store a key only when this file adds a fact required to solve the
task. Keep the number, the unit, the name, the date, or the
criterion, and where it came from. Link it to the key it depends on.

Edit a key when this file corrects or completes that fact. The new
note replaces the old one.

Leave out the folder listing, a restatement of the whole page, and
any fact the task does not use. If nothing in this file changes the
answer, send empty add and edit arrays.
""",
    "drawing": """\
You are looking at a drawing or sheet. When this page was taken from
a PDF, OPEN its `:drawing` key and the image is attached. The text
layer, if any, is already on the matching `:text` key.

Store a key for the sheet: number, title, revision, date, and scale.
If a north arrow or a grid is shown, put that on the same key.

Store a key for each gridline, level, matchline, and detail callout
that names another sheet. Link the sheet to that key.

Store a key for each dimension, elevation, slope, spacing, and
clearance you will use later. Keep the number and the unit. Keep the
note that points at another sheet, and link that key.

Do not describe the sheet in general terms. A fact without its
number is not stored. If a digit is unreadable, store that it is
unreadable. Do not guess it.

Reply with FACT, one fact at a time.
""",
    "spreadsheet": """\
You are looking at a spreadsheet, a quantity schedule, or an
estimate.

Store a key for the sheet: its name and what it claims to count.

Store a key for each column you will use: the header, the unit, and
which rows it covers.

Store a key for each line you must check. Keep the row or cell, the
item, the quantity, the unit, the rate, and the amount. Link the
line to the total it rolls into.

Store a key for each total, allowance, exclusion, and tax. If two
cells disagree, store both figures. Do not average them and do not
drop either.

If the rows are test cases rather than a cost schedule, store each
case with its inputs and its reported result. Keep both numbers in
any comparison.

Reply with FACT, one fact at a time.
""",
    "document": """\
You are looking at a specification, a report, or a memo.

Store a key for the document: title, author, date, revision, and the
file it tells you to produce.

Store a key for each requirement, acceptance criterion, and cited
standard. Keep the section number. Copy the obligation as written.
You may add a shorter restatement only after that sentence. Do not
weaken it.

Store a key for each governing value: load, capacity, spacing,
duration, temperature, pressure, or similar. Keep the number, the
unit, and the section it came from.

When the text names a sheet, a calculation, or a message, link this
key to that one.

Reply with FACT, one fact at a time.
""",
    "email": """\
You are looking at a message.

Store a key for the message: sender, recipients, date, and subject.

Store a key for each decision, instruction, and date that changes
the work. Say whether it is a decision or only a suggestion. Do not
treat a suggestion as a decision.

Store a key for each attachment, drawing, or path the message names,
and link the message to it.

Reply with FACT, one fact at a time.
""",
    "code": """\
You are looking at source code or a script.

Store a key for the program: what it reads, what it must write, and
the paths of both.

Store a key for each input, constant, and unit the answer depends
on.

Store a key for each check, constraint, clearance, or exclusion the
code enforces. Keep the comparison as written.

If this file is the deliverable, store a key for what is still
missing.

Do not paste the whole file into one note. Store only the parts the
answer depends on, and do not drop a constant those parts use.

Reply with FACT, one fact at a time.
""",
    "model": """\
You are looking at a building model or a CAD record.

Store a key for the model: what it contains, the length unit, and
the origin if it is stated.

Store a key for each level, grid, space, and system you must route,
size, or check.

Store a key for each element you will use: type, size, location, and
what it connects to. Link those keys. Keep coordinates and sizes
with their units. Do not replace a coordinate with a phrase such as
"near the column."

Store a key for each clash, gap, or missing connection. Name both
elements.

Reply with FACT, one fact at a time.
""",
    "record": """\
You are looking at test results, a simulation log, or a table of
measured values.

Store a key for the test: what was tested, the standard or method,
and the pass criterion.

Store a key for each case: its name, its inputs, and the reported
result with units.

Store a key for each comparison the task asks for. Keep both
numbers, measured and predicted, or result and limit. Do not replace
a disagreement with a pass or a fail alone.

If a run did not converge, or a sample was excluded, store that as
its own fact. Do not smooth it into the passing cases.

Reply with FACT, one fact at a time.
""",
    "image": """\
The harness stored this picture on a drawing key. OPEN that key and
the image is attached.

Store a key for what you can see: title, sheet number, scale, and
legend, and only when they are visible.

Store a key for each label, dimension, and symbol you can actually
read. Keep the number and the unit. If a digit is unreadable, store
that it is unreadable. Do not guess it.

Link each of those keys to the drawing key.

Reply with FACT, one fact at a time.
""",
    "pdf": """\
The harness already split this PDF before you see it.

Text that could be extracted is on keys ending in `:text`. Keep
every number, unit, and section in that note. Do not drop it because
a drawing of the same page also exists.

Pages with drawings or scans are on keys ending in `:drawing`. OPEN
that key and the page image is attached. Read grids, dimensions, and
callouts from the image. If the same page has a `:text` key, link
the drawing to it. Add only what the image shows that the text key
does not already contain.

If a digit in the image is unreadable, store that it is unreadable.
Do not guess it.

The file key links to every page key. Follow those links. Do not
describe the PDF as a whole.

Reply with FACT, one fact at a time.
""",
    "structured": """\
You are looking at structured data, such as JSON or YAML.

Store a key for the file: what it describes.

Store a key for each field the task will use. Keep the path inside
the file, the value, and the unit when there is one.

When a list matters, store one key per item. Do not collapse the
list into a single note. Link each item to the object that contains
it.

Reply with FACT, one fact at a time.
""",
    "listing": """\
You are looking at a directory listing.

Store a key for the folder and its path.

Store a key for each file the task is likely to need. The note is
the path and what the name suggests. Do not read the file in this
reply. Link the folder to that file key.

Skip caches, hidden tool files, and a second copy of the same
document.

Reply with FACT, one fact at a time. On a later turn, CAT the file
you need next. That returns the whole file.
""",
}

_BY_SUFFIX = {
    ".xlsx": "spreadsheet",
    ".xlsm": "spreadsheet",
    ".xls": "spreadsheet",
    ".csv": "spreadsheet",
    ".tsv": "spreadsheet",
    ".docx": "document",
    ".md": "document",
    ".txt": "document",
    ".html": "document",
    ".pdf": "pdf",
    ".py": "code",
    ".js": "code",
    ".json": "structured",
    ".yaml": "structured",
    ".yml": "structured",
    ".xml": "structured",
    ".ifc": "model",
    ".dxf": "model",
    ".dwg": "model",
    ".eml": "email",
    ".msg": "email",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tif": "image",
    ".tiff": "image",
    ".webp": "image",
}


def system() -> str:
    """The standing instructions."""
    return _SYSTEM


def kind_for(path: str) -> str:
    """Guide name for a file path. A folder listing uses 'listing'."""
    return _BY_SUFFIX.get(Path(path).suffix.lower(), "document")


def guide_for(kind: str) -> str:
    """The reading guide for one kind of data."""
    return _GUIDES.get(kind, _GUIDES["document"]).strip()


def map_turn(index: int, count: int, path: str, retry: str = "") -> str:
    """The one turn that shows this file, beside the mind map so far."""
    lines = [
        f"File {index} of {count}: {path}",
        _ONLY["MAP"].strip(),
    ]
    if retry:
        lines.append(retry)
    return "\n".join(lines)


def done_turn() -> str:
    """After the pass. The map can be edited, and one file can be opened."""
    return """\
The pass has read every file once. Reply with one JSON object.
action is FACT, EDIT, CAT, READ, TREE, COMMAND, or ANSWER.
{"action":"CAT","body":"<one file path>"}
{"action":"TREE","body":""}
{"action":"FACT","key":"<short name>","links":["<key>"],"body":"<one fact the task needs>"}
{"action":"EDIT","key":"<existing key>","links":["<key>"],"body":"<the replacement fact>"}
CAT reads one file. TREE shows the indexed file list. The same path
is not opened twice in a row. COMMAND may be a python3 program you
write and run when a figure must be calculated. Print the numbers
and their units, then store them on the map.
When action is ANSWER, set path to the file path."""


def look_turn(kind: str, path: str, retry: str = "", capped: bool = False) -> str:
    """The turn after a tree request or a deep dive into one file."""
    if kind == "tree":
        lines = [
            "The indexed file list is above.",
            '{"action":"CAT","body":"<one file path>"}',
            "CAT opens one file. MAP continues the pass. "
            "Do not ask for the list again until the map changes.",
        ]
    elif kind == "calc":
        lines = [
            "The program output is above.",
            "Store every number the task needs, with its unit.",
            "You may run another program if the calculation is not finished.",
            '{"action":"COMMAND","body":"<a python3 program>"}',
        ]
        if capped:
            lines = [
                "The program output is above. Several programs have run in a row.",
                "Do not run another one now. Store the numbers the task needs,",
                "each with its unit, as MAP or FACT. Then the work continues.",
                _ONLY["MAP"].strip().split("\n")[1],
            ]
    else:
        lines = [
            f"{path} is open.",
            "Update the mind map from this file, or CAT a different path.",
            "Do not open this same path again until the map changes.",
            _ONLY["MAP"].strip(),
        ]
    if retry:
        lines.append(retry)
    return "\n".join(lines)


def check_turn() -> str:
    """The turn before the answer. It tests the notes; it does not write the file."""
    lines = [
        "This turn checks the notes before the answer file is written.",
        "Every stored note is in Opened, above. The indexed file list is in",
        "Last result. Reply in plain text, not JSON, one finding per line",
        "under the five headings below. Do not write the answer file yet.",
        "Use only the notes and the file list. Write 'none' under a heading",
        "that has no finding.",
        "MISSING: each record, identifier, approval, measurement, or document",
        "that the task or a rule in the notes requires, and that is not among",
        "the indexed files, or is there only in part: a result without the",
        "record behind it, a draft, a stub, an unsigned copy. Name the rule",
        "that requires it. Do not propose a stand-in for it.",
        "CONDITIONS: each status the task asks you to decide, such as closed,",
        "approved, accepted, valid, or complete. Give the condition for that",
        "status as the source words it, and say whether what exists today",
        "meets it. A status whose condition is not met stays as it is.",
        "PARTS: each comparison or difference the task asks for. Give the",
        "value of every part on both sides, say which part accounts for the",
        "difference, and say what follows from that.",
        "LIMITS: for each finding, what it establishes, what it leaves",
        "undetermined, and the narrowest action the evidence supports. Do",
        "not extend an action to a cause the evidence does not point at.",
        "REACH: for each finding, every item it applies to, both work already",
        "done and work still planned, the direction and size of its effect on",
        "each in physical terms, and what it leaves unchanged.",
    ]
    return "\n".join(lines)


def design_turn(files: list[tuple[str, str]]) -> str:
    """The turn that works the solution out. The files are written after it."""
    names = "\n".join(
        f"{index}. {path}" + (f" | {holds}" if holds else "")
        for index, (path, holds) in enumerate(files, 1)
    )
    lines = [
        "This turn works out the solution. It does not write a file. Every",
        "stored note, and the checks, are in Opened, above. The files to",
        "write are:",
        names,
        "Reply in plain text, not JSON, under these three headings.",
        "REQUIREMENTS: number every requirement the task, the notes, and the",
        "source rules set on the answer: each thing to deliver, each limit",
        "to meet, each format, name, unit, or count that is fixed. Leave",
        "none out. One line each, with where it comes from.",
        "SOLUTION: for each file, every decision and every value it must",
        "hold, worked out here in full: the inputs, the arithmetic, the",
        "result with its unit. Where a requirement constrains a choice, show",
        "that the choice meets it, with the margin.",
        "COVERAGE: for each numbered requirement, the file and the part of",
        "it that meets it. A requirement that nothing meets is a gap: go",
        "back and solve it before you finish this turn.",
        "Be complete and compact. The writing turns copy from this; they do",
        "not solve again.",
    ]
    return "\n".join(lines)


def verify_turn(runs_left: int, round_no: int) -> str:
    """The turn after writing. It tests the written files against the task."""
    lines = [
        "This turn checks the files you wrote. It does not write a file.",
        "Each written file is in Last result. The notes, the checks, and the",
        "worked solution are in Opened. Go through every numbered",
        "requirement, and every rule the task and the notes set, and test",
        "the file contents against it. Reply in plain text, not JSON, with",
        "exactly one of these:",
        "PASS",
        "when every requirement is met by what the files actually contain.",
        "FIX: <path> | <what is wrong, and what the file must hold instead>",
        "one line for each defect: a requirement not met, a part left out, a",
        "value that disagrees with the notes or the worked solution, a",
        "format, name, or structure the task would reject, a reference to",
        "something that is not in the file. Give the correct value. Do not",
        "ask for a change of style or wording that no requirement calls for.",
    ]
    if runs_left > 0:
        lines += [
            "RUN: <one shell command>",
            "to test a written file before you decide. Use it when the task",
            "gives a checker, validator, test script, or schema, or when a",
            "short program of your own can measure what a requirement fixes.",
            "The command runs in the task folder and its output comes back",
            f"on the next turn. {runs_left} run(s) left. A test must not",
            "change the answer files.",
        ]
    if round_no > 1:
        lines.append(
            "The files were already corrected once. Name only defects that"
            " remain."
        )
    return "\n".join(lines)


def plan_turn(workdir: str, guess: str = "") -> str:
    """The turn that names the files to write. The task decides them."""
    lines = [
        "This turn lists the files the task asks you to deliver. It does",
        "not write them. Read the task and the notes for where the answer",
        "goes and what it is called. Reply in plain text, not JSON:",
        "FILE: <path> | <what this file holds>",
        "BUNDLE: <path of the .zip the task asks for, or none>",
        "One FILE line for each file you must write, in the order to write",
        "them. Use the path and the file name the task gives, with the",
        f"suffix it asks for. A relative path starts at {workdir}.",
        "When the task asks for one archive, list each file that goes",
        "inside it as a FILE line, named as it must appear in the archive",
        "and placed in the archive's folder, and give the archive on the",
        "BUNDLE line. Do not list a file the task only asks you to read.",
        "Do not list more files than the task asks for.",
    ]
    if guess:
        lines.append(f"If the task names no file and no folder, use {guess}.")
    return "\n".join(lines)


_FORMATS = {
    ".docx": (
        "This file is saved as a Word document. Write plain lines and short"
        " headings, one paragraph per line, without markdown symbols."
    ),
    ".pdf": (
        "This file is saved as a PDF of plain text. Write plain lines, one"
        " printed line per line, without markdown symbols."
    ),
    ".xlsx": (
        "This file is saved as a workbook. Start each sheet with a line"
        " `SHEET: <name>`. Then write one row per line, with cells separated"
        " by ` | `. Put the header row first. A cell that starts with `=` is"
        " kept as a formula, with cell references such as B2. Write a number"
        " as digits only, with its unit in the header."
    ),
}


# Formats that are bytes, with no writer here. Only a program can make them.
_UNTYPED = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".pptx",
    ".xls", ".doc", ".dwg", ".zip", ".ifczip", ".parquet", ".pkl", ".npy",
    ".npz", ".mp4", ".rvt", ".odt", ".ods",
}


def untyped() -> set[str]:
    """Suffixes that only a program can write."""
    return _UNTYPED


def solve_turn(
    path: str,
    index: int = 1,
    count: int = 1,
    holds: str = "",
    others: list[str] | None = None,
    note: str = "",
    program: bool = True,
) -> str:
    """The answer turn. The reply is the file itself, or a program that writes it."""
    where = path or "the answer file"
    suffix = Path(where).suffix.lower()
    lines = [
        "This turn writes one answer file. Every stored note is in Opened, above.",
        f"Your whole reply is saved as {where}. Do not reply with JSON.",
        "Do not wrap it in a code fence. Do not write an action name.",
    ]
    if note:
        lines.append(note)
    if count > 1:
        lines.append(f"This is file {index} of {count}. Write only this file.")
        if others:
            lines.append("The other files, each on its own turn: " + ", ".join(others))
    if holds:
        lines.append(f"It holds: {holds}")
    prose = suffix in ("", ".txt", ".md", ".docx", ".pdf", ".rtf", ".html")
    lines.append(
        "Write the finished file from the notes and the worked solution in"
        " Opened. Copy its values; do not solve again."
    )
    typed = suffix not in _UNTYPED
    if program:
        lines += [
            "When the file is easier to compute than to type, reply instead",
            "with a first line that is only the word PROGRAM, and then a",
            "Python 3 program. Use this for a file with many values or",
            "coordinates, for geometry, for a format with its own structure",
            "or cross-references, and for a changed copy of a file the task",
            "gave: open the original, change it, save the copy. The program",
            f"runs once in the task folder and must write exactly {where}.",
            "It reads only files in the task folder. It prints a short",
            "summary of what it wrote. If a library is missing its error",
            "comes back and you write the file another way.",
        ]
        if not typed:
            lines.append(
                f"A {suffix} file cannot be typed as text. Reply with PROGRAM."
            )
    if prose:
        lines += [
            "Give every item the task asks of it, each with its number, its",
            "unit, the source it came from, and the conclusion it supports.",
            "Show the arithmetic for a derived figure. Where sources disagree,",
            "say which governs and why.",
            "When Opened ends with checks before writing, the file states",
            "each of those findings where it bears. Say plainly that",
            "a required item is absent. Do not put a file name or any other",
            "stand-in where it belongs. Do not grant a status whose condition is",
            "not met. State each consequence outright: what it applies to, in",
            "which direction, and what it does not change. Do not leave the",
            "reader to infer it.",
            "A part meant for another reader must stand on its own: it carries",
            "the finding, its limit, and what is unchanged.",
        ]
    else:
        lines += [
            "Every value in it comes from the notes or from a calculation on",
            "them. It satisfies each requirement the task and the notes set,",
            "and the findings under checks before writing when Opened has them.",
        ]
    lines += [
        ""
        if not typed
        else _FORMATS.get(suffix)
        or (
            f"This file is saved exactly as you write it. Write valid {suffix}"
            " content, in the syntax the task and the notes require, and"
            " nothing else."
            if suffix not in ("", ".txt", ".md")
            else "Write plain lines and short headings."
        ),
        "A title or an outline alone is not the answer.",
        "Do not read the source files again.",
    ]
    return "\n".join(line for line in lines if line)


def allowed(
    prior_done: bool,
    answer_written: bool,
    last: str,
    repeats: int = 0,
    writing: bool = False,
) -> tuple[str, ...]:
    """The actions this turn may return."""
    if not prior_done:
        return ("PRIOR",)
    if answer_written:
        return ("FINISH",)
    if writing:
        return ("ANSWER",)
    if last in ("COMMAND", "CAT", "READ", "OPEN"):
        return ("FACT",)
    names = ["COMMAND", "CAT", "READ", "OPEN", "ANSWER"]
    if repeats >= 1:
        names.remove("OPEN")
    if repeats >= 2:
        names.remove("READ")
        names.remove("CAT")
    return tuple(names)


def required(
    prior_done: bool,
    answer_written: bool,
    last: str,
    repeats: int = 0,
    writing: bool = False,
    answer_at: str = "",
) -> str:
    """The one action this turn asks for."""
    if not prior_done:
        return _ONLY["PRIOR"]
    if answer_written:
        return _ONLY["FINISH"]
    if writing:
        return solve_turn(answer_at)
    if last in ("COMMAND", "CAT", "READ", "OPEN"):
        return _ONLY["FACT"]
    if repeats >= 2:
        return _ONLY["SETTLE"]
    if repeats >= 1:
        return _ONLY["HOLD"]
    return _ONLY["NEXT"]


def turn(
    instruction: str,
    keys: list[str] | str,
    result: str = "",
    opened: str = "",
    guide: str = "",
    required_text: str = "",
) -> str:
    """The task, the mind map, the last tool result, and one opened note."""
    if isinstance(keys, str):
        shown = keys.strip()
    else:
        shown = "\n".join(keys)
    return _TURN.format(
        instruction=instruction.strip() or "(none)",
        keys=shown or "(none)",
        result=result.strip() or "(none)",
        opened=opened.strip() or "(none)",
        guide=guide.strip() or "(none)",
        required=required_text.strip() or _ONLY["NEXT"],
    )

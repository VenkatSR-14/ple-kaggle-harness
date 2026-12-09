"""Text sent to the model on each turn."""

from __future__ import annotations

from pathlib import Path

_SYSTEM = """\
You are the engineer for one task. The project stays in its folder.
You never receive every file at once. You keep a pad of keys.
A key is a short name. Its note holds the fact in full: numbers,
units, names, and references. Its links are the other keys that are
real next steps.

Before any file is read, the turn asks for PRIOR: the codes, formulas,
units, and checks you already know. Do not invent the project's
numbers. Do not name a file you have not been shown.

Then look at one piece at a time. A reading guide says what to store.
Do not drop a number, a unit, or a reference. If the key already
exists, add the new fact. The old text stays. Link a key only when
that other key is a direction you may need next.

The turn names the one action to write. The first line is that
action's name. Do not put any text before it. Do not list later
actions.

PRIOR
<what you know, as plain text>

COMMAND
<one shell command, such as ls or a python3 calculation>

CAT
<one file path>

READ
<one file path>

FACT
key: <short name>
links: <key, key>
<the full note>

OPEN
<one key from the list>

ANSWER
path: <the path this turn names>
<the entire file>

FINISH
<one sentence, such as: Wrote /app/memo.md>

Use CAT with one path to read that whole file. The result is the
entire file, not the first lines. Do not use COMMAND to run head,
tail, or cat. Use COMMAND to list a folder or to check a figure.
Use OPEN only to see a drawing. The harness places every stored
note in the prompt before the answer, and it chooses the file path.
You write the file contents. Write FINISH only on the turn that
asks for it.
"""

_TURN = """\
Task:
{instruction}

Keys:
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
{"action":"FACT","key":"<short name>","links":["<key>"],"body":"<the full note>"}
One fact. Do not write a second action.""",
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


def solve_turn(path: str) -> str:
    """The answer turn. The path is already chosen."""
    where = path or "<file name>"
    lines = [
        "This turn is ANSWER only. Every stored note is in Opened, above.",
        "The harness writes the file. You write the contents.",
        '{"action":"ANSWER","path":"' + where + '","body":"<the entire file>"}',
        "Do not read the source files again.",
    ]
    return "\n".join(lines)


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
    keys: list[str],
    result: str = "",
    opened: str = "",
    guide: str = "",
    required_text: str = "",
) -> str:
    """The task, the key names, the last tool result, and one opened note."""
    return _TURN.format(
        instruction=instruction.strip() or "(none)",
        keys="\n".join(keys) if keys else "(none)",
        result=result.strip() or "(none)",
        opened=opened.strip() or "(none)",
        guide=guide.strip() or "(none)",
        required=required_text.strip() or _ONLY["NEXT"],
    )

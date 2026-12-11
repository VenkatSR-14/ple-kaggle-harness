"""Where the answer file goes. The model writes the contents. This picks the path."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import constants

# A file path in the task text. A folder has no suffix, so it does not match.
_FILE = re.compile(r"(?<![\w./-])(/?[\w~+-][\w./~+-]*\.[A-Za-z][A-Za-z0-9]{1,7})(?![\w/])")
_WRITE_WORDS = ("write", "save", "answer to", "named ", "submit ")
_OFFICE = (
    (re.compile(r"\bword\b|\.docx\b"), ".docx"),
    (re.compile(r"\bexcel\b|\.xlsx\b|\bspreadsheet\b"), ".xlsx"),
    (re.compile(r"\bpowerpoint\b|\.pptx\b"), ".pptx"),
)
_PLAIN = {".md", ".txt", ".text"}
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_S_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NUMBER = re.compile(r"^-?\d[\d,]*(\.\d+)?([eE][-+]?\d+)?$|^-?\.\d+$")
_PDF_COLS = 85
_PDF_ROWS = 58


def answer_path(instruction: str, workdir: str, given: str) -> str:
    """Absolute path inside the project. A path the task names wins."""
    named = _named_target(instruction)
    if named:
        return resolve(workdir, named)
    folder = _answer_folder(instruction, workdir)
    text = given.strip().strip("`\"'")
    if not text:
        if not folder:
            return ""
        return _office_name(folder, instruction, folder)
    placed = _collapse(workdir, text)
    if folder and not _under(folder, placed):
        placed = folder.rstrip("/") + "/" + Path(placed).name
    return _inside(workdir, _office_name(placed, instruction, folder))


def word_bytes(text: str) -> bytes:
    """A Word file whose paragraphs are the lines of `text`."""
    body = []
    for line in text.splitlines() or [text]:
        cleaned = "".join(ch for ch in line if ch in "\t" or ord(ch) >= 32)
        body.append(
            "<w:p><w:r><w:t xml:space=\"preserve\">"
            + escape(cleaned)
            + "</w:t></w:r></w:p>"
        )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{_W_NS}"><w:body>'
        + "".join(body)
        + "</w:body></w:document>"
    )
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("[Content_Types].xml", content_types)
        bundle.writestr("_rels/.rels", rels)
        bundle.writestr("word/document.xml", document)
    return blob.getvalue()


def resolve(workdir: str, given: str) -> str:
    """One path the model named, as an absolute path inside the project."""
    text = given.strip().strip("`\"'").strip()
    if not text:
        return ""
    root = _root(workdir)
    if text.startswith("/") and not _under(root, text):
        # The task may spell the project folder with another mount point.
        mark = "/" + Path(root).name + "/"
        at = text.find(mark)
        if Path(root).name and at >= 0:
            return root + "/" + text[at + len(mark) :]
        return root + "/" + Path(text).name
    return _inside(workdir, _collapse(workdir, text))


def parse_plan(text: str, workdir: str) -> tuple[list[tuple[str, str]], str]:
    """The files the model said it must write, and the archive that holds them.

    Each line is `FILE: <path> | <what it holds>` or `BUNDLE: <path>`.
    """
    files: list[tuple[str, str]] = []
    bundle = ""
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip().lstrip("-*").strip()
        head, _, rest = line.partition(":")
        word = head.strip().upper()
        if word == "BUNDLE" and not bundle:
            value = rest.split("|", 1)[0].strip()
            if value.lower() not in ("", "none", "no", "n/a"):
                path = resolve(workdir, value)
                if path.lower().endswith(".zip"):
                    bundle = path
        elif word == "FILE":
            name, _, holds = rest.partition("|")
            path = resolve(workdir, name)
            if not path or not Path(path).suffix or path in seen:
                continue
            if path.lower().endswith(".zip"):
                bundle = bundle or path
                continue
            seen.add(path)
            files.append((path, holds.strip()))
    return files[: constants.MAX_ANSWER_FILES], bundle


def default_target(instruction: str, workdir: str) -> str:
    """Where the answer goes when nothing better is known. Never empty."""
    path = answer_path(instruction, workdir, "")
    if path and not path.lower().endswith(".zip"):
        return path
    return _office_name(_root(workdir) + "/output/answer", instruction, "")


def member_name(bundle: str, path: str) -> str:
    """The name a file has inside the archive: relative to the archive's folder."""
    folder = str(Path(bundle).parent).rstrip("/")
    if _under(folder, path) and path != folder:
        return path[len(folder) + 1 :]
    return Path(path).name


def file_bytes(path: str, text: str) -> bytes | str:
    """The model's text, in the format the file name calls for."""
    suffix = Path(path).suffix.lower()
    if suffix == ".docx":
        return word_bytes(text)
    if suffix in (".xlsx", ".xlsm"):
        return sheet_bytes(text)
    if suffix == ".pdf":
        return pdf_bytes(text)
    return text


def zip_bytes(members: dict[str, bytes | str]) -> bytes:
    """One archive. Each key is the member's name inside it."""
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            payload = data.encode("utf-8") if isinstance(data, str) else data
            archive.writestr(name, payload)
    return blob.getvalue()


def sheet_bytes(text: str) -> bytes:
    """A workbook from plain rows.

    `SHEET: <name>` starts a sheet. Each later line is one row, cells split
    on ` | ` or a tab. A cell that starts with `=` is a formula.
    """
    sheets: list[tuple[str, list[list[str]]]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("SHEET:"):
            sheets.append((stripped.split(":", 1)[1].strip() or "Sheet", []))
            continue
        if not stripped:
            continue
        if not sheets:
            sheets.append(("Sheet1", []))
        if set(stripped) <= set("|-: "):
            continue
        body = stripped.strip("|") if stripped.startswith("|") else stripped
        cells = body.split("\t") if "\t" in body else body.split("|")
        sheets[-1][1].append([cell.strip() for cell in cells])
    if not sheets:
        sheets.append(("Sheet1", [[text.strip()]]))
    names: list[str] = []
    for index, (name, _rows) in enumerate(sheets, 1):
        clean = re.sub(r"[\[\]:*?/\\]", " ", name).strip()[:31] or f"Sheet{index}"
        while clean in names:
            clean = clean[:28] + f"_{index}"
        names.append(clean)
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w", zipfile.ZIP_DEFLATED) as archive:
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        listed = "".join(
            f'<sheet name="{escape(name, {chr(34): "&quot;"})}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(names, 1)
        )
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<workbook xmlns="{_S_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{listed}</sheets></workbook>",
        )
        rels = "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{rels}</Relationships>",
        )
        for index, (_name, rows) in enumerate(sheets, 1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", _sheet_xml(rows))
    return blob.getvalue()


def _sheet_xml(rows: list[list[str]]) -> str:
    out = []
    for r, cells in enumerate(rows, 1):
        parts = []
        for c, value in enumerate(cells):
            if value == "":
                continue
            ref = f"{_column(c)}{r}"
            if value.startswith("=") and len(value) > 1:
                parts.append(f'<c r="{ref}"><f>{escape(value[1:])}</f></c>')
            elif _NUMBER.match(value):
                parts.append(f'<c r="{ref}"><v>{value.replace(",", "")}</v></c>')
            else:
                clean = "".join(ch for ch in value if ch == "\t" or ord(ch) >= 32)
                parts.append(
                    f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">'
                    f"{escape(clean)}</t></is></c>"
                )
        out.append(f'<row r="{r}">{"".join(parts)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<worksheet xmlns="{_S_NS}"><sheetData>{"".join(out)}</sheetData></worksheet>'
    )


def _column(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def pdf_bytes(text: str) -> bytes:
    """A plain text PDF, one line of the text per printed line."""
    lines: list[str] = []
    for raw in text.splitlines() or [text]:
        line = raw.expandtabs(4)
        while len(line) > _PDF_COLS:
            cut = line.rfind(" ", 0, _PDF_COLS)
            cut = cut if cut > 20 else _PDF_COLS
            lines.append(line[:cut])
            line = line[cut:].lstrip()
        lines.append(line)
    pages = [lines[i : i + _PDF_ROWS] for i in range(0, len(lines), _PDF_ROWS)] or [[]]
    objects: list[bytes] = [b"", b""]
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    kids = []
    for page in pages:
        rows = ["BT /F1 10 Tf 12 TL 50 750 Td"]
        for line in page:
            safe = line.encode("latin-1", "replace").decode("latin-1")
            safe = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            rows.append(f"({safe}) Tj T*")
        rows.append("ET")
        stream = "\n".join(rows).encode("latin-1", "replace")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
        content = len(objects)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents "
            + str(content).encode() + b" 0 R >>"
        )
        kids.append(len(objects))
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    refs = " ".join(f"{kid} 0 R" for kid in kids)
    objects[1] = f"<< /Type /Pages /Kids [{refs}] /Count {len(kids)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{start}\n%%EOF\n"
    ).encode()
    return bytes(out)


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


def _wanted_suffix(instruction: str) -> str:
    """The office suffix the task asked for, when it named one."""
    low = instruction.lower()
    for pattern, suffix in _OFFICE:
        if pattern.search(low):
            return suffix
    return ""


def _office_name(path: str, instruction: str, folder: str) -> str:
    """A file inside the answer folder. A folder path is not used as the file."""
    wanted = _wanted_suffix(instruction)
    folder_path = folder.rstrip("/") if folder else ""
    if folder_path and path.rstrip("/") == folder_path:
        path = folder_path + "/answer"
    suffix = Path(path).suffix.lower()
    if not suffix:
        return path + (wanted or ".txt")
    if wanted and suffix in _PLAIN:
        return str(Path(path).with_suffix(wanted))
    return path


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

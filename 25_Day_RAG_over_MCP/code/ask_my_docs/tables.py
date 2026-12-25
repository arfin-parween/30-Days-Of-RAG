"""Tables: keep their structure through loading and chunking (Day 19).

A table is a grid: every value means something only together with its row and
its column. Loaders and chunkers built for prose break that grid:

    HTML   the Day 5 loader read every <td> as its own line and dropped the <th> header
    PDF    pypdf's default mode joins the cells of a row with single spaces:
           "Lock the Lab Online 45 minutes free Security team"
    any    a 200-character chunk cuts rows away from the header that names the columns

So: every loader turns a table into a Markdown table (one format for all), and
the chunker turns each row into a chunk that repeats the column names:
"Office: Porto; Country: Portugal; Office manager: Inês Carvalho; ...".
"""

import re
from dataclasses import dataclass

# A Markdown table: a header row, a separator row like |---|:--:|, then the body rows.
TABLE = re.compile(r"(?m)^\|.*\|[ \t]*\n\|[\s:|-]*-[\s:|-]*\|[ \t]*\n(?:\|.*\|[ \t]*(?:\n|$))*")
GAP = re.compile(r"\s{2,}")  # in pypdf's layout mode, columns are separated by runs of spaces


@dataclass
class Table:
    start: int               # where the table starts and ends in the text
    end: int
    header: list[str]
    rows: list[list[str]]


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def to_markdown(rows: list[list[str]]) -> str:
    """[[header...], [row...], ...] -> a Markdown table. The first row is the header."""
    clean = [[" ".join(cell.split()).replace("|", "/") for cell in row] for row in rows]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + "|".join("---" for _ in clean[0]) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in clean[1:]]
    return "\n".join(lines)


def find_tables(text: str) -> list[Table]:
    """Every Markdown table in a text, with its position."""
    tables = []
    for m in TABLE.finditer(text):
        lines = [line for line in m.group(0).splitlines() if line.strip()]
        header, body = _cells(lines[0]), [_cells(line) for line in lines[2:]]
        end = m.end() - (1 if m.group(0).endswith("\n") else 0)
        tables.append(Table(m.start(), end, header, body))
    return tables


def row_text(header: list[str], row: list[str]) -> str:
    """One row as "column: value" pairs, so it still makes sense on its own."""
    return "; ".join(f"{name}: {value}" for name, value in zip(header, row) if value)


# ------------------------------------------------------------------ HTML


def html_table(table) -> str:
    """A BeautifulSoup <table> -> a Markdown table (header cells may be <th> or <td>)."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [" ".join(cell.get_text().split()) for cell in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)
    width = max((len(row) for row in rows), default=0)
    rows = [row + [""] * (width - len(row)) for row in rows]  # ragged rows (colspan): pad them
    return to_markdown(rows) if len(rows) >= 2 else "\n".join(" ".join(row) for row in rows)


# ------------------------------------------------------------------- PDF


def layout_tables(layout_text: str, min_rows: int = 3, min_columns: int = 3) -> list[list[list[str]]]:
    """Find tables in pypdf's layout-mode text: runs of lines that split into the same number of columns."""
    tables, block = [], []
    for line in layout_text.splitlines() + [""]:
        cells = GAP.split(line.strip()) if line.strip() else []
        if len(cells) >= min_columns and (not block or len(cells) == len(block[0])):
            block.append(cells)
            continue
        if len(block) >= min_rows:
            tables.append(block)
        block = [cells] if len(cells) >= min_columns else []
    return tables


def pdf_page_with_tables(plain: str, layout: str) -> str:
    """Replace the table rows in a page's plain text with a Markdown table.

    Each row of a table found in the layout text appears in the plain text as its
    cells joined by single spaces. If every row is found, those lines become a
    Markdown table; if not, the page is returned unchanged (better no table than a wrong one).
    """
    lines = plain.splitlines()
    for rows in layout_tables(layout):
        wanted = [" ".join(" ".join(row).split()) for row in rows]
        found = [i for i, line in enumerate(lines) if " ".join(line.split()) in wanted]
        if len(found) != len(rows) or found != list(range(found[0], found[0] + len(rows))):
            continue
        lines[found[0]:found[-1] + 1] = ["", to_markdown(rows), ""]
    return "\n".join(lines)

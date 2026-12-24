"""Day 19, script 1: what loading and chunking do to a table.

For each of the three table documents (HTML, Markdown, PDF), shows:
- the table as Ask My Docs v1.10 loaded it, and as v1.11 loads it (a Markdown table)
- the chunk a search for one row would find, before and after (row chunks)

Run from the repo root:
    python 19_Day_Structured_Outputs_and_Tables/code/1_tables_in_loaders.py
"""

from ask_my_docs import config
from ask_my_docs.chunkers import children
from ask_my_docs.loaders import load_file

TABLES_DIR = config.DATA_DIR / "tables"
# (file, the section with the table, a row to follow)
EXAMPLES = [("zentrova_offices.html", "## Office directory", "Porto"),
            ("zentrova_hardware.md", "## Standard laptops", "Data science"),
            ("zentrova_training_catalogue.pdf", "## Courses", "Advanced SQL")]


def section(text: str, heading: str, lines: int = 6) -> str:
    """The first lines of the section after the heading."""
    after = text[text.index(heading):].splitlines()[1:]
    return "\n".join(f"      {line}" for line in [line for line in after if line.strip()][:lines])


def chunk_with(doc, row: str, rows: bool) -> str:
    for chunk in children(doc, "sections", 200, with_context=True, rows=rows):
        if row in chunk.text.split("\n", 1)[1]:
            return "\n".join(f"      {line}" for line in chunk.text.splitlines())
    return "      (no chunk contains it)"


def main() -> None:
    for name, heading, row in EXAMPLES:
        old, new = load_file(TABLES_DIR / name, tables=False), load_file(TABLES_DIR / name)
        print(f"\n━━ {name} ━━")
        print("   loaded by v1.10:")
        print(section(old.text, heading))
        print("   loaded by v1.11:")
        print(section(new.text, heading, 4))
        print(f'   the chunk with "{row}" in v1.10 (200-character children):')
        print(chunk_with(old, row, rows=False))
        print(f'   the chunk with "{row}" in v1.11 (one chunk per row):')
        print(chunk_with(new, row, rows=True))


if __name__ == "__main__":
    main()

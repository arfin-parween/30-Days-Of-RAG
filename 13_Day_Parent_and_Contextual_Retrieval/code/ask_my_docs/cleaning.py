"""Small, readable cleaning steps for extracted text.

Each function fixes one kind of mess. Real pipelines use the same ideas,
just with more rules.
"""

import re
from collections import Counter


def remove_repeated_lines(pages: list[str], min_share: float = 0.6) -> tuple[list[str], set[str]]:
    """Drop lines that appear on most pages: running headers and footers.

    Digits are ignored when comparing, so "Page 1 of 3" and "Page 2 of 3" count
    as the same line. Returns the cleaned pages and the patterns removed.
    """
    if len(pages) < 2:
        return pages, set()

    def pattern(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    # Count each pattern once per page.
    counts = Counter(p for page in pages for p in {pattern(line) for line in page.splitlines()})
    repeated = {p for p, n in counts.items() if p and n / len(pages) >= min_share}

    cleaned = [
        "\n".join(line for line in page.splitlines() if pattern(line) not in repeated)
        for page in pages
    ]
    return cleaned, repeated


def fix_hyphenation(text: str) -> str:
    """Join words split across lines: 'justifi-\\ncation' -> 'justification'.

    Only lowercase letters on both sides, so '24-\\nhour' or 'ZL-\\nTRV' are left alone.
    """
    return re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)


# "3. Hotels" or "6. Travel Insurance and Emergencies" on a line of its own.
NUMBERED_HEADING = re.compile(r"^\d{1,2}\.\s+([A-Z][A-Za-z ,&()'/-]{2,60})$", re.MULTILINE)


def numbered_headings_to_markdown(text: str) -> str:
    """PDFs have no headings, only bigger fonts. Rebuild them from numbered lines."""
    return NUMBERED_HEADING.sub(r"## \1", text)


def normalize_whitespace(text: str) -> str:
    """Strip trailing spaces, squeeze runs of spaces, and allow at most one blank line."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

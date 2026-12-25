"""Turn files and web pages into Documents: clean text plus metadata.

Every loader returns the same thing, a Document, so the rest of the
pipeline (chunking, embedding, search) never needs to know whether the text
came from a PDF, a web page or a Markdown file.

Day 19: tables in HTML and PDF files become Markdown tables (tables=True, the
default). tables=False loads them the way Ask My Docs did until v1.10.

Day 20: HTML <img> tags become Markdown image references, ![alt](src), and every
Document remembers its folder, so images.py can find the image files.
"""

import bisect
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from .cleaning import (
    fix_hyphenation,
    normalize_whitespace,
    numbered_headings_to_markdown,
    remove_repeated_lines,
)
from .tables import html_table, pdf_page_with_tables


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)

    def page_at(self, offset: int) -> int | None:
        """Which page a character offset falls on (PDFs only)."""
        starts = self.metadata.get("page_starts")
        if not starts:
            return None
        return bisect.bisect_right(starts, offset)  # pages are numbered from 1


# ---------------------------------------------------------------- Markdown / text


def load_text(path: Path) -> Document:
    """Markdown and plain text are already text. We only read the title."""
    # "utf-8-sig" also strips the invisible byte-order mark that some Windows
    # editors put at the start of a file.
    text = path.read_text(encoding="utf-8-sig")
    title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), path.stem)
    return Document(text, {"source": path.name, "type": path.suffix.lstrip("."), "title": title})


# ---------------------------------------------------------------------------- PDF


def load_pdf(path: Path, clean: bool = True, tables: bool = True) -> Document:
    """Extract the text of every page, then (optionally) clean it."""
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    if tables:  # Day 19: layout mode keeps the columns apart; use it to find tables
        pages = [pdf_page_with_tables(text, page.extract_text(extraction_mode="layout") or "")
                 for text, page in zip(pages, reader.pages)]
    title = (reader.metadata.title if reader.metadata else None) or path.stem

    if clean:
        pages, _ = remove_repeated_lines(pages)  # headers and footers
        pages = [normalize_whitespace(numbered_headings_to_markdown(fix_hyphenation(p))) for p in pages]
        if pages and pages[0].startswith(title):
            pages[0] = "# " + pages[0]  # mark the title as a heading too

    # Join the pages, remembering where each one starts so chunks can cite pages.
    # Raw pages are kept apart by a blank line (one chunk per page). Cleaned
    # pages are joined seamlessly, so a section can run on to the next page.
    separator = "\n" if clean else "\n\n"
    page_starts, offset = [], 0
    for page in pages:
        page_starts.append(offset)
        offset += len(page) + len(separator)
    text = separator.join(pages)

    return Document(
        text,
        {"source": path.name, "type": "pdf", "title": title, "pages": len(pages), "page_starts": page_starts},
    )


# --------------------------------------------------------------------------- HTML

# Parts of a page that are almost never the content you want to search.
BOILERPLATE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "iframe"]
CONTENT_TAGS = ["h1", "h2", "h3", "h4", "p", "li", "pre", "td"]
PREFIX = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "### ", "li": "- "}


def html_to_text(html: str, tables: bool = True) -> tuple[str, str]:
    """Return (title, main text as Markdown) for an HTML page. Tables become Markdown tables (Day 19)."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup.select('[class*="cookie"], [id*="cookie"]'):  # cookie banners
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    for img in root.find_all("img"):  # Day 20: keep images as ![alt](src)
        ref = f"![{' '.join(img.get('alt', '').split())}]({img.get('src', '')})"
        if img.find_parent(CONTENT_TAGS):
            img.replace_with(f" {ref} ")
        else:
            paragraph = soup.new_tag("p")
            paragraph.string = ref
            img.replace_with(paragraph)
    lines = []
    for el in root.find_all(CONTENT_TAGS + (["table"] if tables else [])):
        if el.find_parent(CONTENT_TAGS) or (tables and el.find_parent("table")):  # already counted
            continue
        if el.name == "table":
            lines += ["", html_table(el), ""]
            continue
        words = " ".join(el.get_text().split())
        if words:
            lines.append(PREFIX.get(el.name, "") + words)

    # A blank line before each heading keeps sections readable.
    text = "\n".join(lines).replace("\n#", "\n\n#")
    return title, normalize_whitespace(text)


def load_html(path: Path, tables: bool = True) -> Document:
    title, text = html_to_text(path.read_text(encoding="utf-8-sig"), tables)
    return Document(text, {"source": path.name, "type": "html", "title": title or path.stem})


def load_url(url: str) -> Document:
    """Download a web page and load it like an HTML file."""
    request = urllib.request.Request(url, headers={"User-Agent": "30-days-of-rag-course/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        html = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
    title, text = html_to_text(html)
    return Document(text, {"source": url, "type": "url", "title": title or url})


# ------------------------------------------------------------------ files and folders

LOADERS = {".md": load_text, ".txt": load_text, ".pdf": load_pdf, ".html": load_html, ".htm": load_html}


# Images are not documents: they are loaded through the documents that show them (Day 20).
IMAGE_FILES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def load_file(path: Path, tables: bool = True) -> Document:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"No loader for {path.suffix} files: {path.name}")
    doc = loader(path, tables=tables) if loader in (load_pdf, load_html) else loader(path)
    doc.metadata["folder"] = str(path.resolve().parent)  # where its images are (Day 20)
    return doc


def load_folder(folder: Path, tables: bool = True) -> list[Document]:
    """Load every supported file in a folder (not its subfolders), sorted by name."""
    documents = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in LOADERS:
            documents.append(load_file(path, tables))
        elif path.is_file() and path.suffix.lower() not in IMAGE_FILES:
            print(f"   skipped {path.name} (no loader for {path.suffix or 'files without an extension'})")
    return documents


def load_path(path: Path, tables: bool = True) -> list[Document]:
    """A file gives one Document; a folder gives one per supported file."""
    return load_folder(path, tables) if path.is_dir() else [load_file(path, tables)]

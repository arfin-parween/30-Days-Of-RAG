"""Compare three ways of getting text out of a web page.

Run:  python 3_clean_a_web_page.py                       (the sample intranet page)
      python 3_clean_a_web_page.py https://example.com   (any public page)
"""

import sys
import urllib.request

import tiktoken
from bs4 import BeautifulSoup

from embeddings import REPO_ROOT
from loaders import BOILERPLATE_TAGS, html_to_text

encoder = tiktoken.get_encoding("o200k_base")

if len(sys.argv) > 1:
    request = urllib.request.Request(sys.argv[1], headers={"User-Agent": "30-days-of-rag-course/1.0"})
    html = urllib.request.urlopen(request, timeout=20).read().decode("utf-8", errors="replace")
    name = sys.argv[1]
else:
    html = (REPO_ROOT / "data" / "zentrova_it_help.html").read_text(encoding="utf-8")
    name = "zentrova_it_help.html"

# A: the raw HTML, tags and all.
# B: every piece of text on the page (BeautifulSoup's get_text), including menus and banners.
# C: only the main content, with headings kept as Markdown (our loader).
everything = " ".join(BeautifulSoup(html, "html.parser").get_text(" ").split())
title, main_text = html_to_text(html)

print(f"Page: {name}  ({title})\n")
print(f"{'method':<34} {'chars':>7} {'tokens':>7}")
print("-" * 50)
for label, text in [
    ("A. raw HTML", html),
    ("B. all text (get_text)", everything),
    ("C. main content (html_to_text)", main_text),
]:
    print(f"{label:<34} {len(text):>7} {len(encoder.encode(text)):>7}")

print("\n=== B: the first 400 characters of 'all text' ===")
print(everything[:400], "...")
print("\n=== C: the first 600 characters of the main content ===")
print(main_text[:600], "...")

# What the loader threw away, and why.
print("\n=== Removed before extracting the main content ===")
soup = BeautifulSoup(html, "html.parser")
removed = soup(BOILERPLATE_TAGS) + soup.select('[class*="cookie"], [id*="cookie"]')
for tag in removed:
    if any(parent in removed for parent in tag.parents):  # already shown with its parent
        continue
    text = " ".join(tag.get_text(" ").split())
    if text:
        print(f"  ✂ <{tag.name}> {text[:70]}{' ...' if len(text) > 70 else ''}")

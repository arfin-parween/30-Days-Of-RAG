<div align="center">

# 30 Days of RAG: Day 5 · Loading Documents (PDF, HTML, Markdown)

[← Day 4](../04_Day_Your_First_RAG_Pipeline/README.md) · [🏠 Home](../README.md) · [Day 6 →](../06_Day_Chunking_and_Evaluation/README.md)

</div>

---

## 📔 Day 5

- [What you'll learn today](#what-youll-learn-today)
- [Garbage in, garbage out](#garbage-in-garbage-out)
- [One shape for every file: the Document](#one-shape-for-every-file-the-document)
- [PDFs](#pdfs)
- [Web pages](#web-pages)
- [Ask My Docs v0.5](#ask-my-docs-v05)
- [Hands-on](#hands-on)
- [Which tool should I use?](#which-tool-should-i-use)
- [Exercises](#-exercises-day-5)
- [Recap](#recap)

## What you'll learn today

Until now, Ask My Docs could only read one tidy Markdown file. Real documents are PDFs, web pages and exports full of clutter. Today you'll:

1. Turn PDFs, HTML files, web pages and Markdown into one common shape: a **Document** with text and metadata
2. See exactly what goes wrong when you extract text from a PDF, and fix it with four small cleaning steps
3. Pull only the main content out of a web page and drop the menus, cookie banners and scripts
4. Ship **Ask My Docs v0.5**: it reads a whole folder of mixed files and cites the file, section and page of each source

⏱️ Time: about 1.5 hours. Two new packages: `pypdf` and `beautifulsoup4`.

## Garbage in, garbage out

Retrieval can only find what loading gave it. If the text is broken, no embedding model or LLM can repair it later.

Here is a real example from today's code. The travel policy PDF says:

> Hotel costs are reimbursed up to **165 euros** per night. In Berlin, London and Lisbon the limit is **190 euros** per night.

That sentence crosses a page break. Index the raw PDF, one chunk per page, and ask *"What is the hotel limit in Paris?"*:

| | Top chunk | What the LLM gets |
|---|---|---|
| **Raw PDF text** | Page 2 (score 0.732) | "...the limit is 190 euros per night..." plus a header, a footer and two unrelated sections. The correct number, 165, is on page 1. |
| **Cleaned text** | Hotels, pages 1-2 (score 0.772) | The whole Hotels section, with both numbers and nothing else |

The raw version hands the LLM the wrong number in a confident-looking context. That's a loading bug, not a model bug, and it's the most common reason "chat with your PDF" apps give wrong answers.

## One shape for every file: the Document

Every loader in [`loaders.py`](code/loaders.py) returns the same thing:

```python
@dataclass
class Document:
    text: str        # clean text, with headings written as Markdown (##)
    metadata: dict   # source, type, title, and pages for PDFs
```

<p align="center">
  <img src="images/loading_pipeline.svg" alt="PDF, HTML, URL and Markdown files go through Extract, then Clean, and come out as Documents with text and metadata" width="900">
</p>

Because every Document looks the same, nothing after loading (chunking, embedding, search, the prompt) needs to know whether the text came from a PDF or a web page. Adding a new file type means writing one new loader.

**Metadata is not optional.** Without it, you can't tell the user where an answer came from, filter by document (Day 9) or cite sources (Day 16). Keep at least the file name and, for PDFs, the page.

**Markdown and plain text** need almost no work: read the file, take the title from the first `# ` line, done. They're already the format we want everything else to end up in.

## PDFs

A PDF isn't a text document. It's a set of instructions for drawing characters at positions on a page. There are no paragraphs, no headings and no reading order, only "put the glyph `H` at x=72, y=640 in Helvetica Bold". Text extractors like `pypdf` guess the text back from those positions.

That guessing goes wrong in predictable ways:

| Problem | What you see in the extracted text | Today's fix |
|---------|-----------------------------------|-------------|
| Running headers and footers | `Page 2 of 3 · Confidential` in the middle of a sentence | Remove lines that repeat on most pages |
| Hyphenation | `reim-` / `bursed` | Join a lowercase letter, hyphen and line break with the next lowercase letter |
| No headings | `3. Hotels` is just another line | Turn numbered lines into `## Hotels` |
| Page breaks | A section split into two chunks | Join the pages before splitting into sections |
| Multiple columns | Lines from two columns interleaved | Exercise (Level 3) |
| Tables | Cells flattened into a line of words | Day 19 |
| Scanned pages | No text at all, the page is an image | OCR (see [Which tool](#which-tool-should-i-use)) |

Here's what the first four fixes do to the sample travel policy:

<p align="center">
  <img src="images/pdf_before_after.svg" alt="Before: raw pypdf text with a footer and header in the middle of the Hotels section, numbered headings and a hyphenated word. After: clean Markdown sections, with the Hotels section joined across the page break." width="100%">
</p>

Each fix is a few lines in [`cleaning.py`](code/cleaning.py). The most useful one is `remove_repeated_lines`: it counts which lines appear on at least 60% of pages, ignoring digits so that `Page 1 of 3` and `Page 2 of 3` count as the same line.

```python
def pattern(line):
    return re.sub(r"\d+", "#", line.strip())   # "Page 2 of 3" -> "Page # of #"
```

> ⚠️ These rules are tuned for this one PDF. The heading rule expects `3. Hotels`; a research paper writes `3 Method` and a contract writes `Section 3`. **Always look at your extracted text** before you trust it, and adjust the rules to your documents.

## Web pages

A web page has the opposite problem: too much text. The article you want sits inside menus, sidebars, cookie banners, footers and scripts.

[`html_to_text`](code/loaders.py) does three things:

1. Delete tags that are never content: `script`, `style`, `nav`, `header`, `footer`, `aside`, `form`, `button`, plus anything with "cookie" in its class or id
2. Keep only `<main>` (or `<article>`) if the page has one
3. Write headings as Markdown (`<h2>` → `## `) and list items as `- `, so sections survive for chunking

On a real page the difference is huge:

<p align="center">
  <img src="images/web_page_tokens.png" alt="Bar chart: the Wikipedia article on RAG is 85,159 tokens as raw HTML, 6,161 tokens as all text and 5,526 tokens as main content" width="760">
</p>

Most of the saving comes from dropping the HTML tags. The rest comes from dropping menus and footers. Those words matter more than their token count suggests: every page on a site shares the same menu and footer, so if you index ten pages from one site, ten chunks contain "Sign in · Careers · Privacy". That shared text makes unrelated pages look more alike to the embedding model.

> ⚠️ **Cleaning can throw away real content.** The sample intranet page has the IT desk's opening hours in its sidebar (`<aside>`). The loader drops all sidebars, so Ask My Docs can't answer *"When is the IT desk open?"*. Every cleaning rule is a trade-off; check what you removed (script 3 prints it).

When you load live pages, be polite: identify your client with a User-Agent, respect `robots.txt` and the site's terms, and don't fetch the same page in a loop. Today's loader downloads a page once per run.

## Ask My Docs v0.5

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) now indexes a whole folder. The course's [`data/`](../data) folder has three documents in three formats:

| File | Format | Tokens after loading | What's in it |
|------|--------|---------------------:|--------------|
| `zentrova_handbook.md` | Markdown | 580 | The handbook from Days 1-4 |
| `zentrova_travel_policy.pdf` | PDF, 3 pages | 414 | Booking, hotels, daily allowance, approvals |
| `zentrova_it_help.html` | Web page | 311 | Passwords, VPN, printing, phishing, guest Wi-Fi |

(Day 6 adds a fourth document, `zentrova_engineering_guide.md`, so if you run today's code after Day 6 you'll see 4 documents and more chunks than shown below.)

```
📚 Ask My Docs v0.5 · data · model: llama3.2
Loaded 3 documents (html, md, pdf)
Indexed 23 chunks in 3.1s (saved to cache)
Type a question, or :quit to exit.

❓ How much can I spend on meals on a business trip?
   sources:
     0.777 ████████████████     zentrova_handbook.md › Expenses
     0.706 ██████████████       zentrova_travel_policy.pdf › Daily Allowance · p. 2
     0.667 █████████████        zentrova_travel_policy.pdf › Approvals · p. 2

💬 Meals during business travel are covered up to 55 euros per day. They are
   reimbursed separately from the 42 euro daily allowance.

   ⏱ retrieve 8 ms · generate 1.9 s · 372 prompt tokens
```

(The sources are real output. The answer is an example; your model's wording will differ.)

That question needs **two documents**: the handbook has the meal limit, and the PDF explains that meals aren't part of the daily allowance. Retrieval doesn't care which file a chunk came from, only how well it matches.

What changed since v0.4:

- **`--path`** takes a file or a folder, and **`--url`** adds web pages (use it more than once for several pages)
- **Sources show file, section and page:** `zentrova_travel_policy.pdf › Hotels · p. 1-2`
- **The LLM sees the labels too.** Each chunk in the context starts with `[file › section]`. Try `:context`. Day 16 builds citations on top of this.
- **`:docs`** lists what was loaded, and `k` now defaults to 3, because there are more documents to choose from

## Hands-on

Install the two new packages, then run the scripts from the repo root:

```bash
pip install -r requirements.txt
```

### Step 1: Load everything

```bash
python 05_Day_Loading_Documents/code/1_load_everything.py
```

```
Loaded 3 documents from data/

source                         type   chars  tokens  title
------------------------------------------------------------------------------
zentrova_handbook.md           md      2639     580  Zentrova Labs Employee Handbook
zentrova_it_help.html          html    1430     311  IT Help Centre | Zentrova Labs Intranet
zentrova_travel_policy.pdf     pdf     1877     414  Zentrova Labs Travel Policy
```

Below the table it prints each Document's metadata and the first lines of its text. Three formats, one shape.

### Step 2: Clean a PDF

```bash
python 05_Day_Loading_Documents/code/2_clean_a_pdf.py
```

```
=== Lines repeated on most pages (removed) ===
  ✂ Page # of #  |  Questions? travel@zentrova.example
  ✂ Zentrova Labs - Travel Policy - INTERNAL

=== Chunks from the raw text: 3 ===
  zentrova_travel_policy.pdf › Zentrova Labs - Travel Policy - INTERNAL · p. 1  (969 chars)
  zentrova_travel_policy.pdf › Zentrova Labs - Travel Policy - INTERNAL · p. 2  (772 chars)
  zentrova_travel_policy.pdf › Zentrova Labs - Travel Policy - INTERNAL · p. 3  (418 chars)

=== Chunks from the clean text: 7 ===
  zentrova_travel_policy.pdf › Introduction · p. 1  (189 chars)
  zentrova_travel_policy.pdf › Booking Travel · p. 1  (261 chars)
  zentrova_travel_policy.pdf › Flights and Trains · p. 1  (330 chars)
  zentrova_travel_policy.pdf › Hotels · p. 1-2  (250 chars)
  zentrova_travel_policy.pdf › Daily Allowance · p. 2  (286 chars)
  zentrova_travel_policy.pdf › Approvals · p. 2  (231 chars)
  zentrova_travel_policy.pdf › Travel Insurance and Emergencies · p. 3  (324 chars)
```

Look at the raw chunk titles: the page header became the "title" of every page. Then it runs the Paris question against both versions, as in [Garbage in, garbage out](#garbage-in-garbage-out). Try it on your own PDF too:

```bash
python 05_Day_Loading_Documents/code/2_clean_a_pdf.py path/to/your.pdf
```

### Step 3: Clean a web page

```bash
python 05_Day_Loading_Documents/code/3_clean_a_web_page.py
```

```
method                               chars  tokens
--------------------------------------------------
A. raw HTML                           4236    1190
B. all text (get_text)                1939     405
C. main content (html_to_text)        1430     311

=== Removed before extracting the main content ===
  ✂ <style> body { font-family: system-ui, sans-serif; margin: 0; color: #222; } n ...
  ✂ <script> window.analytics = window.analytics || []; analytics.push({ event: "pa ...
  ✂ <nav> Intranet home Employee Handbook IT Help Centre Travel People directory ...
  ✂ <aside> Popular articles How to request a new laptop Setting up two-factor sig ...
  ✂ <footer> Privacy Accessibility Contact © Zentrova Labs. All rights reserved. Th ...
  ✂ <script> document.querySelectorAll("a").forEach(function (link) { link.addEvent ...
  ✂ <div> We use cookies to improve your experience on the intranet. By continui ...
```

Now run it on a real page and compare the numbers:

```bash
python 05_Day_Loading_Documents/code/3_clean_a_web_page.py https://en.wikipedia.org/wiki/Retrieval-augmented_generation
```

### Step 4: Ask My Docs v0.5

```bash
python 05_Day_Loading_Documents/code/4_ask_my_docs.py
```

Questions to try, one from each document:

- *What is the hotel limit in Paris?* (PDF, crosses a page break)
- *Do I need the VPN in a cafe?* (web page)
- *Can I bring my dog to the office?* (Markdown)
- *How long must my password be?* (in **two** documents: see which one ranks first)
- *When is the IT desk open?* (removed with the sidebar, so it should say "I don't know")

Then point it at your own files, and add a web page:

```bash
python 05_Day_Loading_Documents/code/4_ask_my_docs.py --path path/to/folder --url https://en.wikipedia.org/wiki/Retrieval-augmented_generation
```

> 💡 **A preview of Day 6.** Loading Wikipedia's RAG article gives 7 sections. The biggest is *References*, at 3,131 tokens. Our embedding model reads only the first 512 tokens of a text and ignores the rest, so most of that section is never searched. And a list of references is rarely what you want to search anyway. Sections are not always good chunks. Tomorrow you'll fix that.

## Which tool should I use?

Today's loaders are deliberately small, so you can read every line. For real projects, these libraries do more:

| Your documents | Try | Notes |
|----------------|-----|-------|
| Text-based PDFs | [pypdf](https://github.com/py-pdf/pypdf) | What we used. Pure Python, no system dependencies |
| PDFs where you need fonts, positions or speed | [PyMuPDF](https://github.com/pymupdf/PyMuPDF) | Font sizes let you detect headings properly. AGPL license |
| Tables in PDFs | [pdfplumber](https://github.com/jsvine/pdfplumber) | Finds table cells by their lines and positions |
| Complex layouts, scans, mixed formats | [Docling](https://github.com/docling-project/docling), [Unstructured](https://github.com/Unstructured-IO/unstructured), [Marker](https://github.com/datalab-to/marker) | Layout models and OCR. Heavier to install, much better on hard PDFs |
| Word, PowerPoint, Excel | [MarkItDown](https://github.com/microsoft/markitdown) | Converts Office files (and more) to Markdown |
| News and blog articles | [Trafilatura](https://github.com/adbar/trafilatura) | Main-content extraction tuned on many real websites |

Whatever you use, the rule is the same: **print the extracted text and read it** before you index anything.

## 💻 Exercises: Day 5

### Level 1

1. Run `1_load_everything.py`. Open `data/zentrova_travel_policy.pdf` in a PDF viewer and compare it with the extracted text. What's missing, and what's there that you can't see in the viewer?
2. In `load_pdf`, turn off one cleaning step at a time (for example, remove `fix_hyphenation`) and run `2_clean_a_pdf.py`. Which chunks change?
3. Ask Ask My Docs *"When is the IT desk open?"*. Find the line in `loaders.py` that causes the missing answer. How would you keep the opening hours without keeping the "Popular articles" links?

### Level 2

1. **Your own PDF.** Load a PDF you care about: a paper from arXiv, a manual, a bank's terms and conditions. Are headers or footers left? Does the heading rule find any sections? Change `NUMBERED_HEADING` so it does (arXiv papers use `3 Method`, without a dot).
2. **A new loader.** Add a `.docx` loader with [`python-docx`](https://python-docx.readthedocs.io/). Paragraphs whose style is `Heading 2` should become `## ` lines. Register it in `LOADERS` and check that Ask My Docs picks it up.
3. **Three websites.** Run `3_clean_a_web_page.py` on three sites you use. Which have a `<main>` tag? On which does `html_to_text` keep junk or lose content?

### Level 3

1. **Headings from font size.** Numbered headings are a lucky case. Use PyMuPDF's `page.get_text("dict")` (or pypdf's `visitor_text`) to find lines set in a bigger or bold font, and turn those into `## ` headings instead.
2. **Two columns.** Find a two-column PDF (most research papers). Is the reading order right? Compare `extract_text()` with `extract_text(extraction_mode="layout")` and describe what each gets wrong.
3. **Scanned pages.** Make `load_pdf` warn when a page has almost no text (under about 20 characters), because it's probably an image that needs OCR. Bonus: OCR those pages with Tesseract.
4. **Duplicates.** Put the same content in `data/` twice, as Markdown and as HTML. Find chunk pairs with cosine similarity above 0.95. What happens to retrieval when duplicates fill the top k?

Share your solutions in [`community-solutions/day-05/<your-username>/`](../community-solutions/README.md).

## Recap

- **Garbage in, garbage out.** Retrieval can't find what loading broke. A wrong number in the context makes a confidently wrong answer.
- Every loader returns a **Document**: clean text plus metadata (source, type, title, pages). Everything after loading works the same for every format.
- **PDFs** have no structure. Remove repeated headers and footers, join hyphenated words, rebuild headings and join pages before splitting.
- **Web pages** are mostly clutter. Drop menus, footers, scripts and banners, and keep `<main>`. The Wikipedia page went from 85,159 tokens to 5,526.
- **Cleaning is a trade-off.** Check what you removed, as well as what you kept.
- **Look at your extracted text.** It's the cheapest debugging step in RAG.

🎉 **Well done!** Ask My Docs v0.5 reads PDFs, web pages and Markdown, and tells you the file, section and page behind each answer. Tomorrow you'll learn better ways to split documents into chunks, and build the evaluation set that tells you which way is best.

---

<div align="center">

[← Day 4](../04_Day_Your_First_RAG_Pipeline/README.md) · [🏠 Home](../README.md) · [Day 6: Chunking and Evaluation →](../06_Day_Chunking_and_Evaluation/README.md)

⭐ If this helped, star the repo so others can find it.

</div>

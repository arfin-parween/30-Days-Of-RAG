"""Generate data/tables/zentrova_training_catalogue.pdf, the sample PDF table for Day 19.

A one-page PDF with a title, two numbered sections and one table with ruled
cells, like a typical catalogue or price list. Every cell fits on one line:
multi-line cells are where real PDF tables get much harder (see the Day 19 README).

Run from the repo root (needs `pip install fpdf2`, which the course itself does not):
    python assets/scripts/make_day19_pdf.py
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parents[2] / "data" / "tables" / "zentrova_training_catalogue.pdf"

TITLE = "Zentrova Labs Training Catalogue 2026"
INTRO = ("Zentrova Labs is a fictional company created for the 30 Days of RAG course. These are the "
         "courses you can book in 2026.")
COURSES = [
    ("Course", "Format", "Duration", "Price", "Provider"),
    ("Lock the Lab", "Online", "45 minutes", "free", "Security team"),
    ("Kubernetes Fundamentals", "Classroom, Berlin", "3 days", "1,100 euros", "Kubelearn"),
    ("Negotiation Skills", "Online, live", "2 half-days", "390 euros", "Talkwise"),
    ("Data Privacy for Engineers", "Online", "6 hours", "220 euros", "Privara"),
    ("Leading Without Authority", "Classroom, Lisbon", "2 days", "950 euros", "Northbeam"),
    ("Advanced SQL", "Online", "12 hours", "180 euros", "Querycraft"),
]
BOOKING = ("Paid courses are paid from your yearly learning budget. Book them through the People team at "
           "least 3 weeks before the start date. Lock the Lab is booked automatically when you join.")


def main() -> None:
    pdf = FPDF(format="A4")
    pdf.set_title(TITLE)
    pdf.set_auto_page_break(False)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, TITLE, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 5, INTRO, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Courses", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    with pdf.table(col_widths=(52, 34, 24, 24, 30), text_align="LEFT", line_height=6) as table:
        for row in COURSES:
            table.row(row)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Booking a course", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 5, BOOKING, new_x="LMARGIN", new_y="NEXT")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

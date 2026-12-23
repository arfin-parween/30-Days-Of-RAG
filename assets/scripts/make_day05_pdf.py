"""Generate data/zentrova_travel_policy.pdf, the sample PDF for Day 5.

The PDF is messy on purpose, like real-world PDFs:
- a header and a footer repeated on every page
- words hyphenated across line breaks
- a section (Hotels) that starts on one page and continues on the next

Run from the repo root (needs `pip install fpdf2`, which the course itself does not):
    python assets/scripts/make_day05_pdf.py
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parents[2] / "data" / "zentrova_travel_policy.pdf"

# Each page is a list of (style, text) lines. Lines are wrapped by hand so we
# control exactly where the hyphenated words fall.
PAGES = [
    [
        ("title", "Zentrova Labs Travel Policy"),
        ("body", "Version 3.2. This policy applies to all business travel by Zentrova Labs"),
        ("body", "employees. Zentrova Labs is a fictional company created for the 30 Days of RAG"),
        ("body", "course."),
        ("gap", ""),
        ("h", "1. Booking Travel"),
        ("body", "All flights, trains and hotels must be booked through the internal portal called"),
        ("body", "Wayfare at least 14 days before departure. Bookings made later than that need a"),
        ("body", "short written justifi-"),
        ("body", "cation from your manager, attached to the booking in Wayfare."),
        ("gap", ""),
        ("h", "2. Flights and Trains"),
        ("body", "Economy class is required for flights shorter than 6 hours. For flights of 6 hours"),
        ("body", "or longer, premium economy may be booked. If a train journey takes less than 5"),
        ("body", "hours, take the train instead of flying. This rule is part of the company's sustain-"),
        ("body", "ability commitment and applies even when the flight is cheaper."),
        ("gap", ""),
        ("h", "3. Hotels"),
        ("body", "Hotel costs are reimbursed up to 165 euros per night. In Berlin, London and Lisbon"),
    ],
    [
        ("body", "the limit is 190 euros per night. Private rentals such as holiday apartments are not"),
        ("body", "allowed, because they are not covered by the company's travel insurance."),
        ("gap", ""),
        ("h", "4. Daily Allowance"),
        ("body", "When travelling abroad, employees receive a daily allowance of 42 euros for small"),
        ("body", "costs such as snacks, tips and local transport. Meals are not part of the daily"),
        ("body", "allowance. They are reim-"),
        ("body", "bursed separately, as described in the Expenses section of the Employee Handbook."),
        ("gap", ""),
        ("h", "5. Approvals"),
        ("body", "Trips costing more than 2,000 euros in total need approval from a Vice President"),
        ("body", "before anything is booked. Trips to countries on the travel advisory list need ap-"),
        ("body", "proval from the security team, no matter what they cost."),
    ],
    [
        ("h", "6. Travel Insurance and Emergencies"),
        ("body", "All employees are insured by Halvard Assurance during business trips. In an emer-"),
        ("body", "gency, call the 24-hour travel line at +351 555 0199 and quote the policy number"),
        ("body", "ZL-TRV-4471. Lost passports must also be reported to the travel team within 48"),
        ("body", "hours, so that a replacement trip can be booked."),
    ],
]


class PolicyPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", size=8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, "Zentrova Labs - Travel Policy - INTERNAL", align="R")
        self.ln(14)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", size=8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, f"Page {self.page_no()} of {len(PAGES)}  |  Questions? travel@zentrova.example", align="C")


def main() -> None:
    pdf = PolicyPDF(format="A4")
    pdf.set_auto_page_break(False)
    pdf.set_margins(20, 15, 20)
    for page in PAGES:
        pdf.add_page()
        for style, text in page:
            pdf.set_text_color(30, 30, 30)
            if style == "title":
                pdf.set_font("Helvetica", "B", 18)
                pdf.cell(0, 12, text, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2)
            elif style == "h":
                pdf.set_font("Helvetica", "B", 12)
                pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
            elif style == "gap":
                pdf.ln(4)
            else:
                pdf.set_font("Helvetica", size=10.5)
                pdf.cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_title("Zentrova Labs Travel Policy")
    pdf.set_author("Zentrova Labs")
    pdf.output(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

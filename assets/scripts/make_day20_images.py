"""Generate the images in data/images/ for Day 20 (multimodal RAG).

Seven images of the kinds company documents are full of: a floor plan, a flow
diagram, a chart, a screenshot, a scanned memo, an org chart and a matrix.
Each holds facts that appear nowhere in the text of the course documents.

Run from the repo root (matplotlib, numpy and Pillow come with the course packages):
    python assets/scripts/make_day20_images.py
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parents[2] / "data" / "images"
BLUE, ORANGE, AQUA, INK, MUTED, GRID, PAPER = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee", "#f7f8fa"


def canvas(w=10, h=6.5):
    fig = plt.figure(figsize=(w, h), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print(f"   {name}")


def box(ax, x, y, w, h, text, color=BLUE, fill="white", size=11, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                ec=color, fc=fill, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            weight=weight, linespacing=1.4)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.8, color=MUTED))


# ------------------------------------------------------------------------ 1. floor plan


def floor_plan():
    fig, ax = canvas()
    ax.text(3, 61, "Lisbon office · 3rd floor", fontsize=16, weight="bold", color=INK)
    ax.add_patch(Rectangle((3, 4), 91, 52, fill=False, lw=3, ec=INK))
    rooms = [  # x, y, w, h, label
        (3, 36, 22, 20, "Meeting room\nTejo\n8 seats"),
        (25, 36, 16, 20, "Meeting room\nAlfama\n4 seats"),
        (41, 36, 14, 20, "Quiet room"),
        (55, 36, 24, 20, "Kitchen"),
        (79, 36, 15, 20, "Printer\nInkwell"),
        (3, 4, 18, 18, "Reception"),
        (21, 4, 12, 18, "Phone\nbooths\n(4)"),
        (72, 4, 22, 18, "Dog corner\n(by the terrace)"),
    ]
    for x, y, w, h, label in rooms:
        color = ORANGE if "Dog" in label else BLUE
        ax.add_patch(Rectangle((x, y), w, h, fc="#eef5fd" if color == BLUE else "#fdf0e9", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.4)
    ax.text(54, 29, "Open-plan desks", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    for i in range(8):
        ax.add_patch(Rectangle((37 + i * 4.6, 10), 3.6, 6, fc=GRID, ec=MUTED, lw=0.8))
    ax.add_patch(Rectangle((94, 4), 4, 18, fc=AQUA, ec="none"))
    ax.text(96, 13, "Terrace", rotation=90, ha="center", va="center", fontsize=9, color="white", weight="bold")
    ax.text(3, 0.8, "Entrance from the lifts is at Reception.", fontsize=9, color=MUTED)
    save(fig, "lisbon_floor_plan.png")


# ---------------------------------------------------------------------- 2. pipeline


def deploy_pipeline():
    fig, ax = canvas(12, 4.6)
    ax.text(3, 41, "How a change reaches production", fontsize=16, weight="bold", color=INK)
    steps = [("Push", "branch"), ("Conveyor checks", "unit tests, linters,\nsecurity scan"),
             ("Merge", "integration tests\nmust pass"), ("Rehearsal", "staging cluster:\nsmoke tests, 10 min"),
             ("Canary", "5% of traffic\nfor 30 min"), ("Everyone", "100% of traffic")]
    w, gap = 17, 2.6
    for i, (title, sub) in enumerate(steps):
        x = 3 + i * (w + gap)
        color = ORANGE if title == "Canary" else (AQUA if title == "Rehearsal" else BLUE)
        box(ax, x, 12, w, 18, "", color=color)
        ax.text(x + w / 2, 25.5, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + w / 2, 18, sub, ha="center", va="center", fontsize=9, color=MUTED, linespacing=1.35)
        if i:
            arrow(ax, x - gap + 0.3, 21, x - 0.3, 21)
    ax.annotate("", xy=(3 + 3 * (w + gap) + w / 2, 11.5), xytext=(3 + 4 * (w + gap) + w / 2, 11.5),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6, connectionstyle="arc3,rad=-0.35"))
    ax.text(3 + 3.5 * (w + gap) + w / 2, 3, "error rate rises → automatic rollback", ha="center",
            fontsize=9.5, color=ORANGE)
    save(fig, "deploy_pipeline.png")


# ------------------------------------------------------------------------- 3. chart


def tickets_chart():
    months = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tickets = [210, 160, 340, 290, 250, 180]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=100)
    bars = ax.bar(months, tickets, color=[ORANGE if t == max(tickets) else BLUE for t in tickets], width=0.6, zorder=3)
    for bar, t in zip(bars, tickets):
        ax.text(bar.get_x() + bar.get_width() / 2, t + 6, str(t), ha="center", fontsize=11, color=INK)
    ax.set_title("IT tickets per month, second half of 2026", loc="left", fontsize=15, weight="bold", color=INK, pad=14)
    ax.set_ylabel("Tickets opened", color=MUTED)
    ax.set_ylim(0, 390)
    ax.grid(axis="y", color=GRID, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.text(2, 365, "laptop refresh", ha="center", fontsize=9.5, color=ORANGE)
    fig.tight_layout()
    save(fig, "it_tickets_chart.png")


# -------------------------------------------------------------------- 4. screenshot


def tunnelo_screenshot():
    fig, ax = canvas(7, 6)
    ax.add_patch(FancyBboxPatch((3, 3), 64, 54, boxstyle="round,pad=0,rounding_size=2", fc=PAPER, ec="#c9ced6", lw=1.5))
    ax.add_patch(Rectangle((3, 50), 64, 7, fc="#2b3644", ec="none"))
    ax.text(7, 53.4, "Tunnelo", fontsize=12, color="white", weight="bold", va="center")
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        ax.add_patch(plt.Circle((52 + i * 4.5, 53.5), 1.2, color=c))
    fields = [("Server", "Lisbon  ▾"), ("Protocol", "WireGuard"), ("Account", "you@zentrova.example")]
    for i, (label, value) in enumerate(fields):
        y = 42 - i * 8
        ax.text(8, y, label, fontsize=11, color=MUTED, va="center")
        ax.add_patch(Rectangle((26, y - 2.8), 36, 5.6, fc="white", ec="#c9ced6", lw=1))
        ax.text(28, y, value, fontsize=11, color=INK, va="center")
    ax.add_patch(Rectangle((8, 16.2), 3, 3, fc=BLUE, ec=BLUE))
    ax.text(9.5, 17.7, "✓", fontsize=10, color="white", ha="center", va="center", weight="bold")
    ax.text(13, 17.7, "Kill switch: block the internet if the VPN drops", fontsize=10, color=INK, va="center")
    ax.add_patch(FancyBboxPatch((40, 6), 22, 6.5, boxstyle="round,pad=0,rounding_size=1.5", fc=BLUE, ec="none"))
    ax.text(51, 9.2, "Connect", fontsize=12, color="white", ha="center", va="center", weight="bold")
    ax.add_patch(plt.Circle((10, 9.2), 1.2, color="#c9ced6"))
    ax.text(13, 9.2, "Disconnected", fontsize=10, color=MUTED, va="center")
    save(fig, "tunnelo_screenshot.png")


# ------------------------------------------------------------------ 5. scanned memo


MEMO = """MEMO                                           Facilities

To:      All staff, Lisbon and Porto
Date:    1 December 2026
Subject: Holiday office closures

The Lisbon and Porto offices will be closed from
24 December to 1 January. The heating is switched
off during the closure, so please take plants and
anything perishable home before you leave.

If you need to collect equipment, contact the
facilities team before 20 December.

Signed,
Marta Sousa, Facilities"""


def holiday_memo_scan():
    fig = plt.figure(figsize=(7, 5.4), dpi=100)
    fig.text(0.08, 0.92, MEMO, fontsize=12.5, family="DejaVu Serif", va="top", color="#222222", linespacing=1.55)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor="white")
    plt.close(fig)
    page = Image.open(buffer).convert("L").rotate(1.6, resample=Image.BICUBIC, fillcolor=235)
    page = page.filter(ImageFilter.GaussianBlur(0.7))
    rng = np.random.default_rng(20)
    pixels = np.asarray(page, dtype=np.float32)
    pixels = pixels * 0.9 + 14 + rng.normal(0, 9, pixels.shape)  # grey paper, scanner noise
    tone = np.stack([pixels * 1.0, pixels * 0.98, pixels * 0.9], axis=-1)  # slightly yellowed
    Image.fromarray(np.clip(tone, 0, 255).astype(np.uint8)).save(OUT / "holiday_memo_scan.jpg", quality=75)
    print("   holiday_memo_scan.jpg")


# -------------------------------------------------------------------- 6. org chart


def org_chart():
    fig, ax = canvas(10, 5)
    ax.text(3, 45, "Engineering teams", fontsize=16, weight="bold", color=INK)
    box(ax, 38, 28, 24, 10, "Rui Matos\nCTO", color=INK, weight="bold")
    teams = [("Platform", "Hana Okafor"), ("Payments", "Daniel Ferreira"), ("Data", "Sofia Lindqvist"),
             ("Mobile", "Kenji Arai")]
    for i, (team, lead) in enumerate(teams):
        x = 4 + i * 24
        box(ax, x, 6, 20, 11, f"{team}\nlead: {lead}", color=BLUE, size=10.5)
        ax.plot([50, 50, x + 10, x + 10], [28, 22, 22, 17], color=MUTED, lw=1.5)
    save(fig, "org_chart.png")


# ------------------------------------------------------------- 7. severity matrix


def severity_matrix():
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=100)
    impact = ["High impact", "Low impact"]
    urgency = ["Urgent", "Not urgent"]
    grid = [["P1", "P2"], ["P2", "P3"]]
    colors = {"P1": ORANGE, "P2": "#f9b98f", "P3": GRID}
    for r in range(2):
        for c in range(2):
            ax.add_patch(Rectangle((c, 1 - r), 1, 1, fc=colors[grid[r][c]], ec="white", lw=4))
            ax.text(c + 0.5, 1.5 - r, grid[r][c], ha="center", va="center", fontsize=30, weight="bold", color=INK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], urgency, fontsize=12, color=INK)
    ax.set_yticks([1.5, 0.5], impact, fontsize=12, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Incident severity: impact × urgency", fontsize=15, weight="bold", color=INK, pad=34, loc="left")
    fig.tight_layout()
    save(fig, "severity_matrix.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {OUT}:")
    for make in (floor_plan, deploy_pipeline, tickets_chart, tunnelo_screenshot, holiday_memo_scan, org_chart,
                 severity_matrix):
        make()


if __name__ == "__main__":
    main()

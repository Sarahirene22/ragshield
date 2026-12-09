"""Draw the FULL project architecture (docs/architecture_full.png and .svg).

Shows every component of the approved scope and whether it is built or planned.
Optional helper: needs matplotlib. The PNG and SVG are already committed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

BG, INK, MUTED, ACCENT = "#FBF9F4", "#222222", "#6B6B6B", "#7A2E1D"
STYLE = {  # status -> (fill, edge, linestyle)
    "built": ("#EFEAE0", "#8C8372", "-"),
    "shield": ("#F3E1DA", ACCENT, "-"),
    "r2": ("#FFF3D6", "#B8860B", "--"),
    "final": ("#E4EBF3", "#5B7391", "--"),
}

fig, ax = plt.subplots(figsize=(16, 10))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")


def box(x, y, w, h, title, sub, status):
    fill, edge, ls = STYLE[status]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=fill, ec=edge, lw=1.5, ls=ls))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.6,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.4,
            color=MUTED, style="italic", linespacing=1.15)


def band(y_top, label):
    ax.text(0.4, y_top, label, fontsize=9.5, color=ACCENT, fontweight="bold")


def row(y, h, items, x0=0.4, gap=0.22, total=15.2):
    """items: (title, sub, status, weight). Boxes share the row width by weight."""
    wsum = sum(i[3] for i in items)
    avail = total - gap * (len(items) - 1)
    x = x0
    xs = []
    for title, sub, status, wt in items:
        w = avail * wt / wsum
        box(x, y, w, h, title, sub, status)
        xs.append((x, w))
        x += w + gap
    return xs


def down(x, y1, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=1.4))


ax.text(0.4, 9.6, "RAGShield: full project architecture", fontsize=19, fontweight="bold", color=INK)
ax.text(0.4, 9.25, "Local-first Python system. Solid boxes exist today; dashed boxes are planned for "
        "Review 2 (benchmark evaluation) and the final review (research depth).",
        fontsize=10, color=MUTED)

H = 0.8
band(9.0, "A  INTERFACES")
row(8.1, H, [
    ("Streamlit web app", "upload, ask, compare baseline vs protected,\nsecurity evidence", "built", 3.2),
    ("Command-line scripts", "ingest, search, ask,\ndemo, scan", "built", 2.2),
    ("Experiment page + export", "run benchmark, download\nCSV / JSON", "r2", 2.6),
    ("Final demo + polish", "stability, documentation", "final", 2.2),
])

band(7.7, "B  KNOWLEDGE BASE")
rowB = row(6.8, H, [
    ("Knowledge sources", "NIST, OWASP, MITRE ATT&CK,\nuser uploads", "built", 2.4),
    ("Extract + chunk", "PDF, TXT, DOCX, CSV\nnoise filter, citation metadata", "built", 2.8),
    ("Store + indexes", "SQLite, TF-IDF,\nembeddings + FAISS", "built", 2.4),
    ("Provenance + trust labels", "source and trust level\nper document", "final", 2.4),
])

band(6.4, "C  CORE PIPELINES")
rowC = row(5.5, H, [
    ("Retrieval", "TF-IDF, dense search\ntop-k with citations", "built", 2.2),
    ("Baseline RAG", "prompt, answer,\ncitation check (control)", "built", 2.2),
    ("RAGShield", "detect, filter, isolate,\nvalidate output (switchable)", "shield", 2.6),
    ("LLM backends", "Ollama (local),\nAPI (optional)", "built", 2.0),
    ("Improved detector", "optional learned model,\ntrust-aware retrieval", "final", 2.2),
])

band(5.1, "D  EVALUATION FRAMEWORK (Month 3)")
rowD = row(4.2, H, [
    ("Datasets", "BIPIA, own attack and clean\ncases, ground truth", "r2", 2.4),
    ("Experiment runner", "batch runs, fixed seeds,\nlogging", "r2", 2.2),
    ("Metrics", "attack success, precision, recall,\nF1, false positives, quality, latency", "r2", 3.2),
    ("Results store", "CSV + JSON exports", "r2", 1.9),
    ("Plots + failure analysis", "charts, comparison\ntables, failed cases", "r2", 2.3),
])

band(3.8, "E  RESEARCH STUDIES (Month 4)")
row(2.9, H, [
    ("Defense ablation", "switch each defense off,\nmeasure its share", "final", 2.2),
    ("Adaptive attacks", "attacks written to evade\nthe detector", "final", 2.2),
    ("Robustness", "document types, top-k,\nmodels and backends", "final", 2.2),
    ("Security vs utility", "trade-off and\nlatency overhead", "final", 2.2),
    ("Report, paper, viva", "write-up of measured\nresults and limits", "final", 2.4),
])

# labelled flows between layers
def flow(y1, y2, label):
    down(8.0, y1, y2)
    ax.text(8.18, (y1 + y2) / 2, label, fontsize=8, color=MUTED, style="italic", va="center")


flow(6.8, 6.32, "stored passages with citation metadata")
flow(5.5, 5.02, "baseline and RAGShield are the systems under test")
flow(4.2, 3.72, "measured results feed the studies")

# cross-cutting bar
ax.add_patch(FancyBboxPatch((0.4, 1.75), 15.2, 0.7, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#F6F2E8", ec="#B8AF9E", lw=1.2))
ax.text(8.0, 2.25, "CROSS-CUTTING", ha="center", fontsize=8.5, color=ACCENT, fontweight="bold")
ax.text(8.0, 1.95, "YAML configuration   ·   fixed random seeds   ·   97 automated tests   ·   "
        "GitHub as source of truth   ·   Colab only for runs too heavy for the MacBook",
        ha="center", fontsize=9, color=INK)

# data flow note
ax.text(0.4, 1.4, "Core idea: retrieved text is untrusted data. The same questions and documents go through "
        "the baseline and through RAGShield, so every result is a fair comparison.",
        fontsize=9, color=MUTED, style="italic")

ax.legend(handles=[
    Patch(fc=STYLE["built"][0], ec=STYLE["built"][1], label="Built (Review 1)"),
    Patch(fc=STYLE["shield"][0], ec=STYLE["shield"][1], label="Built: security layer"),
    Patch(fc=STYLE["r2"][0], ec=STYLE["r2"][1], ls="--", label="Planned: Review 2"),
    Patch(fc=STYLE["final"][0], ec=STYLE["final"][1], ls="--", label="Planned: final review"),
], loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))

out = Path(__file__).resolve().parents[1] / "docs"
out.mkdir(exist_ok=True)
fig.savefig(out / "architecture_full.png", dpi=170, facecolor=BG, bbox_inches="tight")
fig.savefig(out / "architecture_full.svg", facecolor=BG, bbox_inches="tight")
print("Wrote", out / "architecture_full.png")

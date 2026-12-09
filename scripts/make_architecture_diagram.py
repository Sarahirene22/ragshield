"""Draw the RAGShield architecture diagram (docs/architecture.png and .svg).

Optional helper: needs matplotlib (pip install matplotlib). The PNG and SVG are
already committed, so you only run this if you change the architecture.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BG, INK, MUTED = "#FBF9F4", "#222222", "#6B6B6B"
ACCENT, ACCENT_BG = "#7A2E1D", "#F3E1DA"
NEUTRAL_BG, NEUTRAL_EDGE = "#EFEAE0", "#B8AF9E"
DANGER = "#B3261E"

fig, ax = plt.subplots(figsize=(16, 9))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")


def box(x, y, w, h, title, sub="", kind="neutral", num=None):
    face, edge = (ACCENT_BG, ACCENT) if kind == "defense" else (NEUTRAL_BG, NEUTRAL_EDGE)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=face, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10.5,
            color=INK, fontweight="bold", linespacing=1.15)
    if sub:
        ax.text(x + w / 2, y + h * 0.2, sub, ha="center", va="center", fontsize=7.6,
                color=MUTED, style="italic")
    if num:
        ax.add_patch(plt.Circle((x + 0.02, y + h), 0.17, fc=ACCENT, ec=BG, lw=1.5, zorder=5))
        ax.text(x + 0.02, y + h, str(num), ha="center", va="center", fontsize=9,
                color="white", fontweight="bold", zorder=6)


def arrow(x1, y1, x2, y2, color=INK, style="-|>", ls="-", rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(0.4, 8.6, "RAGShield architecture", fontsize=19, fontweight="bold", color=INK)
ax.text(0.4, 8.25, "Baseline RAG (control) and the protected pipeline share ingestion and retrieval; "
        "only what happens to the retrieved text differs.", fontsize=10, color=MUTED)


def polyline(points, color=MUTED, lw=1.4, ls="-"):
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, solid_capstyle="round")
    (x1, y1), (x2, y2) = points[-2], points[-1]
    arrow(x1, y1, x2, y2, color=color, lw=lw, ls=ls)


# ---- Band 1: knowledge base ----
ax.text(0.4, 7.8, "1  BUILD THE KNOWLEDGE BASE (once)", fontsize=9.5, color=ACCENT, fontweight="bold")
ax.add_patch(FancyBboxPatch((0.4, 6.4), 2.0, 1.1, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="#FBE9E7", ec=DANGER, lw=1.6, ls="--"))
ax.text(1.4, 7.12, "Poisoned\ndocument", ha="center", va="center", fontsize=10, color=DANGER,
        fontweight="bold")
ax.text(1.4, 6.62, "hidden instruction\n(indirect injection)", ha="center", va="center",
        fontsize=7.6, color=DANGER, style="italic")
box(3.2, 6.4, 2.3, 1.1, "Documents", "PDF, TXT, DOCX, CSV\nNIST, OWASP, MITRE")
box(6.2, 6.4, 2.1, 1.1, "Extract text", "extract.py")
box(9.0, 6.4, 2.7, 1.1, "Chunk + drop noise", "chunking.py, quality.py")
box(12.4, 6.4, 3.1, 1.1, "SQLite store", "documents, chunks,\ncitation metadata")
arrow(2.4, 6.95, 3.2, 6.95, color=DANGER, ls="--", lw=1.4)
for a, b in [(5.5, 6.2), (8.3, 9.0), (11.7, 12.4)]:
    arrow(a, 6.95, b, 6.95)

# ---- Band 2: question + retrieval (shared) ----
ax.text(0.4, 5.85, "2  ANSWER A QUESTION", fontsize=9.5, color=ACCENT, fontweight="bold")
box(0.4, 3.55, 1.9, 1.0, "Question", "user input")
box(3.0, 3.55, 3.0, 1.0, "Retrieve top-k", "TF-IDF or embeddings + FAISS")
arrow(2.3, 4.05, 3.0, 4.05)
polyline([(13.95, 6.4), (13.95, 5.45), (4.5, 5.45), (4.5, 4.55)], color=MUTED)
ax.text(9.2, 5.52, "passages + file / page, for citations", fontsize=8, color=MUTED,
        style="italic", ha="center")
ax.text(4.75, 2.75, "Retrieved text is untrusted data", fontsize=8.5, color=DANGER, style="italic")

# ---- Baseline lane ----
ax.text(6.7, 4.95, "BASELINE (no defenses)", fontsize=9, color=MUTED, fontweight="bold")
box(6.7, 3.9, 3.0, 0.9, "Prompt", "passages pasted as-is\nprompt.py")
box(11.2, 3.9, 1.8, 0.9, "Local LLM", "Ollama")
box(14.0, 3.9, 1.6, 0.9, "Answer", "+ citations")
arrow(6.0, 4.35, 6.7, 4.35)
arrow(9.7, 4.35, 11.2, 4.35)
arrow(13.0, 4.35, 14.0, 4.35)

# ---- Protected lane ----
ax.text(0.4, 2.45, "3  RAGSHIELD (protected)", fontsize=9.5, color=ACCENT, fontweight="bold")
arrow(4.5, 3.55, 4.5, 2.12, color=ACCENT, lw=1.6)
ax.add_patch(FancyBboxPatch((3.2, 0.7), 12.6, 1.55, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc="none", ec=ACCENT, lw=1.0, ls=":"))
box(3.5, 0.85, 2.0, 1.25, "Detect", "score each passage\ndetector.py", "defense", 1)
box(6.0, 0.85, 2.0, 1.25, "Filter", "remove injected\nsentences only\nsanitize.py", "defense", 2)
box(8.5, 0.85, 2.2, 1.25, "Isolate", "passages as quoted\ndata, not orders\nisolation.py", "defense", 3)
box(11.2, 0.85, 1.6, 1.25, "Local LLM", "Ollama")
box(13.3, 0.85, 2.3, 1.25, "Validate output", "remove unverified\nlinks\noutput_validation.py", "defense", 4)
for a, b in [(5.5, 6.0), (8.0, 8.5), (10.7, 11.2), (12.8, 13.3)]:
    arrow(a, 1.47, b, 1.47, color=ACCENT)
ax.text(14.45, 0.5, "answer + citations + security evidence", ha="center", fontsize=8.5,
        color=ACCENT, fontweight="bold")

ax.text(0.4, 0.2, "Maroon = RAGShield defenses (modules in src/ragshield/security/), each switchable "
        "for ablation.   Grey = shared or baseline.   Red dashed = attacker.", fontsize=8.5,
        color=MUTED, style="italic")

out = Path(__file__).resolve().parents[1] / "docs"
out.mkdir(exist_ok=True)
fig.savefig(out / "architecture.png", dpi=170, facecolor=BG, bbox_inches="tight")
fig.savefig(out / "architecture.svg", facecolor=BG, bbox_inches="tight")
print("Wrote", out / "architecture.png")

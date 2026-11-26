"""Figures:  python -m jsonguard.viz"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
M135, M360 = "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def _rows(file, model):
    return json.loads((ROOT / "docs" / file).read_text())[model]["rows"]


def main():
    r1 = _rows("results_v01.json", M135)
    r2 = _rows("results_v02.json", M135)
    r3 = _rows("results_v03_135m.json", M135)
    r4 = _rows("results_v03_360m.json", M360)
    cols = [("135M prompt-only", r1, "free", "#adb5bd"), ("135M naive grammar", r1, "constrained", "#f4a261"),
            ("135M bounded grammar", r2, "bounded", "#2a9d8f"), ("135M bounded + copy bias", r3, "bounded+copy", "#8ecae6"),
            ("360M prompt-only", r4, "free", "#6c757d"), ("360M bounded grammar", r4, "bounded", "#1d3557")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, metric, title in ((axes[0], "schema_valid", "Output matches the schema"), (axes[1], "field_acc", "Field accuracy")):
        vals = [np.mean([r[m][metric] for r in rows]) for _, rows, m, _ in cols]
        bars = ax.barh(range(len(cols))[::-1], vals, color=[c for *_, c in cols])
        for b, v in zip(bars, vals):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=9.5, weight="bold")
        ax.set_yticks(range(len(cols))[::-1], [c[0] for c in cols])
        ax.set_xlim(0, 1.1)
        ax.set_title(title, loc="left", weight="bold")
    axes[1].set_yticklabels([])
    fig.suptitle("40 extraction tasks, 4 schemas: constraints fix the shape; content still depends on the model",
                 weight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "results.png", dpi=110, facecolor="white")
    plt.close(fig)

    # before/after card for one task
    i = next(k for k, r in enumerate(r1) if not r["free"]["schema_valid"] and r2[k]["bounded"]["schema_valid"]
             and r1[k]["constrained"]["tokens"] >= 95)
    task = json.loads((ROOT / "data" / "tasks.jsonl").read_text().splitlines()[i])
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    ax.axis("off")
    import textwrap

    blocks = [("TEXT", task["text"], "#333"), ("PROMPT-ONLY", r1[i]["free"]["text"], "#e63946"),
              ("NAIVE GRAMMAR", r1[i]["constrained"]["text"], "#f4a261"), ("BOUNDED GRAMMAR", r2[i]["bounded"]["text"], "#2a9d8f")]
    y = 0.97
    for label, text, col in blocks:
        ax.text(0, y, label, fontsize=9.5, weight="bold", color=col, va="top")
        for line in textwrap.wrap(text.replace("\n", " "), 125)[:2]:
            ax.text(0.17, y, line, fontsize=9, family="DejaVu Sans Mono", va="top")
            y -= 0.1
        y -= 0.06
    fig.savefig(ROOT / "docs" / "example.png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

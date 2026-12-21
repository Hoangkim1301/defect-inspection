"""Turn per-category results into a markdown table."""
from __future__ import annotations


def results_table(results: dict[str, dict[str, float]], metrics=("image_auroc", "pixel_auroc", "pro")) -> str:
    lines = ["| category | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for cat, r in results.items():
        lines.append(f"| {cat} | " + " | ".join(f"{r[m]:.3f}" for m in metrics) + " |")
    if results:
        mean = {m: sum(r[m] for r in results.values()) / len(results) for m in metrics}
        lines.append("| **mean** | " + " | ".join(f"{mean[m]:.3f}" for m in metrics) + " |")
    return "\n".join(lines)

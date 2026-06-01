"""Generate PDF evaluation report from markdown + charts."""

from __future__ import annotations

import sys
from pathlib import Path

from fpdf import FPDF


def generate_pdf(report_md: Path, charts_dir: Path, output_pdf: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AI Personal Assistants - Evaluation Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "Comparison of Open-Source (Qwen 2.5) vs Frontier (GPT-4.1-mini) assistants.")
    pdf.ln(5)

    for chart in sorted(charts_dir.glob("*.png")):
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, chart.stem.replace("_", " ").title(), ln=True)
        pdf.image(str(chart), w=180)
        pdf.ln(5)

    if report_md.exists():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Detailed Findings", ln=True)
        pdf.set_font("Helvetica", "", 9)
        text = report_md.read_text(encoding="utf-8")
        # Strip markdown image syntax for PDF text
        lines = []
        for line in text.split("\n"):
            if line.startswith("![") or line.startswith("|") or line.startswith("#"):
                continue
            if line.strip():
                # fpdf2 Helvetica is latin-1 only
                clean = line.encode("ascii", errors="replace").decode("ascii")
                lines.append(clean)
        pdf.multi_cell(0, 5, "\n".join(lines[:80]))

    pdf.output(str(output_pdf))


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    eval_dir = root / "evaluation" / "results"
    md = eval_dir / "EVALUATION_REPORT.md"
    charts = eval_dir / "charts"
    out = eval_dir / "EVALUATION_REPORT.pdf"

    if not md.exists():
        print("Run evaluation first: python -m evaluation.run_eval")
        sys.exit(1)

    generate_pdf(md, charts, out)
    print(f"PDF saved to {out}")

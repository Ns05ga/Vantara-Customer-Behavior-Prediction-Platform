"""Export docs/final_report.md and explainability charts into docs/final_report.pdf."""
from pathlib import Path
from fpdf import FPDF


def export_pdf() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    text = Path("docs/final_report.md").read_text(encoding="utf-8")
    clean_text = text.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, clean_text)

    for img in ["docs/shap_summary.png", "docs/pdp_top_features.png", "docs/architecture_diagram.png", "docs/er_diagram.png"]:
        if Path(img).exists():
            pdf.add_page()
            pdf.image(img, x=15, w=180)

    pdf.output("docs/final_report.pdf")
    print("Successfully generated docs/final_report.pdf")


if __name__ == "__main__":
    export_pdf()
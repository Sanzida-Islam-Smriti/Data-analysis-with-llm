"""PDF and Word report export."""
import io
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Inches
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table


def _rows(table):
    return [[str(c) for c in table.columns]] + table.head(25).iloc[:, :6].astype(str).values.tolist()


def pdf_report(item, meta, png=None) -> bytes:
    out, s = io.BytesIO(), getSampleStyleSheet()
    story = [Paragraph("Analytics Report", s["Title"]), Paragraph(escape(meta), s["Normal"]),
             Paragraph(escape(item["question"]), s["Heading2"])]
    story += [Paragraph(escape(line), s["Normal"]) for line in item["answer"].splitlines() if line.strip()]
    rows = _rows(item["table"])
    rows[0] = rows[0][:6]
    story.append(Table(rows, style=[("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    if png:
        story.append(Image(io.BytesIO(png), width=450, height=280))
    SimpleDocTemplate(out).build(story)
    return out.getvalue()


def word_report(item, meta, png=None) -> bytes:
    doc, out = Document(), io.BytesIO()
    doc.add_heading("Analytics Report", 0)
    doc.add_paragraph(meta)
    doc.add_heading(item["question"], 1)
    doc.add_paragraph(item["answer"])
    rows = _rows(item["table"])
    width = min(6, item["table"].shape[1])
    table = doc.add_table(rows=len(rows), cols=width, style="Light Grid Accent 1")
    for r, row in enumerate(rows):
        for c, value in enumerate(row[:width]):
            table.cell(r, c).text = value
    if png:
        doc.add_picture(io.BytesIO(png), width=Inches(6))
    doc.save(out)
    return out.getvalue()

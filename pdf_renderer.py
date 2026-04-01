import io
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _clean_lines(lines: List[str]) -> List[str]:
    return [line.strip() for line in lines if line and line.strip()]


def render_resume_pdf(resume_data: Dict[str, List[str] | str]) -> bytes:
    """Render a modern one-column resume PDF from structured section data."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Optimized Resume",
    )

    styles = getSampleStyleSheet()
    header_style = ParagraphStyle(
        "Header",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#111827"),
        spaceAfter=4,
    )
    contact_style = ParagraphStyle(
        "Contact",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#374151"),
        spaceAfter=12,
    )
    section_heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1F2937"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#111827"),
        spaceAfter=2,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=1,
    )

    story = []

    name = str(resume_data.get("name", "")).strip()
    contact_lines = _clean_lines(list(resume_data.get("contact", [])))
    summary_lines = _clean_lines(list(resume_data.get("summary", [])))
    experience_lines = _clean_lines(list(resume_data.get("experience", [])))
    project_lines = _clean_lines(list(resume_data.get("projects", [])))
    skill_lines = _clean_lines(list(resume_data.get("skills", [])))

    if name:
        story.append(Paragraph(name, header_style))
    if contact_lines:
        story.append(Paragraph(" | ".join(contact_lines), contact_style))
    elif name:
        story.append(Spacer(1, 8))

    ordered_sections = [
        ("Summary", summary_lines),
        ("Experience", experience_lines),
        ("Projects", project_lines),
        ("Skills", skill_lines),
    ]

    for section_title, lines in ordered_sections:
        if not lines:
            continue
        story.append(Paragraph(section_title, section_heading_style))
        for line in lines:
            if line.startswith("- "):
                story.append(Paragraph(line[2:].strip(), bullet_style, bulletText="•"))
            else:
                story.append(Paragraph(line, body_style))
        story.append(Spacer(1, 4))

    if not story:
        story.append(Paragraph("Optimized resume content was empty.", body_style))

    doc.build(story)
    return buffer.getvalue()

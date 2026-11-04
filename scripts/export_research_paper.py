#!/usr/bin/env python3
"""Export the Markdown research paper to editable DOCX and PDF."""

from __future__ import annotations

import argparse
import html
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "paper" / "FINAL_RESEARCH_PAPER.md"

_LATEX_COMMANDS = {
    r"\Delta": "Δ",
    r"\theta": "θ",
    r"\tau": "τ",
    r"\mathrm": "",
    r"\operatorname": "",
    r"\mathsf": "",
    r"\texttt": "",
    r"\text": "",
    r"\cdot": "·",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\le": "≤",
    r"\ge": "≥",
    r"\in": "∈",
    r"\cup": "∪",
    r"\lceil": "⌈",
    r"\rceil": "⌉",
    r"\|": "‖",
    r"\mid": "|",
    r"\ldots": "…",
}


def _normalize_math(text: str) -> str:
    normalized = text
    for command, replacement in _LATEX_COMMANDS.items():
        normalized = normalized.replace(command, replacement)
    normalized = re.sub(r"\\(?:mathrm|operatorname|mathsf|texttt|text)\{([^{}]*)\}", r"\1", normalized)
    normalized = re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", "", normalized)
    normalized = normalized.replace(r"\[", "").replace(r"\]", "")
    normalized = normalized.replace(r"\(", "").replace(r"\)", "")
    normalized = normalized.replace(r"\\", " ")
    normalized = normalized.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", normalized).strip()


def _inline_parts(text: str) -> list[tuple[str, str]]:
    text = _normalize_math(text)
    parts: list[tuple[str, str]] = []
    pattern = re.compile(r"(\[[^\]]+\]\([^)]+\)|\*\*.+?\*\*|`.+?`|\*.+?\*)")
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            parts.append(("text", text[cursor : match.start()]))
        value = match.group(0)
        if value.startswith("["):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", value).groups()
            parts.append(("text", f"{label} ({url})"))
        elif value.startswith("**"):
            parts.append(("bold", value[2:-2]))
        elif value.startswith("`"):
            parts.append(("code", value[1:-1]))
        else:
            parts.append(("italic", value[1:-1]))
        cursor = match.end()
    if cursor < len(text):
        parts.append(("text", text[cursor:]))
    return parts or [("text", text)]


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_table_separator(line: str) -> bool:
    return bool(re.fullmatch(r"\|?[\s:|-]+\|?", line)) and "-" in line


def _parse_markdown(text: str) -> list[tuple[str, Any]]:
    blocks: list[tuple[str, Any]] = []
    paragraph: list[str] = []
    code_lines: list[str] = []
    lines = text.splitlines()
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("paragraph", " ".join(line.strip() for line in paragraph)))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            flush_paragraph()
            if code_lines:
                blocks.append(("code", "\n".join(code_lines)))
                code_lines.clear()
            else:
                index += 1
                while index < len(lines) and not lines[index].startswith("```"):
                    code_lines.append(lines[index])
                    index += 1
                blocks.append(("code", "\n".join(code_lines)))
                code_lines.clear()
        elif line.startswith("|") and "|" in line[1:]:
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].startswith("|"):
                if not _is_table_separator(lines[index]):
                    table_lines.append(_table_cells(lines[index]))
                index += 1
            blocks.append(("table", table_lines))
            continue
        elif not line.strip():
            flush_paragraph()
        elif line.startswith("#"):
            flush_paragraph()
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("heading", (level, line[level:].strip())))
        elif re.match(r"^\s*[-*]\s+", line):
            flush_paragraph()
            blocks.append(("bullet", re.sub(r"^\s*[-*]\s+", "", line)))
        elif re.match(r"^\s*\d+[.)]\s+", line):
            flush_paragraph()
            blocks.append(("number", re.sub(r"^\s*\d+[.)]\s+", "", line)))
        elif line.startswith(">"):
            flush_paragraph()
            blocks.append(("quote", line.lstrip("> ").strip()))
        elif line.strip() in {"---", "***", "___"}:
            flush_paragraph()
        else:
            paragraph.append(line)
        index += 1
    flush_paragraph()
    return blocks


def _add_docx_runs(paragraph, text: str) -> None:
    for kind, value in _inline_parts(text):
        run = paragraph.add_run(value)
        run.bold = kind == "bold"
        run.italic = kind == "italic"
        if kind == "code":
            run.font.name = "Consolas"
            run.font.size = Pt(9)


def _build_docx(blocks: list[tuple[str, Any]], title: str) -> bytes:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    document.core_properties.title = title
    document.core_properties.subject = "Auditor-safe federated unlearning research"
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)

    for kind, value in blocks:
        if kind == "heading":
            level, text = value
            if level == 1:
                paragraph = document.add_paragraph(style="Title")
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                paragraph = document.add_paragraph(style=f"Heading {min(level - 1, 3)}")
            _add_docx_runs(paragraph, text)
        elif kind == "paragraph":
            _add_docx_runs(document.add_paragraph(), value)
        elif kind == "quote":
            paragraph = document.add_paragraph(style="Quote")
            _add_docx_runs(paragraph, value)
        elif kind == "bullet":
            _add_docx_runs(document.add_paragraph(style="List Bullet"), value)
        elif kind == "number":
            _add_docx_runs(document.add_paragraph(style="List Number"), value)
        elif kind == "code":
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.2)
            for line_index, line in enumerate(value.splitlines()):
                if line_index:
                    paragraph.add_run().add_break()
                run = paragraph.add_run(line)
                run.font.name = "Consolas"
                run.font.size = Pt(8)
        elif kind == "table":
            rows = value
            if not rows:
                continue
            table = document.add_table(rows=0, cols=len(rows[0]))
            table.style = "Light Shading Accent 1"
            for row_index, cells in enumerate(rows):
                row = table.add_row()
                for cell, text in zip(row.cells, cells):
                    _add_docx_runs(cell.paragraphs[0], text)
                    if row_index == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _register_pdf_font() -> str:
    candidates = (
        (
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/ariali.ttf"),
            Path("C:/Windows/Fonts/arialbi.ttf"),
        ),
        (
            Path("C:/Windows/Fonts/calibri.ttf"),
            Path("C:/Windows/Fonts/calibrib.ttf"),
            Path("C:/Windows/Fonts/calibrii.ttf"),
            Path("C:/Windows/Fonts/calibriz.ttf"),
        ),
    )
    for normal, bold, italic, bold_italic in candidates:
        if normal.exists():
            pdfmetrics.registerFont(TTFont("ResearchFont", str(normal)))
            if bold.exists() and italic.exists() and bold_italic.exists():
                pdfmetrics.registerFont(
                    TTFont("ResearchFont-Bold", str(bold))
                )
                pdfmetrics.registerFont(
                    TTFont("ResearchFont-Italic", str(italic))
                )
                pdfmetrics.registerFont(
                    TTFont("ResearchFont-BoldItalic", str(bold_italic))
                )
                pdfmetrics.registerFontFamily(
                    "ResearchFont",
                    normal="ResearchFont",
                    bold="ResearchFont-Bold",
                    italic="ResearchFont-Italic",
                    boldItalic="ResearchFont-BoldItalic",
                )
            return "ResearchFont"
    return "Helvetica"


def _reportlab_markup(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    escaped = html.escape(_normalize_math(text), quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', escaped)
    return escaped


def _build_pdf(blocks: list[tuple[str, Any]], title: str) -> bytes:
    font = _register_pdf_font()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ResearchTitle",
            parent=styles["Title"],
            fontName=font,
            fontSize=20,
            leading=25,
            alignment=TA_CENTER,
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchBody",
            parent=styles["BodyText"],
            fontName=font,
            fontSize=9,
            leading=12,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchSmall",
            parent=styles["BodyText"],
            fontName=font,
            fontSize=7,
            leading=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchQuote",
            parent=styles["BodyText"],
            fontName=font,
            fontSize=9,
            leading=12,
            leftIndent=18,
            textColor=colors.HexColor("#40566d"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchHeading1",
            parent=styles["Heading1"],
            fontName=font,
            fontSize=16,
            leading=19,
            textColor=colors.HexColor("#17365d"),
            spaceBefore=12,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchHeading2",
            parent=styles["Heading2"],
            fontName=font,
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#1f4e79"),
            spaceBefore=9,
            spaceAfter=5,
        )
    )
    story = []
    for kind, value in blocks:
        if kind == "heading":
            level, text = value
            style = (
                styles["ResearchTitle"]
                if level == 1
                else styles["ResearchHeading1"]
                if level == 2
                else styles["ResearchHeading2"]
            )
            story.append(Paragraph(_reportlab_markup(text), style))
        elif kind == "paragraph":
            story.append(Paragraph(_reportlab_markup(value), styles["ResearchBody"]))
        elif kind == "quote":
            story.append(Paragraph(_reportlab_markup(value), styles["ResearchQuote"]))
        elif kind in {"bullet", "number"}:
            bullet = "•" if kind == "bullet" else "–"
            story.append(
                Paragraph(
                    _reportlab_markup(value),
                    styles["ResearchBody"],
                    bulletText=bullet,
                )
            )
        elif kind == "code":
            story.append(
                Preformatted(
                    html.escape(_normalize_math(value)),
                    ParagraphStyle(
                        name="ResearchCode",
                        fontName="Courier",
                        fontSize=7,
                        leading=8.5,
                        leftIndent=10,
                    ),
                )
            )
            story.append(Spacer(1, 5))
        elif kind == "table" and value:
            table_data = [
                [
                    Paragraph(_reportlab_markup(cell), styles["ResearchSmall"])
                    for cell in row
                ]
                for row in value
            ]
            column_count = len(value[0])
            available_width = A4[0] - 1.3 * inch
            table = Table(
                table_data,
                colWidths=[available_width / column_count] * column_count,
                repeatRows=1,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9eaf7")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17365d")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9aa9b5")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 8))

    output = io.BytesIO()

    def draw_page(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor("#667788"))
        canvas.drawString(0.65 * inch, 0.42 * inch, title[:100])
        canvas.drawRightString(A4[0] - 0.65 * inch, 0.42 * inch, str(document.page))
        canvas.restoreState()

    pdf = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.7 * inch,
        title=title,
        author="Auditor-Safe Federated Unlearning project",
    )
    pdf.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--docx",
        type=Path,
        default=PROJECT_ROOT / "paper" / "FINAL_RESEARCH_PAPER.docx",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=PROJECT_ROOT / "paper" / "FINAL_RESEARCH_PAPER.pdf",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing exports after both new documents are generated",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    docx_path = args.docx.resolve()
    pdf_path = args.pdf.resolve()
    if not source.is_file():
        parser.error(f"Paper source does not exist: {source}")
    if docx_path == pdf_path:
        parser.error("DOCX and PDF output paths must differ")
    if not args.overwrite and (docx_path.exists() or pdf_path.exists()):
        parser.error("Refusing to overwrite an existing export")

    blocks = _parse_markdown(source.read_text(encoding="utf-8"))
    title = next(
        (value[1] for kind, value in blocks if kind == "heading" and value[0] == 1),
        source.stem,
    )
    docx_bytes = _build_docx(blocks, title)
    pdf_bytes = _build_pdf(blocks, title)
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        temporary_paths = []
        try:
            for path, content in (
                (docx_path, docx_bytes),
                (pdf_path, pdf_bytes),
            ):
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
                )
                temporary_path = Path(temporary_name)
                temporary_paths.append(temporary_path)
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(content)
            os.replace(temporary_paths[0], docx_path)
            os.replace(temporary_paths[1], pdf_path)
        finally:
            for temporary_path in temporary_paths:
                temporary_path.unlink(missing_ok=True)
    else:
        with docx_path.open("xb") as stream:
            stream.write(docx_bytes)
        try:
            with pdf_path.open("xb") as stream:
                stream.write(pdf_bytes)
        except Exception:
            docx_path.unlink()
            raise
    print(f"DOCX: {docx_path}")
    print(f"PDF:  {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

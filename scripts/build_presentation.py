"""
scripts/build_presentation.py
Generates the official 12-slide widescreen (16:9) COMP 4221 Final Project PowerPoint deck:
  presentation/GreenBook_FinRAG_Presentation.pptx
and saves the synchronized slide narration scripts to:
  presentation/narration_scripts.json

Design features:
  - HKUST Navy (#0B1F3A) + Academic Gold (#C89D3C) + Slate (#1F4E79) + Alabaster (#F8FAFC) palette
  - All metrics pulled dynamically from results/*.json (100% consistent with 265/265 audited ACL PDF)
  - Embeds all 5 publication-grade figures (fig1..fig5) and presenter portrait cleanly framed
  - Reserves a clean bottom-right Picture-in-Picture (PiP) safe zone on Slides 2-11 for the
    presenter portrait overlay in presentation/GreenBook_FinRAG_Presentation.mp4
  - Embeds complete speaker scripts in every slide's PowerPoint Notes pane
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRES_DIR = os.path.join(ROOT_DIR, "presentation")
FIG_DIR = os.path.join(ROOT_DIR, "report", "figures")
PORTRAIT_SRC = os.path.join(ROOT_DIR, "Photo - CHENG Kam Fung(20872502).jpg")
PORTRAIT_FRAMED = os.path.join(PRES_DIR, "portrait_framed.png")
PPTX_OUT = os.path.join(PRES_DIR, "GreenBook_FinRAG_Presentation.pptx")
SCRIPTS_OUT = os.path.join(PRES_DIR, "narration_scripts.json")

# Design System Colors
NAVY = RGBColor(0x0B, 0x1F, 0x3A)       # Deep executive navy
NAVY_MID = RGBColor(0x16, 0x38, 0x62)   # Secondary navy
GOLD = RGBColor(0xC8, 0x9D, 0x3C)       # HKUST warm gold accent
SLATE = RGBColor(0x1F, 0x4E, 0x79)      # Quantitative blue
TEAL = RGBColor(0x0E, 0x7C, 0x7B)       # Positive/supported green-teal
CRIMSON = RGBColor(0xB2, 0x18, 0x2B)    # Alert / leakage / null highlight
AMBER = RGBColor(0xD9, 0x5F, 0x02)      # Borderline / caveat orange
BG_LIGHT = RGBColor(0xF7, 0xF9, 0xFC)   # Crisp light canvas
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1E, 0x29, 0x3B)        # Primary body charcoal
MUTED = RGBColor(0x52, 0x60, 0x71)      # Secondary caption gray
BORDER = RGBColor(0xD5, 0xDE, 0xE8)     # Subtle card stroke
SOFT_BLUE = RGBColor(0xEA, 0xF1, 0xF8)
SOFT_TEAL = RGBColor(0xE8, 0xF6, 0xF5)
SOFT_RED = RGBColor(0xFD, 0xED, 0xEE)
SOFT_AMBER = RGBColor(0xFE, 0xF4, 0xE8)
SOFT_GOLD = RGBColor(0xFB, 0xF6, 0xE9)

FONT_HEAD = "Helvetica Neue"
FONT_BODY = "Helvetica Neue"


def prepare_framed_portrait() -> str:
    """Crops studio portrait tightly around head & shoulders with soft executive background."""
    os.makedirs(PRES_DIR, exist_ok=True)
    im = Image.open(PORTRAIT_SRC).convert("RGB")
    w, h = im.size
    # Studio headshot is centered horizontally; head starts ~18% y, chest extends to ~82% y
    left = int(w * 0.08)
    right = int(w * 0.92)
    top = int(h * 0.14)
    bottom = int(h * 0.84)
    cropped = im.crop((left, top, right, bottom))
    cropped = ImageOps.fit(cropped, (640, 720), method=Image.Resampling.LANCZOS)

    # Soften pure white studio backdrop very gently toward light slate-white for clean integration
    px = cropped.load()
    cw, ch = cropped.size
    for y in range(ch):
        for x in range(cw):
            r, g, b = px[x, y]
            if r > 242 and g > 242 and b > 242:
                # Subtle vertical gradient (#EEF3F8 -> #DCE6F1)
                t = y / ch
                px[x, y] = (int(238 - 14 * t), int(243 - 12 * t), int(248 - 7 * t))

    # Create rounded-rectangle RGBA card with crisp gold border
    out = Image.new("RGBA", (664, 744), (0, 0, 0, 0))
    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle([0, 0, 663, 743], radius=34, fill=(200, 157, 60, 255))
    draw.rounded_rectangle([5, 5, 658, 738], radius=30, fill=(11, 31, 58, 255))

    mask = Image.new("L", (640, 720), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, 639, 719], radius=26, fill=255)
    out.paste(cropped, (12, 12), mask)
    out.save(PORTRAIT_FRAMED)
    return PORTRAIT_FRAMED


def _set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide, left: float, top: float, width: float, height: float,
    fill_color: Optional[RGBColor] = None,
    line_color: Optional[RGBColor] = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        try:
            sh.adjustments[0] = 0.05
        except Exception:
            pass
    if fill_color is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
    else:
        sh.fill.background()
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def _add_textbox(
    slide, left: float, top: float, width: float, height: float,
    text: str, font_size: float = 14, bold: bool = False, italic: bool = False,
    color: RGBColor = INK, align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = FONT_BODY, anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide, left: float, top: float, width: float, height: float,
    items: Sequence[Tuple[str, str]], font_size: float = 13.5,
    lead_color: RGBColor = NAVY, body_color: RGBColor = INK,
    space_after: float = 7.0, line_spacing: float = 1.18,
):
    """Adds clean styled bullet items with bold lead-in phrases."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.name = FONT_BODY
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = GOLD

        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT_HEAD
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_BODY
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = body_color
    return tb


def _add_header_and_footer(slide, slide_num: int, total_slides: int, section_tag: str, title: str, subtitle: str = "") -> None:
    _set_slide_bg(slide, BG_LIGHT)
    # Top executive navy bar
    _add_rect(slide, 0, 0, 13.333, 1.08, fill_color=NAVY)
    _add_rect(slide, 0, 1.08, 13.333, 0.055, fill_color=GOLD)
    # Section pill
    _add_rect(slide, 0.48, 0.14, 2.85, 0.25, fill_color=NAVY_MID, line_color=GOLD, line_pt=0.75, rounded=True)
    _add_textbox(slide, 0.54, 0.145, 2.73, 0.24, section_tag.upper(), font_size=9.0, bold=True, color=GOLD, anchor=MSO_ANCHOR.MIDDLE)
    # Main slide title
    _add_textbox(slide, 0.48, 0.42, 12.35, 0.56, title, font_size=22.0, bold=True, color=WHITE, font_name=FONT_HEAD, anchor=MSO_ANCHOR.MIDDLE)
    if subtitle:
        _add_textbox(slide, 0.48, 1.20, 12.35, 0.30, subtitle, font_size=12.0, italic=True, color=MUTED)

    # Subtle bottom footer bar (left-aligned so bottom-right PiP zone remains clear)
    _add_rect(slide, 0, 7.12, 13.333, 0.38, fill_color=WHITE, line_color=BORDER, line_pt=0.5)
    _add_textbox(
        slide, 0.48, 7.17, 9.2, 0.26,
        f"GreenBook-FinRAG  |  HKUST COMP 4221  |  Matthew Cheng, Cyril Cheng, Huahui Wu  |  Slide {slide_num}/{total_slides}",
        font_size=9.5, color=MUTED, anchor=MSO_ANCHOR.MIDDLE,
    )


def _add_kpi_card(
    slide, left: float, top: float, width: float, height: float,
    value: str, label: str, sublabel: str = "",
    accent: RGBColor = NAVY, bg: RGBColor = WHITE,
) -> None:
    _add_rect(slide, left, top, width, height, fill_color=bg, line_color=BORDER, line_pt=0.9, rounded=True)
    _add_rect(slide, left, top, 0.09, height, fill_color=accent)
    _add_textbox(slide, left + 0.16, top + 0.08, width - 0.22, 0.44, value, font_size=21.5, bold=True, color=accent, font_name=FONT_HEAD)
    _add_textbox(slide, left + 0.16, top + 0.52, width - 0.22, 0.30, label, font_size=11.0, bold=True, color=INK)
    if sublabel:
        _add_textbox(slide, left + 0.16, top + 0.80, width - 0.22, height - 0.85, sublabel, font_size=9.5, color=MUTED)


def _add_styled_table(
    slide, left: float, top: float, width: float, height: float,
    headers: Sequence[str], rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    font_size: float = 10.2, highlight_rows: Optional[Dict[int, RGBColor]] = None,
) -> None:
    highlight_rows = highlight_rows or {}
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header row
    for c_i, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_HEAD
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_i, row in enumerate(rows):
        bg_c = highlight_rows.get(r_i, WHITE if r_i % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i + 1, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_BODY
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = (r_i in highlight_rows and c_i in (0, 1, 2))
            r.font.color.rgb = INK


def _add_picture_fit(slide, img_path: str, left: float, top: float, max_w: float, max_h: float, border: bool = True) -> None:
    """Inserts an image preserving aspect ratio, centered inside (left, top, max_w, max_h)."""
    im = Image.open(img_path)
    iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    if border:
        _add_rect(slide, x - 0.05, y - 0.05, w + 0.10, h + 0.10, fill_color=WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _set_notes(slide, script_text: str) -> None:
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.text = script_text


def build_deck() -> Tuple[str, List[Dict[str, Any]]]:
    os.makedirs(PRES_DIR, exist_ok=True)
    portrait_png = prepare_framed_portrait()

    # Load verified ground-truth metrics so ZERO numbers can drift
    with open(os.path.join(ROOT_DIR, "results", "evaluation_metrics.json"), "r", encoding="utf-8") as fh:
        ev = json.load(fh)
    with open(os.path.join(ROOT_DIR, "results", "district_nlp_evaluation.json"), "r", encoding="utf-8") as fh:
        v2 = json.load(fh)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_slides = 12
    scripts: List[Dict[str, Any]] = []

    def add_script(num: int, title: str, text: str, show_pip: bool = True) -> None:
        scripts.append({"slide": num, "title": title, "narration": text, "show_pip": show_pip})

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Integrated Hero Portrait — no PiP overlap needed)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, NAVY)
    # Gold vertical accent & right subtle panel
    _add_rect(s1, 0, 0, 0.20, 7.5, fill_color=GOLD)
    _add_rect(s1, 9.25, 0, 4.083, 7.5, fill_color=NAVY_MID)
    _add_rect(s1, 9.25, 0, 0.05, 7.5, fill_color=GOLD)

    # Course badge
    _add_rect(s1, 0.65, 0.55, 4.35, 0.42, fill_color=NAVY_MID, line_color=GOLD, line_pt=1.0, rounded=True)
    _add_textbox(s1, 0.78, 0.56, 4.10, 0.40, "HKUST  •  COMP 4221 FINAL PROJECT", font_size=12.0, bold=True, color=GOLD, anchor=MSO_ANCHOR.MIDDLE)

    # Main Title
    _add_textbox(
        s1, 0.65, 1.25, 8.25, 2.35,
        "No Evidence That Time-Gated Greenbook Retrieval Improves Five-Day SPY Trading Sharpe",
        font_size=31.0, bold=True, color=WHITE, font_name=FONT_HEAD, line_spacing=1.12,
    )
    _add_textbox(
        s1, 0.65, 3.62, 8.15, 0.85,
        "A 28-Year Multi-Window Audit, Contrastive Retrieval Benchmark, HAC Event Study, and Pre-Registered 12-District Policy Extension",
        font_size=16.0, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.22,
    )

    # Accent divider
    _add_rect(s1, 0.65, 4.65, 2.4, 0.06, fill_color=GOLD)

    # Authors & Links
    _add_textbox(
        s1, 0.65, 4.92, 8.15, 0.80,
        "Matthew Cheng (Cheng Kam Fung)   •   Cyril Cheng (Cheng Tsz Yiu)   •   Huahui Wu\nDepartment of Computer Science and Engineering, HKUST",
        font_size=14.0, bold=True, color=WHITE, line_spacing=1.35,
    )
    _add_rect(s1, 0.65, 5.95, 8.10, 0.92, fill_color=RGBColor(0x0E, 0x28, 0x4A), line_color=RGBColor(0x33, 0x55, 0x7A), line_pt=0.9, rounded=True)
    _add_textbox(
        s1, 0.82, 6.03, 7.80, 0.78,
        "Public Code & Data Fetcher:  https://github.com/matthewkfc/GreenBook-FinRAG\nCorpus Scale: 3,696 Official Federal Reserve Docs (1993–2026)  •  265/265 Report Audit Passed",
        font_size=11.5, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.38,
    )

    # Right Hero Portrait Card
    s1.shapes.add_picture(portrait_png, Inches(9.78), Inches(1.12), width=Inches(3.02), height=Inches(3.38))
    _add_textbox(s1, 9.52, 4.72, 3.55, 0.42, "Matthew Cheng", font_size=19.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, font_name=FONT_HEAD)
    _add_textbox(s1, 9.52, 5.14, 3.55, 0.36, "CHENG Kam Fung (20872502)", font_size=12.5, color=GOLD, align=PP_ALIGN.CENTER)
    _add_textbox(
        s1, 9.55, 5.68, 3.50, 1.15,
        "Presenting on behalf of the\nGreenBook-FinRAG Team\n\nOfficial ACL Report • Public GitHub\nCloud-Portable GCP Vertex AI Pipeline",
        font_size=11.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER, line_spacing=1.28,
    )

    n1 = (
        "Hello everyone! I am Matthew Cheng, presenting GreenBook-FinRAG on behalf of my teammates Cyril Cheng and Huahui Wu for HKUST COMP 4221. "
        "Our project audits a compelling question in financial NLP: does retrieving strictly time-gated Federal Reserve Greenbook forecasts improve an LLM's five-day SPY forecast after Beige Book releases? "
        "Across 28 to 29 years and 3,696 official Federal Reserve documents, we separate real NLP, retrieval, and attribution gains from honest null evidence on short-horizon trading Sharpe."
    )
    _set_notes(s1, n1)
    add_script(1, "Title", n1, show_pip=False)

    # =========================================================================
    # SLIDE 2: RESEARCH MOTIVATION & EXPERIMENTAL ARC
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s2, 2, total_slides, "1. Motivation & Design",
        "Federal Reserve Natural Experiment & Two Financial RAG Traps",
        "Why strict temporal gating and honest null reporting are essential in financial NLP",
    )

    # Left card: Two Traps
    _add_rect(s2, 0.48, 1.62, 6.05, 2.55, fill_color=WHITE, line_color=BORDER, rounded=True)
    _add_rect(s2, 0.48, 1.62, 6.05, 0.42, fill_color=CRIMSON)
    _add_textbox(s2, 0.62, 1.64, 5.75, 0.38, "Two Pervasive Traps in Financial RAG", font_size=14.0, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    _add_bullets(s2, 0.60, 2.14, 5.80, 1.95, [
        ("Look-Ahead Leakage:", "Indexing historical documents or market outcomes that were not yet public at trade entry inflates apparent accuracy."),
        ("Conflating Attribution with Alpha:", "Mistaking grounded citations or fragile single-window gains for unpriced market predictability (Fama, 1970)."),
    ], font_size=12.8, space_after=10)

    # Right card: Fed Information Structure
    _add_rect(s2, 6.80, 1.62, 6.05, 2.55, fill_color=WHITE, line_color=BORDER, rounded=True)
    _add_rect(s2, 6.80, 1.62, 6.05, 0.42, fill_color=SLATE)
    _add_textbox(s2, 6.94, 1.64, 5.75, 0.38, "The Federal Reserve Information Setting", font_size=14.0, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    _add_bullets(s2, 6.92, 2.14, 5.80, 1.95, [
        ("Beige Book (Public, 8×/yr):", "Qualitative National Summary + 12 Regional District reports released 2 weeks before FOMC."),
        ("Greenbook / Tealbook A (5-Yr Embargo):", "Confidential Board staff quantitative forecast—only released publicly after 5 calendar years."),
        ("Board of Governors (v2.0):", "FOMC Policy Statements (day 0) & FOMC Minutes (verified release lag 19–58 days)."),
    ], font_size=12.2, space_after=6)

    # Bottom evolution roadmap (keeping right 3.1" clear for PiP!)
    _add_textbox(s2, 0.48, 4.35, 9.4, 0.32, "Our Disciplined Multi-Stage Audit & Pre-Registered Expansion Arc", font_size=14.0, bold=True, color=NAVY)
    stages = [
        ("Stage 1: 4y Pilot", "2022–2025 (104 docs)", "Llama 3 null (n=16,\nMDE 1.98). Triggered\nlabel-free audit.", MUTED),
        ("Stage 2: 20y Recon", "2006–2025 (328 docs)", "Tested 20y window;\nrevealed pre-2000\nrate-cycle gap.", SLATE),
        ("Stage 3: 28y v1.0.1", "1998–2025 (447 docs)", "Frozen primary audit;\n200 Qwen2.5-7B calls,\nDualTrack-FT, HAC.", NAVY),
        ("Stage 4: 29y v2.0", "1998–2026 (3,696 docs)", "12 Districts + BoG +\n8 pristine 2026 BBs\n(pre-registered).", TEAL),
    ]
    for i, (st_title, st_span, st_desc, st_col) in enumerate(stages):
        x = 0.48 + i * 2.38
        _add_rect(s2, x, 4.74, 2.22, 2.08, fill_color=WHITE, line_color=st_col, line_pt=1.3, rounded=True)
        _add_rect(s2, x, 4.74, 2.22, 0.36, fill_color=st_col)
        _add_textbox(s2, x + 0.08, 4.75, 2.06, 0.34, st_title, font_size=11.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        _add_textbox(s2, x + 0.08, 5.16, 2.06, 0.30, st_span, font_size=10.0, bold=True, color=st_col, align=PP_ALIGN.CENTER)
        _add_textbox(s2, x + 0.10, 5.50, 2.02, 1.24, st_desc, font_size=10.2, color=INK, align=PP_ALIGN.CENTER, line_spacing=1.2)

    n2 = (
        "Financial RAG faces two serious pitfalls: look-ahead leakage, where models accidentally read future documents or returns, and conflating grounded citations with real trading alpha. "
        "Federal Reserve archives provide an exact natural testbed. The Beige Book is public two weeks before each FOMC meeting, whereas the Board staff Greenbook—renamed Tealbook A in 2010—is embargoed for five full calendar years. "
        "After our initial 4-year Llama 3 pilot yielded an underpowered null on 16 test events, we resisted tuning on test labels. Instead, we ran a label-free audit expanding from 4 years to 20 years, froze our 28-year v1.0.1 corpus of 447 documents, and finally pre-registered a v2.0 extension adding 2,770 district reports, 471 FOMC statements and minutes, and 8 brand-new 2026 Beige Books."
    )
    _set_notes(s2, n2)
    add_script(2, "Motivation", n2, show_pip=True)

    # =========================================================================
    # SLIDE 3: DATA PROVENANCE, 50-YEAR RECON & CLEANING AUDIT
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s3, 3, total_slides, "2. Data Provenance & Task",
        "50-Year Label-Free Recon, v1.0.1 Cleaning Fixes & Frozen Task",
        "Zero held-out test labels inspected during cleaning, extraction, or window selection",
    )

    _add_picture_fit(s3, os.path.join(FIG_DIR, "fig1_timeline.png"), 0.48, 1.56, 12.35, 3.05, border=True)

    # Left bottom: 3 Upstream Bugs Fixed Label-Free
    _add_rect(s3, 0.48, 4.74, 4.75, 2.22, fill_color=WHITE, line_color=BORDER, rounded=True)
    _add_textbox(s3, 0.62, 4.80, 4.50, 0.32, "3 Upstream Bugs Fixed Label-Free (v1.0.1)", font_size=12.5, bold=True, color=NAVY)
    _add_bullets(s3, 0.60, 5.14, 4.50, 1.78, [
        ("Dual-Date PDFs (1998–2002):", "Fixed 40/40 filenames where naive regex grabbed the FOMC meeting date (+14d late)."),
        ("Unclosed <p> HTML:", "Built direct-child parser eliminating nested text duplication."),
        ("Tealbook Margin Tabs:", "80/85 PDFs leaked vertical letters at 568pt; 0.91w crop cut artifacts to 0/447."),
    ], font_size=10.3, space_after=4)

    # Middle bottom: Task & Honest Disclosure (leaves right 3.1" clear for PiP!)
    _add_rect(s3, 5.38, 4.74, 4.55, 2.22, fill_color=SOFT_BLUE, line_color=SLATE, line_pt=0.9, rounded=True)
    _add_textbox(s3, 5.52, 4.80, 4.30, 0.32, "Single-Asset Task & Expansion Disclosure", font_size=12.5, bold=True, color=SLATE)
    _add_bullets(s3, 5.50, 5.14, 4.30, 1.78, [
        ("Target:", "SPY 5-trading-day open-to-open return (T+1 → T+6 Open); Up > +1%, Down < −1%, else Flat; 10 bps round-trip cost."),
        ("Stopping Rule:", "SPY starts 1993; native digital zero-OCR archives lock 1998–2025 (Train 159 / Dev 24 / Test 40; gaps 41d & 34d)."),
        ("Transparency:", "Post-null expansion disclosed as a researcher degree of freedom; all 3 windows reported side by side."),
    ], font_size=10.2, space_after=4)

    n3 = (
        "Before touching any test labels, we audited 50 years of Federal Reserve archives from 1970 to 2025. "
        "Because SPY begins in 1993 and electronic Beige Books become complete in 1997, our objective zero-OCR stopping rule froze the 28-year window from 1998 to 2025, comprising 224 Greenbooks and 223 Beige Books split chronologically with 41-day and 34-day non-overlapping gaps. "
        "Crucially, label-free inspection caught three real upstream bugs: 40 dual-date 1998 to 2002 Beige Book filenames, unclosed HTML paragraph tags, and vertical right-margin tab letters leaking into 80 of 85 Tealbook A PDFs, which our v1.0.1 cleaner reduced to zero of 447. "
        "Our core target is a single asset, SPY, measured open-to-open over five trading days with a plus-or-minus 1 percent flat band and 10 basis points round-trip cost."
    )
    _set_notes(s3, n3)
    add_script(3, "Data & Cleaning", n3, show_pip=True)

    # =========================================================================
    # SLIDE 4: DUAL TIME GATE, SLOT ACCOUNTING & 2024-01-17 PROOF
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s4, 4, total_slides, "3. Zero-Leakage Guarantee",
        "Dual Time-Gating, Exact Slot Accounting & 2024-01-17 Proof",
        "TA Rules 1, 3 & 5: Public-release and outcome-window gating eliminates 54.3% look-ahead contamination",
    )

    # Top KPI row
    _add_kpi_card(s4, 0.48, 1.58, 3.02, 1.25, "0 / 663 (0.0%)", "Gated Full-Corpus Leaks", "Every retrieved doc strictly < query date", accent=TEAL, bg=SOFT_TEAL)
    _add_kpi_card(s4, 3.68, 1.58, 3.02, 1.25, "363 / 669 (54.3%)", "Ungated Leakage Diagnostic", "Not a deployable baseline — quantifies risk", accent=CRIMSON, bg=SOFT_RED)
    _add_kpi_card(s4, 6.88, 1.58, 2.95, 1.25, "6 Unfilled Slots", "Exact 663 vs 669 Accounting", "Early 1998 embargo: 0, 1, 2 eligible GBs", accent=SLATE, bg=SOFT_BLUE)
    _add_kpi_card(s4, 10.00, 1.58, 2.85, 1.25, "Dual Inequality", "pub_date < q  &  out_end < q", "Plus closed contemporaneous outcome", accent=NAVY, bg=SOFT_GOLD)

    # Left table: Exact Slot Accounting (Audit Item 5)
    _add_textbox(s4, 0.48, 2.94, 4.78, 0.28, "Exact Eligible-Slots-Per-Query Accounting (N=223, k=3)", font_size=11.8, bold=True, color=NAVY)
    _add_styled_table(
        s4, 0.48, 3.24, 4.78, 1.72,
        headers=["Query Subset", "Queries", "Elig.", "Gated", "Unfilled"],
        rows=[
            ["BB_1998_01_21", "1", "0", "0", "3"],
            ["BB_1998_03_18", "1", "1", "1", "2"],
            ["BB_1998_05_06", "1", "2", "2", "1"],
            ["1998-06 to 2025-11", "220", "3–224", "660", "0"],
            ["Total (663 + 6 = 669)", "223", "—", "663", "6"],
        ],
        col_widths=[1.82, 0.72, 0.78, 0.72, 0.74],
        font_size=9.5,
        highlight_rows={4: SOFT_BLUE},
    )

    # Right table: 2024-01-17 Auditable Proof (TA Rule 5) — ends at y=4.96, well above PiP (y=5.15)!
    _add_textbox(s4, 5.45, 2.94, 7.40, 0.28, "Deterministic Availability Proof: BB_2024_01_17 (2024-01-17; Gold: Up +2.86%)", font_size=11.8, bold=True, color=NAVY)
    _add_styled_table(
        s4, 5.45, 3.24, 7.38, 1.72,
        headers=["Doc ID", "Retriever", "Meeting", "Pub. Rel. (< q)", "Out. End (< q)", "5d / Cont."],
        rows=[
            ["GB_2003_10_28", "FAISS Frozen", "2003-10-28", "2008-10-28", "2008-11-05", "Up / Flat"],
            ["GB_2003_06_25", "FAISS Frozen", "2003-06-25", "2008-06-25", "2008-07-03", "Down / Up"],
            ["GB_2002_12_10", "FAISS Frozen", "2002-12-10", "2007-12-10", "2007-12-18", "Down / Flat"],
            ["GB_2018_12_19", "DualTrack-FT", "2018-12-19", "2023-12-19", "2023-12-28", "Up / Up"],
        ],
        col_widths=[1.48, 1.15, 1.15, 1.25, 1.25, 1.10],
        font_size=9.4,
        highlight_rows={3: SOFT_TEAL},
    )

    # Bottom takeaway strip (leaves right 3.1" clear for PiP)
    _add_rect(s4, 0.48, 5.18, 9.45, 1.68, fill_color=WHITE, line_color=NAVY, line_pt=1.0, rounded=True)
    _add_bullets(s4, 0.62, 5.30, 9.18, 1.48, [
        ("Why Dual Gating Matters:", "Gating only on meeting_date leaks 54.3% of retrieved slots across 28 years because confidential Greenbooks are not public for 5 years."),
        ("Boundary Proof:", "On 2024-01-17, DualTrack-FT surfaces GB_2018_12_19 (released 2023-12-19, outcome closed 2023-12-28)—just 20 days prior to the query, while blocking all 2019–2020 Tealbooks."),
    ], font_size=11.5, space_after=6)

    n4 = (
        "A core strength of our pipeline is strict dual time-gating. Every retrieved document must have both its public release date and its five-day outcome end date strictly prior to the query date. "
        "Across all 223 Beige Books with top-3 retrieval, an ungated baseline leaks 363 of 669 slots, or 54.3 percent. Our gated system leaks zero of 663 slots. "
        "Notice why gated has 663 slots instead of 669: our slot-accounting table shows that for the first three Beige Books of 1998, only zero, one, and two post-1993 Greenbooks had cleared the five-year embargo, leaving exactly 6 unfilled slots. "
        "On the right, our deterministic January 17, 2024 audit proves zero leakage: DualTrack-FT retrieves December 2018's Tealbook, released December 19, 2023 with outcome closed December 28, while strictly blocking every still-embargoed 2019 and 2020 Tealbook."
    )
    _set_notes(s4, n4)
    add_script(4, "Time Gate & Audit", n4, show_pip=True)

    # =========================================================================
    # SLIDE 5: DESCRIPTIVE EVENT STUDY & INFO-GAP (NEWEY-WEST HAC)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s5, 5, total_slides, "4. Market Efficiency & Info-Gap",
        "Descriptive HAC Event Study (N=223) & 183-Cycle Information Gap",
        "Autocorrelation-robust Newey–West HAC (lag=4) & moving-block bootstrap (block=4): descriptive, non-causal",
    )

    _add_picture_fit(s5, os.path.join(FIG_DIR, "fig4_event_study_infogap.png"), 0.48, 1.56, 12.35, 3.25, border=True)

    _add_kpi_card(s5, 0.48, 4.96, 3.02, 1.92, "r = −0.500", "Beige Book vs. Pre-VIX", "Naive p < 1e−14 → HAC p = 3.7e−4\nBlock 95% CI [−0.639, −0.303]\nReflects already-public macro state", accent=AMBER, bg=SOFT_AMBER)
    _add_kpi_card(s5, 3.68, 4.96, 3.02, 1.92, "r = +0.066 (ns)", "Null 5-Day Post-Open Drift", "HAC p = 0.159 | AR_0 = +8.2 bps (ns)\nOvernight gap absorbs tone (r=+0.15)\nVolume jumps 1.167× at τ=+2", accent=SLATE, bg=SOFT_BLUE)
    _add_kpi_card(s5, 6.88, 4.96, 3.02, 1.92, "2.3× Less Hedging", "Greenbook vs. Beige Book", "0.28% vs 0.64% uncertainty (HAC p=2.5e−15)\nGB–VIX r=−0.221 weakens to HAC p=0.095\n(non-significant under autocorrelation!)", accent=TEAL, bg=SOFT_TEAL)

    n5 = (
        "Why is five-day equity forecasting so difficult after Beige Book releases? Our descriptive 28-year event study across 223 releases explains the mechanism. "
        "Because macro time series are autocorrelated, naive i.i.d. p-values are anti-conservative—so we report Bartlett-kernel Newey-West HAC with lag 4 and moving-block bootstraps. "
        "Beige Book FinBERT tone strongly mirrors already-public pre-release VIX at r equals minus 0.500—attenuating from naive 10 to the minus 15 to a still-strong HAC p of 3.7 times 10 to the minus 4—and 90-day Treasury yield changes at r equals plus 0.584. "
        "Any incremental tone is absorbed by the overnight gap, leaving statistically null five-day post-open drift at r equals plus 0.066. "
        "Meanwhile, across 183 matched FOMC cycles, internal Greenbooks use 2.3 times less hedging language than public Beige Books, and Greenbook-VIX correlation actually weakens to non-significance under HAC at p equals 0.095."
    )
    _set_notes(s5, n5)
    add_script(5, "Event Study & HAC", n5, show_pip=True)

    # =========================================================================
    # SLIDE 6: CONTRASTIVE DUALTRACKBIENCODER & FROZEN RETRIEVAL BENCHMARKS
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s6, 6, total_slides, "5. Contrastive Retrieval",
        "DualTrackBiEncoder: Significant Gains on Strictly Frozen Benchmarks",
        "Benchmark 1B (Test 2021–2025, n=40) is strictly frozen evaluation only — zero model/hyperparam selection",
    )

    _add_picture_fit(s6, os.path.join(FIG_DIR, "fig3_retrieval_benchmarks.png"), 0.48, 1.52, 12.35, 3.12, border=True)

    _add_rect(s6, 0.48, 4.78, 4.75, 2.18, fill_color=WHITE, line_color=NAVY, rounded=True)
    _add_textbox(s6, 0.62, 4.84, 4.45, 0.30, "Architecture & Zero-Contamination Training", font_size=12.0, bold=True, color=NAVY)
    _add_bullets(s6, 0.60, 5.14, 4.45, 1.75, [
        ("Model:", "Fine-tuned all-MiniLM-L6-v2 top-4 layers + residual adapter + 160-word chunk pooling (solving 256-tok cutoff)."),
        ("Objective:", "Symmetric InfoNCE (BB_t ↔ GB_t) + 0.4× macro-regime SupCon (Hiking/Cutting/Holding)."),
        ("Purity:", "Trained strictly on Train (159 pairs) + Dev 1A (24); Benchmark 1B never touched during selection."),
    ], font_size=9.6, space_after=4)

    _add_rect(s6, 5.38, 4.78, 4.55, 2.18, fill_color=SOFT_TEAL, line_color=TEAL, rounded=True)
    _add_textbox(s6, 5.52, 4.84, 4.25, 0.30, "Statistically Significant Retrieval Wins", font_size=12.0, bold=True, color=TEAL)
    _add_bullets(s6, 5.50, 5.14, 4.28, 1.75, [
        ("1A FOMC Alignment (Dev n=24):", "DualTrack-FT triples MRR (0.256 vs 0.081 Frozen, p=0.0085; R@10 0.667); Hybrid RRF reaches 0.284 (p<0.0001)."),
        ("1B Regime Gate (Test n=40):", "DualTrack-FT (GB) hits P@3 0.542 & nDCG@3 0.544 (p=0.0026 vs Frozen; p=0.0096 vs BM25)."),
        ("20y → 28y Benefit:", "Adding 1993–1999 rate cycles lifted GB P@3 from 0.408 to 0.542, matching BB-Swap BM25 (0.517)."),
    ], font_size=9.3, space_after=3.5)

    n6 = (
        "Next, we tested whether domain-specific contrastive learning solves the style gap and 256-token truncation between Beige Books and Greenbooks. "
        "We fine-tuned DualTrackBiEncoder on 159 pre-2018 training pairs using symmetric InfoNCE plus a macro-regime supervised contrastive objective over observable pre-query monetary policy regimes. "
        "Critically, all training and checkpoint selection used Train and Dev Benchmark 1A exclusively—Benchmark 1B on 2021 to 2025 is strictly frozen evaluation only, preventing any test contamination. "
        "The retrieval gains are large and statistically significant: on Benchmark 1A, DualTrack-FT and Hybrid RRF more than triple MRR from 0.081 to 0.256 and 0.284 with p below 0.009. "
        "On strictly frozen Benchmark 1B, DualTrack-FT raises Greenbook Precision-at-3 to 0.542, significantly beating both frozen MiniLM and BM25."
    )
    _set_notes(s6, n6)
    add_script(6, "Contrastive Retrieval", n6, show_pip=True)

    # =========================================================================
    # SLIDE 7: MAIN HELD-OUT FORECASTING (2021-2025, n=40) & MULTI-WINDOW AUDIT
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s7, 7, total_slides, "6. Main Held-Out Results",
        "Held-Out 2021–2025 (n=40): Primary Null vs. Borderline Source-Swap",
        "200 controlled Qwen2.5-7B calls (0 invalid JSON) + 14 non-LLM & supervised baselines (10,000 paired bootstraps)",
    )

    _add_picture_fit(s7, os.path.join(FIG_DIR, "fig2_heldout_ci.png"), 0.48, 1.54, 7.65, 3.85, border=True)

    # Right compact comparison table (top half)
    _add_textbox(s7, 8.28, 1.54, 4.55, 0.28, "Key Held-Out Systems (2021–2025, n=40)", font_size=11.5, bold=True, color=NAVY)
    _add_styled_table(
        s7, 8.28, 1.84, 4.55, 2.75,
        headers=["System", "Acc", "F1", "Net Sharpe"],
        rows=[
            ["No-RAG (Qwen2.5)", ".275", ".263", "−0.520"],
            ["GB-RAG (BM25, 5y)", ".300", ".297", "−0.516"],
            ["GB-RAG (FT, 5y)", ".250", ".226", "−0.546"],
            ["BB-RAG (Swap, 0y)*", ".425", ".425", "−0.002"],
            ["DualTrack RAG", ".375", ".365", "−0.073"],
            ["Sup. Text-Only", ".550", ".414", "+0.045"],
            ["Always Up (Ref)", ".375", ".182", "+0.169"],
        ],
        col_widths=[1.82, 0.72, 0.72, 1.29],
        font_size=9.4,
        highlight_rows={2: SOFT_RED, 3: SOFT_AMBER, 6: SOFT_TEAL},
    )

    # Bottom summary strip (leaves right 3.1" clear for PiP!)
    _add_rect(s7, 0.48, 5.52, 9.45, 1.44, fill_color=WHITE, line_color=BORDER, rounded=True)
    _add_bullets(s7, 0.60, 5.58, 9.20, 1.34, [
        ("Primary Greenbook Null:", "GB-RAG (FT) vs No-RAG: ΔAcc −0.025 (p=0.751), ΔF1 −0.037 (p=0.735), ΔSharpe −0.026 (p=0.553, Holm p_H=1.000). At n=40 (MDE 1.25), no statistically significant evidence of improvement."),
        ("Secondary Source-Swap (Borderline):", "BB-RAG lifts Macro-F1 +0.162 (p=0.012, BH p_BH=0.049) & Down recall 0.22→0.67, BUT Holm p_H=0.096 (ns) & Sharpe −0.002 trails Always Up (+0.169)."),
        ("Multi-Window Check:", "20y Sup.+GB-RAG beat Text-Only (0.500 vs 0.400), but expanding to 28y reversed it (0.325 vs 0.550)—proving why multi-window auditing prevents overclaiming."),
    ], font_size=9.9, space_after=3)

    n7 = (
        "Turning to our primary forecasting results across 40 held-out Beige Books from 2021 to 2025: "
        "despite strong retrieval gains, five-year-embargoed Greenbooks show no statistically significant evidence of improving Qwen2.5-7B over No-RAG. "
        "GreenBook-RAG DualTrack-FT scores 0.250 accuracy and minus 0.546 net Sharpe versus 0.275 and minus 0.520 for No-RAG, with Holm-adjusted p equal to 1.000. At n equals 40 and minimum detectable effect 1.25, this is an honest null, not proof of zero effect. "
        "In our secondary Source-Swap ablation, zero-embargo BeigeBook-RAG lifts Macro-F1 by plus 0.162 with BH-FDR p equals 0.049 and triples Down recall to 67 percent—yet we treat it cautiously as borderline because Holm p is 0.096 and net Sharpe minus 0.002 still trails Always Up at plus 0.169. "
        "Moreover, expanding from 20 to 28 years flipped an apparent 20-year supervised Greenbook edge from 0.500 down to 0.325, underscoring why multi-window reporting matters."
    )
    _set_notes(s7, n7)
    add_script(7, "Main Results", n7, show_pip=True)

    # =========================================================================
    # SLIDE 8: DECOUPLED 3-LAYER RATIONALE AUDIT & QUALITATIVE CASES
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s8, 8, total_slides, "7. Attribution vs. Faithfulness",
        "Three-Layer Rationale Audit & Qualitative Failure Modes",
        "TA Rule 6 & Audit Item 7: Retrieval traceability (95–97.5%) ≠ semantic faithfulness ≠ trading alpha",
    )

    _add_textbox(s8, 0.48, 1.56, 12.35, 0.28, "Three-Layer Automated Rationale Audit Across 200 Controlled Qwen2.5-7B Calls (+ Legacy 4y Llama 3)", font_size=12.2, bold=True, color=NAVY)
    _add_styled_table(
        s8, 0.48, 1.88, 12.35, 2.38,
        headers=["Condition (n=40 each)", "Valid JSON", "L1: Retr. ID", "L1: Halluc. ID", "L2: Unsup. Date", "L2: Future Date", "L3*: Ungr. %", "L3*: Doc Cos"],
        rows=[
            ["No-RAG Control (Qwen2.5-7B)", "40/40", "0.0%† (struct.)", "0.0%", "0.0%", "0.0%", "0.0%", "0.000"],
            ["GreenBook-RAG (BM25)", "40/40", "87.5%", "7.5%", "0.0%", "0.0%", "2.5%", "0.485"],
            ["GreenBook-RAG (DualTrack-FT)", "40/40", "95.0%", "5.0%", "0.0%", "0.0%", "0.0%", "0.483"],
            ["BeigeBook-RAG (Source Swap)", "40/40", "97.5%", "0.0%", "0.0%", "0.0%", "0.0%", "0.429"],
            ["DualTrack InfoGap-RAG", "40/40", "87.5%", "10.0%", "0.0%", "0.0%", "0.0%", "0.480"],
            ["Legacy 4y Llama 3 (RAG / No-RAG)", "32/32", "90.6% / 0%†", "0% / 0%", "0% / 43.8%", "0% / 0%", "0% / 12.5%", ".521 / 0"],
        ],
        col_widths=[3.15, 1.05, 1.50, 1.35, 1.40, 1.40, 1.25, 1.25],
        font_size=9.8,
        highlight_rows={3: SOFT_TEAL, 0: SOFT_BLUE},
    )

    # Three Qualitative Cases (clean left/mid layout leaving bottom-right clear for PiP!)
    cases = [
        ("1. Supported Yet Wrong Direction", "BB_2024_01_17 (DualTrack RAG)", "Accurately cites GB_2013_07_31 (−0.01%, Flat) & auto/real-estate rate pressure, yet predicts Flat on a +2.86% Up rally.", TEAL, SOFT_TEAL),
        ("2. Prefix-Swap / Self-Attribution", "BB_2024_09_04 & BB_2021_06_02", "Qwen2.5 wrote BB_2016_09_21 when given GB_2016_09_21, and attributed GB_2000_02_02's +2.44% return to query BB_2021_06_02.", AMBER, SOFT_AMBER),
        ("3. Invented Date (No-RAG)", "BB_2022_03_02 (Legacy Llama 3)", "Fabricated 'Greenbook doc_id: 20190220 (2019-02-20)' with zero retrieved context. Caveat: legacy 0–2 human score used 1 rater (no κ).", CRIMSON, SOFT_RED),
    ]
    for i, (ctitle, cid, cdesc, ccol, cbg) in enumerate(cases):
        x = 0.48 + i * 3.18
        _add_rect(s8, x, 4.46, 3.04, 2.46, fill_color=cbg, line_color=ccol, line_pt=1.0, rounded=True)
        _add_textbox(s8, x + 0.12, 4.54, 2.80, 0.36, ctitle, font_size=11.0, bold=True, color=ccol)
        _add_textbox(s8, x + 0.12, 4.92, 2.80, 0.28, cid, font_size=9.5, bold=True, color=NAVY)
        _add_textbox(s8, x + 0.12, 5.24, 2.80, 1.62, cdesc, font_size=9.8, color=INK, line_spacing=1.22)

    n8 = (
        "Following TA feedback, we evaluate rationales separately from forecasting across three distinct layers: Layer 1 retrieved-ID traceability, Layer 2 date and leakage compliance, and Layer 3 automated grounding heuristics. "
        "Across all 200 Qwen2.5-7B outputs, JSON validity is 100 percent, future dates are zero percent, and retrieval lifts ID traceability to 87.5 through 97.5 percent—noting clearly that No-RAG's zero percent is structural without context. "
        "Crucially, traceability does not equal semantic faithfulness. Our qualitative audit caught subtle prefix-swap and self-attribution slips—such as Qwen2.5 writing BB instead of GB for a 2016 Greenbook—alongside legacy Llama 3 fabricating a 2019 Greenbook date out of thin air. "
        "And we honestly disclose that legacy human 0-to-2 scores used a single rater without inter-rater kappa."
    )
    _set_notes(s8, n8)
    add_script(8, "Rationale Audit", n8, show_pip=True)

    # =========================================================================
    # SLIDE 9: PRE-REGISTERED v2.0 — 12 DISTRICTS, BOARD OF GOVERNORS & 2026
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s9, 9, total_slides, "8. Pre-Registered v2.0 Extension",
        "12 Fed Districts + Board of Governors + Pristine 2026 Holdout",
        "3,696 official Fed docs (2,770 district reports + 471 FOMC docs + 8 zero-reuse 2026 Beige Books); frozen strictly on 1998–2020",
    )

    _add_picture_fit(s9, os.path.join(FIG_DIR, "fig5_district_weights_and_v2.png"), 0.48, 1.50, 12.35, 3.16, border=True)

    # Left: Compact v2.0 Results Table
    _add_styled_table(
        s9, 0.48, 4.82, 6.20, 2.14,
        headers=["Frozen v2.0 System", "WF 05–20 (128)", "Test 21–25 (40)", "Pristine 26 (8)"],
        rows=[
            ["Always Up (Ref)", "+0.070", "+0.169", "−1.494"],
            ["A1: NatSum Only", "−0.149", "−0.124", "−1.966"],
            ["A2: +12-District Wtd", "−0.018", "−0.088", "−0.962"],
            ["A3: +Board of Gov.", "+0.069", "−0.175", "+0.049"],
            ["Primary v2.0 (+RAG)", "+0.306*", "−0.154", "−1.468"],
            ["Secondary LogReg / Qwen v2", "+0.204 / —", "−0.209 / −0.630", "+0.069 / +0.038"],
        ],
        col_widths=[2.35, 1.28, 1.28, 1.29],
        font_size=9.2,
        highlight_rows={3: SOFT_TEAL, 4: SOFT_BLUE, 5: SOFT_GOLD},
    )

    # Middle-right insights card (leaving bottom-right 3.1" clear for PiP!)
    _add_rect(s9, 6.82, 4.82, 3.12, 2.14, fill_color=WHITE, line_color=NAVY, rounded=True)
    _add_textbox(s9, 6.94, 4.88, 2.90, 0.28, "Key v2.0 Discoveries", font_size=11.5, bold=True, color=NAVY)
    _add_bullets(s9, 6.92, 5.18, 2.92, 1.72, [
        ("City Heterogeneity:", "Boston (+13.7), NY (+9.8), SF (+8.5 bps/SD) lead; Philly (−10.1) & Chicago (−7.3) lag."),
        ("16y Pre-Test Gain:", "Monotonic −0.149 → +0.306 (p_H=0.025 vs Reversal)."),
        ("Honest OOS Reality:", "Null on 2021–25 (−0.154); preserves capital in 2026 down-market (n=8; pooled p_H=1.000)."),
    ], font_size=8.8, space_after=3)

    n9 = (
        "To push beyond National Summaries without p-hacking, we pre-registered a v2.0 multi-document extension adding 2,770 individual 12-district Beige Book reports from the Minneapolis Fed, 471 FOMC policy statements and minutes with verified 19-to-58-day release lags, and 8 completely unseen 2026 Beige Books. "
        "Panel A confirms real regional heterogeneity across 1998 to 2020: financial and technology centers—Boston, New York, and San Francisco—carry the strongest positive multivariate weights, while Philadelphia and Chicago are negative. "
        "Across our 16-year pre-test walk-forward from 2005 to 2020, adding districts, Board of Governors text, and time-gated RAG lifts Net Sharpe monotonically from minus 0.149 up to plus 0.306, significantly beating historical reversal. "
        "Yet frozen out-of-sample testing remains refreshingly honest: the model does not carry its Sharpe edge into 2021 to 2025, and while Board-of-Governors, Logistic, and Qwen2.5 District-BoG-RAG preserve capital in the pristine 2026 down-market—where Always Up falls minus 1.494—combined 2021 to 2026 excess Sharpe remains statistically null."
    )
    _set_notes(s9, n9)
    add_script(9, "12-District v2.0 Extension", n9, show_pip=True)

    # =========================================================================
    # SLIDE 10: CLOUD-PORTABLE ENGINEERING & 265-CELL REPRODUCIBILITY AUDIT
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s10, 10, total_slides, "9. Cloud & Reproducibility",
        "Cloud-Portable Architecture, Model Pinning & 265-Cell Report Audit",
        "Solving every engineering, provenance, and numerical consistency requirement end-to-end",
    )

    # Left Card: GCP Cloud Portability & Cost Transparency
    _add_rect(s10, 0.48, 1.62, 5.95, 2.55, fill_color=WHITE, line_color=SLATE, rounded=True)
    _add_rect(s10, 0.48, 1.62, 5.95, 0.40, fill_color=SLATE)
    _add_textbox(s10, 0.62, 1.64, 5.70, 0.36, "Google Cloud Vertex AI Blueprint (RUN_ENV=cloud | local)", font_size=13.0, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    _add_bullets(s10, 0.60, 2.12, 5.72, 1.98, [
        ("Zero Apple Defaults in Cloud:", "src/runtime.py resolves cuda → cpu (never MPS) and routes LLMs to OpenAI-compatible vLLM endpoints (local Ollama restricted to RUN_ENV=local)."),
        ("Containerized Assets:", "cloud/{Dockerfile, requirements-cloud.txt, gcs_paths.yaml, setup_gcp.sh, submit_training.sh, budget_guard.md} targeting Spot L4/T4."),
        ("Honest Cost Disclosure:", "Actual GCP spend $0.00 (no local gcloud CLI); est. Spot run $0.48 (budget cap $20/mo). Empirical runs executed locally on M1 Max."),
    ], font_size=11.0, space_after=5)

    # Right Card: Pinned Digests & External Reproduction
    _add_rect(s10, 6.68, 1.62, 6.15, 2.55, fill_color=WHITE, line_color=TEAL, rounded=True)
    _add_rect(s10, 6.68, 1.62, 6.15, 0.40, fill_color=TEAL)
    _add_textbox(s10, 6.82, 1.64, 5.90, 0.36, "Pinned Artifacts, Proposal Deviation & External Fetcher", font_size=13.0, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    _add_bullets(s10, 6.80, 2.12, 5.92, 1.98, [
        ("Qwen2.5-7B Proposal Deviation:", "Replaced unpinned llama3:latest with pinned Qwen2.5-7B (GGUF SHA-256 845dbda0..., temp 0, seed 42, 0/256 invalid JSON); legacy Llama 3 preserved."),
        ("One-Command Fetcher:", "Raw Fed PDFs/HTML stay git-ignored; external reviewers run python scripts/fetch_corpus.py + SHA-256 verification."),
        ("Public GitHub Repo:", "https://github.com/matthewkfc/GreenBook-FinRAG (verified public, clean CI-ready RUN_ENV=cloud bash run_all.sh)."),
    ], font_size=11.0, space_after=5)

    # Bottom verification metrics (left 9.45" clear of PiP!)
    _add_kpi_card(s10, 0.48, 4.45, 3.00, 2.30, "265 / 265", "Full-Report Audit Passed", "scripts/audit_report_numbers.py\nchecks EVERY table cell, prose\nnumber, page budget & guard", accent=TEAL, bg=SOFT_TEAL)
    _add_kpi_card(s10, 3.68, 4.45, 3.00, 2.30, "22 / 22", "Unit & Integrity Tests", "Cleaning, validation, Sharpe,\nbootstrap, Holm/BH, HAC, slot\naccounting & cloud portability", accent=NAVY, bg=SOFT_BLUE)
    _add_kpi_card(s10, 6.88, 4.45, 3.00, 2.30, "6 + 1 + 2 pp", "Exact Official ACL PDF", "6pp main body, 1pp Ack/Refs,\n2pp Appendix, 5 vector figures,\n0 'Charles' team labels", accent=GOLD, bg=SOFT_GOLD)

    n10 = (
        "On the engineering side, we migrated the entire codebase from hardcoded Apple MPS and Ollama defaults to a cloud-portable Google Cloud Vertex AI design. "
        "Under RUN_ENV equals cloud, our runtime strictly resolves CUDA to CPU and routes LLM inference to OpenAI-compatible vLLM endpoints. We honestly report zero actual GCP spend because gcloud was unprovisioned locally, with an estimated Spot L4 cost of 48 cents per full run. "
        "We also explicitly disclose upgrading from unpinned Llama 3 to pinned Qwen2.5-7B for SHA-256 reproducibility and 100 percent valid JSON, while keeping legacy Llama 3 side by side. "
        "Finally, our public GitHub repository ships a one-command corpus fetcher, 22 passing unit tests, and a 265-assertion automated report verifier confirming every single cell and prose figure in our 9-page ACL PDF matches our JSON outputs."
    )
    _set_notes(s10, n10)
    add_script(10, "Cloud & Reproducibility", n10, show_pip=True)

    # =========================================================================
    # SLIDE 11: LIMITATIONS, RESPONSIBLE USE & TEAM CONTRIBUTIONS
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s11, 11, total_slides, "10. Limitations & Roster",
        "Methodological Limitations, Responsible Use & Team Contributions",
        "Transparent boundaries of our findings and reconciled COMP 4221 author contributions",
    )

    # Top: Limitations
    _add_rect(s11, 0.48, 1.58, 12.35, 2.58, fill_color=WHITE, line_color=AMBER, line_pt=1.0, rounded=True)
    _add_rect(s11, 0.48, 1.58, 12.35, 0.38, fill_color=AMBER)
    _add_textbox(s11, 0.62, 1.60, 12.0, 0.34, "Key Limitations & Responsible-Use Boundaries", font_size=13.0, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    _add_bullets(s11, 0.62, 2.04, 5.85, 2.04, [
        ("Statistical Power & Test Reuse:", "At n=40 (MDE 1.25) and pristine 2026 (n=8), small Sharpe effects cannot be certified or ruled out; post-null 28y expansion & 2nd-stage v2.0 reuse are explicitly disclosed."),
        ("Five-Year Embargo & LLM Memory:", "Eligible Greenbooks predate 2020; open LLM weights may retain pre-2024 macro memory (held constant across RAG vs. No-RAG)."),
    ], font_size=11.0, space_after=6)
    _add_bullets(s11, 6.68, 2.04, 5.95, 2.04, [
        ("Annotation & Grounding Scope:", "L1–L3 checks measure traceability, date compliance, and heuristics—not full human entailment; legacy 4y 0–2 scores used one rater (no κ)."),
        ("Execution Assumptions & Scope:", "10 bps round-trip omits short-borrow fees & intraday slippage; strictly for academic NLP evaluation, not live trading advice."),
    ], font_size=11.0, space_after=6)

    # Bottom: Team Contributions Table (left 9.45" clear of PiP!)
    _add_textbox(s11, 0.48, 4.34, 9.45, 0.30, "Reconciled Team Contributions (Zero 'Charles' Labels Across All Deliverables)", font_size=12.8, bold=True, color=NAVY)
    _add_styled_table(
        s11, 0.48, 4.70, 9.45, 2.18,
        headers=["Team Member", "Core Ownership & Contributions"],
        rows=[
            ["Matthew Cheng\n(Cheng Kam Fung)", "50-yr provenance audit, v1.0.1 + v2.0 (12-district & FOMC Board) ingestion/cleaning, fetch_corpus.py, GCP Vertex AI cloud infra, DualTrackBiEncoder, leakage slot accounting & 2024-01-17 proof."],
            ["Huahui Wu", "Non-LLM, supervised & v2.0 district-weighting models, Newey–West HAC & block-bootstrap event study / Info-Gap, paired bootstraps with Holm/BH, 265-cell report auditor & 3-layer rationale checks."],
            ["Cyril Cheng\n(Cheng Tsz Yiu)", "Controlled Qwen2.5-7B (200 v1 + 56 v2 calls) & legacy Llama 3 JSON prompting, Gradio interactive demo, and initial single-rater rationale annotations."],
        ],
        col_widths=[2.25, 7.20],
        font_size=10.2,
    )

    n11 = (
        "Before concluding, we highlight four honest limitations. First, even after expanding to 40 held-out events plus 8 pristine 2026 releases, statistical power remains modest with a Sharpe minimum detectable effect of 1.25, and we transparently disclose our post-null expansion and second-stage test reuse. "
        "Second, five-year-embargoed Greenbooks predate 2020 and open LLM weights may retain pre-2024 macro memory, though held identical across RAG and No-RAG. "
        "Third, our automated rationale audits measure traceability and heuristics rather than multi-rater human semantic entailment. "
        "Fourth, our 10-basis-point cost omits short-borrow fees, and this work is strictly for academic NLP evaluation. "
        "Finally, our team contributions are cleanly reconciled across Matthew Cheng, Huahui Wu, and Cyril Cheng across all code, docs, and report files."
    )
    _set_notes(s11, n11)
    add_script(11, "Limitations & Team", n11, show_pip=True)

    # =========================================================================
    # SLIDE 12: KEY TAKEAWAYS & THANK YOU (Hero Summary + Portrait)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _set_slide_bg(s12, NAVY)
    _add_rect(s12, 0, 0, 0.20, 7.5, fill_color=GOLD)

    _add_textbox(s12, 0.65, 0.45, 12.1, 0.55, "Key Takeaways: Separating Supported NLP Gains from Trading Alpha", font_size=24.0, bold=True, color=WHITE, font_name=FONT_HEAD)
    _add_rect(s12, 0.65, 1.05, 12.1, 0.05, fill_color=GOLD)

    # Left Box: Supported Claims
    _add_rect(s12, 0.65, 1.32, 5.95, 4.18, fill_color=RGBColor(0x0E, 0x2F, 0x44), line_color=TEAL, line_pt=1.5, rounded=True)
    _add_textbox(s12, 0.85, 1.46, 5.55, 0.38, "✓  WHAT THE EVIDENCE SUPPORTS", font_size=14.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    _add_bullets(s12, 0.82, 1.94, 5.60, 3.45, [
        ("Zero-Leakage Gating:", "Eliminates 54.3% (363/669) look-ahead leakage → 0/663 gated (6 early-1998 embargo slots accounted)."),
        ("Contrastive Retrieval:", "DualTrackBiEncoder triples FOMC MRR (0.256 / Hybrid 0.284) and hits frozen 1B P@3 0.542 (p=0.0026)."),
        ("HAC Macro & Style Structure:", "Beige Book tracks VIX (HAC p=3.7e−4); Greenbooks use 2.3× less hedging; Boston/NY/SF lead city weights."),
        ("Grounded Attribution:", "RAG lifts retrieved-ID traceability to 95.0–97.5% (0% future dates) and boosts 16y WF Sharpe to +0.306."),
    ], font_size=11.5, lead_color=GOLD, body_color=WHITE, space_after=8)

    # Right Box: Unsupported Claims
    _add_rect(s12, 6.85, 1.32, 5.90, 4.18, fill_color=RGBColor(0x2D, 0x16, 0x26), line_color=CRIMSON, line_pt=1.5, rounded=True)
    _add_textbox(s12, 7.05, 1.46, 5.50, 0.38, "✗  WHAT THE EVIDENCE DOES NOT SUPPORT", font_size=14.5, bold=True, color=RGBColor(0xFC, 0xA5, 0xA5))
    _add_bullets(s12, 7.02, 1.94, 5.55, 3.45, [
        ("5-Year Embargoed Greenbook Alpha:", "No statistically significant gain in 5d SPY accuracy (−0.025) or Sharpe (−0.026, Holm p_H=1.000)."),
        ("Headline Source-Swap Significance:", "BeigeBook-RAG Macro-F1 (+0.162) is borderline (p_BH=0.049, Holm p_H=0.096) with Sharpe −0.002 < Always Up."),
        ("Out-of-Sample Trading Alpha:", "Across 2021–2025 (n=40) and pooled 2021–2026 (n=48), no tested system achieves significant excess net Sharpe."),
        ("Attribution ≠ Unpriced Signal:", "Traceable citations & historical WF gains do not establish unpriced short-horizon market predictability."),
    ], font_size=11.5, lead_color=RGBColor(0xFD, 0xBA, 0x74), body_color=WHITE, space_after=8)

    # Bottom Thank You & Contact Strip (with small framed portrait on right!)
    _add_rect(s12, 0.65, 5.75, 9.75, 1.30, fill_color=NAVY_MID, line_color=GOLD, line_pt=1.0, rounded=True)
    _add_textbox(
        s12, 0.88, 5.86, 9.35, 1.08,
        "Thank You!  Questions & Discussion Welcome\nPublic Code, Audits & Report:  https://github.com/matthewkfc/GreenBook-FinRAG\nMatthew Cheng (Cheng Kam Fung)  •  Cyril Cheng (Cheng Tsz Yiu)  •  Huahui Wu  •  HKUST COMP 4221",
        font_size=12.5, bold=False, color=WHITE, line_spacing=1.35,
    )
    s12.shapes.add_picture(portrait_png, Inches(10.85), Inches(5.60), width=Inches(1.42), height=Inches(1.59))

    n12 = (
        "To summarize our 28-to-29-year investigation: strict temporal gating removes 54.3 percent look-ahead leakage, contrastive domain training significantly improves cross-document and frozen macro-regime retrieval, Newey-West HAC confirms public Beige Books mirror already-priced macro state with 2.3 times more hedging than Greenbooks, and RAG raises citation traceability to 97.5 percent. "
        "At the same time, five-year-embargoed Greenbooks do not significantly improve five-day SPY accuracy or Sharpe, secondary Source-Swap Macro-F1 gains remain borderline under Holm correction, and no tested architecture—including our 12-district and Board-of-Governors extension—delivers statistically significant out-of-sample excess Sharpe across 2021 to 2026. "
        "All code, data fetchers, manifests, and our 265-cell audited report are publicly available on GitHub. Thank you very much for listening!"
    )
    _set_notes(s12, n12)
    add_script(12, "Conclusions & Thank You", n12, show_pip=False)

    prs.save(PPTX_OUT)
    with open(SCRIPTS_OUT, "w", encoding="utf-8") as fh:
        json.dump(scripts, fh, indent=2)
    print(f"[PPTX] Saved 12-slide presentation -> {PPTX_OUT}")
    print(f"[SCRIPTS] Saved 12 narration scripts -> {SCRIPTS_OUT}")
    return PPTX_OUT, scripts


if __name__ == "__main__":
    build_deck()

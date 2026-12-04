"""Typeset the checked-in manuscript and figures. Run with --help for options."""

import argparse
from html import escape
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, mathtext
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
)

REPORT = Path(__file__).resolve().parents[1]
MARGIN = 44
WIDTH = A4[0] - 2 * MARGIN - 12  # ReportLab's frame has 6 pt of padding per side.
INK = colors.HexColor("#212e38")
BLUE = colors.HexColor("#204b60")
LIGHT = colors.HexColor("#eaf0f3")


def register_fonts():
    # Matplotlib distributes the same embeddable fonts on all supported platforms.
    directory = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for family in ["DejaVuSerif", "DejaVuSans"]:
        italic = "Italic" if family.endswith("Serif") else "Oblique"
        for suffix in ["", "-Bold", "-" + italic, "-Bold" + italic]:
            font = family + suffix
            pdfmetrics.registerFont(TTFont(font, directory / (font + ".ttf")))
        pdfmetrics.registerFontFamily(family, normal=family, bold=family + "-Bold",
                                     italic=family + "-" + italic, boldItalic=family + "-Bold" + italic)


def style(name, font, size, leading, **kwargs):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading, textColor=INK,
                          allowWidows=0, allowOrphans=0, **kwargs)


BODY = style("Body", "DejaVuSerif", 9.2, 13.4, spaceAfter=5.5)
TITLE = style("Title", "DejaVuSans-Bold", 21.5, 25.5, spaceAfter=4)
SUBTITLE = style("Subtitle", "DejaVuSerif-Italic", 12, 16, spaceAfter=4)
META = style("Meta", "DejaVuSans", 8.3, 12, spaceAfter=10)
CAPTION = style("Caption", "DejaVuSans-Bold", 8.7, 12, spaceBefore=4, spaceAfter=4, keepWithNext=True)
FIGURE_CAP = style("FigureCaption", "DejaVuSerif", 8.4, 11.8, spaceBefore=3, spaceAfter=7)
HEADINGS = {
    1: style("Section", "DejaVuSans-Bold", 15.5, 19, spaceBefore=9, spaceAfter=5, keepWithNext=True),
    2: style("Subsection", "DejaVuSans-Bold", 12.3, 15.4, spaceBefore=7, spaceAfter=4, keepWithNext=True),
    3: style("Method", "DejaVuSans-Bold", 10.2, 13.5, spaceBefore=4, spaceAfter=3, keepWithNext=True),
}


class Typesetter:
    def __init__(self, scratch):
        self.scratch = scratch
        self.equations = 0
        self.tables = 0
        self.figures = 0

    def equation(self, source, display=False):
        self.equations += 1
        path = self.scratch / f"equation-{self.equations}.png"
        tex = source.strip().replace(r"\lbrack", "[").replace(r"\rbrack", "]")
        dpi = 300
        mathtext.math_to_image(f"${tex}$", path, prop=font_manager.FontProperties(size=12 if display else 10),
                               dpi=dpi, format="png")
        with PILImage.open(path) as image:
            w, h = image.size
        scale = min(72 / dpi, WIDTH / w)
        return path, w * scale, h * scale

    def inline(self, source):
        # Save math and escaped Markdown characters before converting emphasis.
        tokens = []

        def token(fragment):
            tokens.append(fragment)
            return f"@@TOKEN{len(tokens)-1}@@"

        def math_image(match):
            path, w, h = self.equation(match[1])
            return token(f'<img src="{escape(path.as_posix(), quote=True)}" width="{w:.3f}" '
                         f'height="{h:.3f}" valign="middle"/>')

        source = re.sub(r"\$`([^`]+)`\$", math_image, source)
        source = re.sub(r"\\([*<>\[\]])", lambda m: token(escape(m[1])), source)
        source = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: token(
            f'<link href="{escape(m[2], quote=True)}" color="#235f79"><u>{escape(m[1])}</u></link>'), source)
        source = escape(source)
        source = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", source)
        source = re.sub(r"\*(.+?)\*", r"<i>\1</i>", source)
        source = re.sub(r"`([^`]+)`", r"\1", source)
        return re.sub(r"@@TOKEN(\d+)@@", lambda m: tokens[int(m[1])], source)

    def table(self, source):
        self.tables += 1
        raw = [[cell.strip() for cell in line.strip("|").split("|")] for line in source.splitlines()]
        rows = [raw[0], *raw[2:]]  # Omit the Markdown alignment row.
        n = len(rows[0])
        widths = {
            1: [.205, .075, .10, .10, .10, .10, .11, .10, .11],
            3: [.25, .75],
            4: [.065, .146, .184, .147, .153, .15, .155],
            8: [.21, .135, .135, .145, .12, .12, .135],
            10: [.23, .09, .14, .14, .14, .13, .13],
        }.get(self.tables, [1 / n] * n)
        assert len(widths) == n and abs(sum(widths) - 1) < 1e-8
        cells = []
        for i, row in enumerate(rows):
            assert len(row) == n, row
            cells.append([
                Paragraph(self.inline(cell), style("Cell", "DejaVuSans", 8.1, 10.2,
                          alignment=TA_LEFT if j == 0 or self.tables == 3 or (self.tables == 4 and j == 1) else TA_RIGHT))
                for j, cell in enumerate(row)
            ])
        table = Table(cells, colWidths=[WIDTH * fraction for fraction in widths], repeatRows=1, hAlign="LEFT")
        rules = [
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
            ("LINEBELOW", (0, 0), (-1, 0), .7, BLUE),
            ("LINEBELOW", (0, -1), (-1, -1), .5, BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2.75), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.75),
        ]
        table.setStyle(TableStyle(rules))
        return table

    def flowables(self, source):
        blocks = re.split(r"\n\s*\n", source.strip())
        flow = []
        i = 0
        while i < len(blocks):
            block = blocks[i]
            if i < 3:
                text = block.removeprefix("# ")
                flow.append(Paragraph(self.inline(text), [TITLE, SUBTITLE, META][i]))
            elif block.startswith("#"):
                hashes, heading = block.split(" ", 1)
                if heading.startswith("Appendix A."):
                    flow.append(PageBreak())
                flow.append(Paragraph(self.inline(heading), HEADINGS[len(hashes)]))
            elif block.startswith("``` math"):
                path, w, h = self.equation("\n".join(block.splitlines()[1:-1]), display=True)
                flow.append(KeepTogether([Spacer(1, 2), Image(str(path), w, h), Spacer(1, 7)]))
            elif block.startswith("!["):
                image_path = REPORT / re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", block)[1]
                with PILImage.open(image_path) as image:
                    w, h = image.size
                scale = min((WIDTH - 4) / w, 290 / h)
                i += 1
                caption = blocks[i]
                assert caption.lstrip("*").startswith("Figure ")
                flow.append(KeepTogether([Image(str(image_path), w * scale, h * scale),
                                          Paragraph(self.inline(caption), FIGURE_CAP)]))
                self.figures += 1
            elif block.lstrip("*").startswith("Table ") and i + 1 < len(blocks) and blocks[i + 1].startswith("|"):
                caption = Paragraph(self.inline(block), CAPTION)
                i += 1
                flow.append(KeepTogether([caption, self.table(blocks[i]), Spacer(1, 5)]))
            else:
                flow.append(Paragraph(self.inline(" ".join(block.splitlines())), BODY))
            i += 1
        if self.tables != 10 or self.figures != 5 or self.equations != 49:
            raise ValueError(f"Unexpected manuscript structure: {self.tables} tables, {self.figures} figures, "
                             f"{self.equations} equations and inline expressions")
        return flow


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#bdcbd2"))
    canvas.line(MARGIN, 34, A4[0] - MARGIN, 34)
    canvas.setFillColor(BLUE)
    canvas.setFont("DejaVuSans", 7.8)
    canvas.drawString(MARGIN, 21, "SPY  /  One-day-ahead Value-at-Risk")
    canvas.drawRightString(A4[0] - MARGIN, 21, str(doc.page))
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "SPY_VaR_report.pdf")
    args = parser.parse_args()
    register_fonts()
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        manuscript = (REPORT / "Manuscript.md").read_text(encoding="utf-8")
        flow = Typesetter(Path(temporary)).flowables(manuscript)
        doc = SimpleDocTemplate(str(args.output), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                                topMargin=36, bottomMargin=44, invariant=1,
                                title="One-day-ahead Value-at-Risk forecasting for SPY", author="SPY VaR research project")
        doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

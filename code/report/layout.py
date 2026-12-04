"""Word styles, captions and page layout of the checked manuscript."""

from docx.enum.style import WD_STYLE_TYPE as ST
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt
from docx.text.paragraph import Paragraph
import re


def apply_layout(doc):
    sec = doc.sections[0]
    sec.header_distance = sec.footer_distance = Inches(0.35)
    sec.header.paragraphs[0].text = "SPY   /   ONE-DAY VALUE-AT-RISK"
    footer = sec.footer.paragraphs[0]
    footer.alignment = A.RIGHT
    field = E("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer.add_run()._r.addnext(field)
    doc.core_properties.title = "One-day-ahead Value-at-Risk forecasting for SPY"
    doc.core_properties.author = "SPY VaR research project"
    sec.page_width = Pt(595.3)
    sec.page_height = Pt(841.9)
    sec.top_margin = sec.left_margin = sec.right_margin = sec.bottom_margin = Cm(2.54)
    width = sec.page_width - sec.left_margin - sec.right_margin

    def child(x, tag):
        y = x.find(qn(tag))
        if y is None:
            y = E(tag)
            x.append(y)
        return y

    def font(pr):
        f = child(pr, "w:rFonts")
        f.attrib.clear()
        for name in ["ascii", "hAnsi", "eastAsia", "cs"]:
            f.set(qn("w:" + name), "Times New Roman")
        for tag, val in [("w:color", "000000"), ("w:sz", "20"), ("w:szCs", "20")]:
            el = child(pr, tag)
            el.attrib.clear()
            el.set(qn("w:val"), val)

    def mkstyle(name):
        if name not in doc.styles:
            doc.styles.add_style(name, ST.PARAGRAPH)
        return doc.styles[name]

    for n in [
        "Table data",
        "Table label",
        "Exhibit note",
        "Manuscript reference",
        "Numeric cell",
        "Figure block",
    ]:
        mkstyle(n)
    for st in doc.styles:
        if st.type not in [ST.PARAGRAPH, ST.CHARACTER]:
            continue
        font(st.element.get_or_add_rPr())
        if st.type == ST.CHARACTER:
            continue
        pf = st.paragraph_format
        pf.line_spacing = 1.15
        pf.space_before = Pt(0)
        pf.space_after = Pt(4)
        pf.alignment = A.JUSTIFY
        pf.widow_control = True
    for n in [
        "Normal",
        "Body Text",
        "First Paragraph",
        "Table data",
        "Numeric cell",
        "Exhibit note",
        "Table label",
        "Caption",
        "Manuscript reference",
        "Figure block",
    ]:
        st = doc.styles[n]
        st.base_style = doc.styles["Normal"] if n != "Normal" else None
        st.font.bold = False
        st.font.italic = n in ["Caption", "Table label", "Exhibit note"]
        pf = st.paragraph_format
        pf.keep_with_next = False
        pf.keep_together = False
        if n in ["Table data", "Numeric cell"]:
            pf.space_before = Pt(1)
            pf.space_after = Pt(1)
            pf.alignment = A.LEFT if n == "Table data" else A.RIGHT
        if n in ["Caption", "Table label", "Exhibit note"]:
            pf.keep_together = True
        if n == "Figure block":
            pf.alignment = A.CENTER
            pf.keep_with_next = True
        if n == "Manuscript reference":
            pf.left_indent = Cm(0.45)
            pf.first_line_indent = Cm(-0.45)
    for n, size, bold, ital, align in [
        ("Title", 14, True, False, A.CENTER),
        ("Heading 1", 12, True, False, A.LEFT),
        ("Heading 2", 10, False, True, A.LEFT),
        ("Heading 3", 10, False, True, A.LEFT),
    ]:
        st = doc.styles[n]
        st.font.size = Pt(size)
        st.font.bold = bold
        st.font.italic = ital
        pf = st.paragraph_format
        pf.alignment = align
        pf.space_before = Pt(8)
        pf.space_after = Pt(4)
        pf.keep_with_next = True
        pf.keep_together = True

    def clearp(p):
        pr = p._p.get_or_add_pPr()
        for x in list(pr):
            if x.tag != qn("w:pStyle"):
                pr.remove(x)

    notes = (
        "Each row has",
        "Bold marks",
        "The denominator is",
        "Each statistic uses",
        "Loss is mean pinball",
        "Loss is multiplied",
        "Minima use unrounded",
        "Counts and rates use",
    )
    inrefs = False
    for i, p in enumerate(doc.paragraphs):
        txt = p.text
        st = p.style.name
        clearp(p)
        if i == 0:
            p.style = "Title"
        elif st.startswith("Heading"):
            lev = int(st[-1])
            p.style = "Heading " + str(max(1, lev - 1))
            if txt.startswith("Appendix "):
                p.paragraph_format.page_break_before = True
                inrefs = False
            if txt == "References":
                inrefs = True
        elif inrefs:
            p.style = "Manuscript reference"
        elif p._p.xpath(".//w:drawing"):
            p.style = "Figure block"
        elif re.match(r"^Figure \d+\.", txt):
            p.style = "Caption"
        elif re.match(r"^Table \d+\.", txt):
            p.style = "Table label"
        elif txt.startswith(notes):
            p.style = "Exhibit note"
        else:
            p.style = "Normal"
        if p.style.name == "Table label":
            nxt = p._p.getnext()
            if (
                nxt is not None
                and nxt.tag == qn("w:p")
                and Paragraph(nxt, doc).text.startswith(notes)
            ):
                p.paragraph_format.keep_with_next = True
    # Uniform text, including hyperlink runs and header and footer fields. Keep body emphasis.
    for root in [doc.element, sec.header._element, sec.footer._element]:
        for el in root.xpath(".//w:r"):
            pr = el.find(qn("w:rPr"))
            if pr is None:
                pr = E("w:rPr")
                el.insert(0, pr)
            for tag in ["w:rFonts", "w:sz", "w:szCs", "w:color"]:
                for x in pr.findall(qn(tag)):
                    pr.remove(x)
            # Use inherited paragraph font/size; character styles may override titles.
        for p in root.xpath(".//w:p"):
            par = Paragraph(p, doc)
            if par.style.name in [
                "Caption",
                "Table label",
                "Exhibit note",
                "Title",
                "Heading 1",
                "Heading 2",
                "Heading 3",
            ]:
                for pr in p.xpath(".//w:rPr"):
                    for k in ("b", "i", "bCs", "iCs", "rStyle"):
                        for x in pr.findall(qn("w:" + k)):
                            pr.remove(x)
    for tb in doc.tables:
        tb.style = None
        tb.autofit = False
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = tb._tbl.tblPr
        b = child(pr, "w:tblBorders")
        b.clear()
        for k in ["top", "bottom", "left", "right", "insideH", "insideV"]:
            v = child(b, "w:" + k)
            v.set(qn("w:val"), "single" if k in ["top", "bottom"] else "nil")
            v.set(qn("w:sz"), "8")
            v.set(qn("w:color"), "000000")
        heads = [c.text for c in tb.rows[0].cells]
        n = len(heads)
        if heads[0] == "Series":
            weights = [1.55, 0.68, 0.79, 0.63, 0.84, 0.90, 0.94, 0.80]
        elif heads[-1] == "Refit":
            weights = [1.27, 0.70, 0.51, 0.73, 0.70, 0.81, 0.81, 0.76]
        elif heads[-1] == "Holm p" and n == 8:
            weights = [1.35, 0.75, 0.52, 0.85, 0.85, 0.65, 0.85, 0.85]
        elif heads[0] == "Specification":
            weights = [1.35, 1.65, 3.2]
        elif heads[0] == "Setting":
            weights = [1.45, 2.35, 2.35]
        else:
            weights = [1.25] + [1] * (n - 1)
        widths = [int(w / sum(weights) * width) for w in weights]
        for col, w in zip(tb.columns, widths):
            col.width = w
        for j, row in enumerate(tb.rows):
            trpr = row._tr.get_or_add_trPr()
            child(trpr, "w:cantSplit")
            if j == 0:
                child(trpr, "w:tblHeader")
            for k, c in enumerate(row.cells):
                c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                c.width = widths[k]
                cpr = c._tc.get_or_add_tcPr()
                for tag in ["w:shd", "w:tcBorders"]:
                    for x in cpr.findall(qn(tag)):
                        cpr.remove(x)
                if j == 0:
                    ed = child(child(cpr, "w:tcBorders"), "w:bottom")
                    ed.set(qn("w:val"), "single")
                    ed.set(qn("w:sz"), "4")
                    ed.set(qn("w:color"), "000000")
                for p in c.paragraphs:
                    clearp(p)
                    p.style = (
                        "Table data"
                        if heads[k]
                        in [
                            "Model",
                            "Series",
                            "Use",
                            "Specification",
                            "Refit",
                            "Setting",
                            "History and refitting",
                            "Forecast input",
                            "Estimation and update",
                            "HAR-MLP-QR",
                            "RV-LSTM-QR",
                            "Within 1% of minimum",
                        ]
                        else "Numeric cell"
                    )
                    if j in [0, len(tb.rows) - 1]:
                        p.paragraph_format.keep_with_next = True
                    if j == 0:
                        for r in p.runs:
                            r.bold = True

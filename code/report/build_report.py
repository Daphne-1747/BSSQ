"""Build the citation-checked fifth-edition manuscript from its template and results."""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from docx import Document

from layout import apply_layout
from tables import build_tables

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
NAME = "Manuscript_v5_checked"


def manuscript():
    text = (HERE / "manuscript.md.in").read_text(encoding="utf-8")
    tables = build_tables(RESULTS)
    for key, rows in tables.items():
        marker = "{{" + key + "}}"
        if text.count(marker) != 1 or not rows:
            raise ValueError(f"Missing table rows or nonunique template marker: {key}")
        body = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
        text = text.replace(marker, body)
    if re.search(r"\{\{\w+\}\}", text):
        raise ValueError("Unresolved table marker in manuscript")
    figures = re.findall(r"^!\[Figure \d+\..*?\]\((.*?)\)", text, re.M)
    if len(figures) != 17:
        raise ValueError(f"Expected 17 manuscript figures, found {len(figures)}")
    for path in figures:
        if not (HERE / path).is_file():
            raise FileNotFoundError(HERE / path)
    return text


def export_pdf(docx, pdf):
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        document = word.Documents.Open(str(docx), ReadOnly=True, AddToRecentFiles=False)
        try:
            document.Repaginate()
            document.ExportAsFixedFormat(str(pdf), 17)
        finally:
            document.Close(False)
    finally:
        word.Quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=RESULTS / "report", help="Output directory"
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also export PDF using Microsoft Word on Windows",
    )
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        temp = Path(scratch)
        source = temp / "source.md"
        source.write_text(manuscript(), encoding="utf-8")
        raw = temp / "source.docx"
        subprocess.run(
            ["pandoc", "--resource-path", str(HERE), str(source), "-o", str(raw)],
            check=True,
            cwd=HERE,
        )
        document = Document(raw)
        if len(document.tables) != 23 or len(document.inline_shapes) != 17:
            raise ValueError("Incomplete manuscript conversion")
        apply_layout(document)
        docx = temp / f"{NAME}.docx"
        document.save(docx)
        if args.pdf:
            pdf = docx.with_suffix(".pdf")
            export_pdf(docx, pdf)
            pdf.replace(output / pdf.name)
        docx.replace(output / docx.name)
    print(f"Saved manuscript to {output}")


if __name__ == "__main__":
    main()

"""Convert local uploads into Markdown sections with physical-page provenance."""
import csv
import os
from pathlib import Path

FORMATS = {".pdf", ".docx", ".xlsx", ".csv", ".md", ".txt", ".png", ".jpg", ".jpeg", ".webp"}


def table(rows):
    rows = iter(rows)
    header = next(rows, None)
    if not header:
        return ""
    width = len(header)

    def line(values):
        cells = [str("" if value is None else value).replace("|", "&#124;").replace("\n", " ") for value in values]
        return "| " + " | ".join((cells + [""] * width)[:width]) + " |"

    return "\n".join([line(header), line(["---"] * width), *(line(row) for row in rows)])


def extract(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        yield None, path.read_text(encoding="utf-8-sig")
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield None, table(csv.reader(handle))
    elif suffix == ".docx":
        from docx import Document
        document = Document(path)
        yield None, "\n\n".join(
            item.text if hasattr(item, "text") else table([[cell.text for cell in row.cells] for row in item.rows])
            for item in document.iter_inner_content()
        )
    elif suffix == ".xlsx":
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in workbook:
                yield None, f"## {sheet.title}\n\n" + table(sheet.values)
        finally:
            workbook.close()
    else:
        import pymupdf
        with pymupdf.open(path) as document:
            for page in document:
                text = page.get_text(sort=True)
                if not text.strip():
                    try:
                        text = page.get_text(textpage=page.get_textpage_ocr(
                            language=os.getenv("OCR_LANGUAGE", "eng"),
                            tessdata=os.getenv("TESSDATA_PREFIX"), dpi=200, full=True,
                        ))
                    except (RuntimeError, ValueError) as exc:
                        raise ValueError("OCR requires Tesseract traineddata. Set TESSDATA_PREFIX.") from exc
                tables = page.find_tables().tables if suffix == ".pdf" else []
                yield page.number + 1, "\n\n".join([text, *(table(item.extract()) for item in tables)])


def convert(source: Path, destination: Path):
    parts = [(page, content) for page, content in extract(source) if content.strip()]
    if not parts:
        raise ValueError("No searchable text was extracted.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(
        f"<!-- nexus-page:{page or 0} -->\n\n{content}" for page, content in parts
    ), encoding="utf-8")

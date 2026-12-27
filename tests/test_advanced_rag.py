"""Regression tests for parsers, provenance, and evaluation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from data_pipeline.pipe.document_reader import convert, extract
from notebooklm.embedding_text import EnhancedSemanticChunker, MixedContentProcessor
from workspace_api import evaluation_scores


def test_pdf_citations_keep_physical_page(tmp_path):
    import pymupdf

    path = tmp_path / "fieldguide.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "The east gate opens at 07:00.")
        doc.new_page().insert_text((72, 72), "The west gate opens at 09:00.")
        doc.save(path)
    output = tmp_path / "fieldguide.md"
    convert(path, output)
    chunks = EnhancedSemanticChunker().chunk_by_content_type(MixedContentProcessor().process_markdown(str(output)))
    assert [(chunk["page_num"], chunk["text"]) for chunk in chunks] == [
        (1, "The east gate opens at 07:00."), (2, "The west gate opens at 09:00.")
    ]


def test_office_and_csv_preserve_table_cells(tmp_path):
    from docx import Document
    from openpyxl import Workbook

    path = tmp_path / "budget.docx"
    doc = Document()
    doc.add_paragraph("Budget for the laboratory")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("Item", "Count"), ("Sensor", "12")]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    doc.save(path)
    assert "| Sensor | 12 |" in list(extract(path))[0][1]

    path = tmp_path / "budget.xlsx"
    workbook = Workbook()
    workbook.active.append(["Item", "Count"])
    workbook.active.append(["Sensor", 12])
    workbook.save(path)
    assert "| Sensor | 12 |" in list(extract(path))[0][1]

    path = tmp_path / "budget.csv"
    path.write_text('Item,Count\n"Sensor, optical",12\n', encoding="utf-8")
    assert "| Sensor, optical | 12 |" in list(extract(path))[0][1]


def test_evaluation_scores_use_ranked_distinct_documents():
    result = {"answer": "The count is 12 [2].", "verified": True, "citations": [
        {"document_uuid": "irrelevant", "chunk_id": "1"},
        {"document_uuid": "budget", "chunk_id": "2"},
        {"document_uuid": "budget", "chunk_id": "3"},
    ]}
    assert evaluation_scores(result, "The count is 12", {"budget", "missing"}) == {
        "faithfulness": 1, "answer_relevancy": 1, "context_precision": 0.5, "context_recall": 0.5,
    }

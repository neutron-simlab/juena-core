"""Docling's converter, run for real; needs the ``pdf`` extra and its models."""

import pytest

pytest.importorskip("docling")

from docling_core.types.doc import DocItemLabel, DoclingDocument, TableCell, TableData  # noqa: E402
from docling_core.types.doc.document import ContentLayer  # noqa: E402

from juena_core.pdf import PAGE_BREAK, DoclingPdfConverter, PdfSettings, document_markdown  # noqa: E402
from pdf_samples import image_pdf, text_pdf  # noqa: E402


@pytest.fixture(scope="module")
def convert():
    # One converter for the module: loading the models takes seconds.
    return DoclingPdfConverter(PdfSettings(max_pages=3, timeout_seconds=60))


def test_born_digital_pdf_becomes_markdown_with_page_breaks(convert):
    markdown = convert(text_pdf(["Neutron scattering basics", "The wavelength is 4.5 A."], ["Second page."]), "paper.pdf")
    assert "Neutron scattering basics" in markdown and "4.5 A" in markdown
    assert markdown.index(PAGE_BREAK) < markdown.index("Second page.")


def test_short_legitimate_pdf_is_accepted(convert):
    assert convert(text_pdf(["Hello"]), "note.pdf").strip() == "Hello"


def test_scan_without_text_layer_is_refused(convert):
    with pytest.raises(ValueError, match="no extractable text"):
        convert(image_pdf(pages=2), "scan.pdf")


def test_page_limit_and_unreadable_pdf_have_their_own_messages(convert):
    with pytest.raises(ValueError, match="more than 3 pages"):
        convert(text_pdf(*[[f"page {n}"] for n in range(4)]), "long.pdf")
    with pytest.raises(ValueError, match="valid PDF"):
        convert(b"%PDF-1.4\nnot really a pdf\n", "broken.pdf")


def test_only_exported_content_counts_as_text():
    header_only = DoclingDocument(name="scan")
    header_only.add_text(label=DocItemLabel.PAGE_HEADER, text="Journal header", content_layer=ContentLayer.FURNITURE)
    header_only.add_picture()
    assert header_only.export_to_markdown().strip() == "<!-- image -->"
    with pytest.raises(ValueError, match="no extractable text"):
        document_markdown(header_only, "scan.pdf")

    picture_only = DoclingDocument(name="figure")
    picture_only.add_picture()
    with pytest.raises(ValueError, match="no extractable text"):
        document_markdown(picture_only, "figure.pdf")

    table_only = DoclingDocument(name="table")
    rows = [["T (K)", "Q (1/A)"], ["4.2", "0.15"]]
    table_only.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=[
        TableCell(text=text, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                  start_col_offset_idx=c, end_col_offset_idx=c + 1)
        for r, row in enumerate(rows) for c, text in enumerate(row)
    ]))
    markdown = document_markdown(table_only, "table.pdf")
    assert "T (K)" in markdown and "0.15" in markdown

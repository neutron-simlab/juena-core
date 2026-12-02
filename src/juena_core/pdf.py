"""Docling's PDF-to-Markdown converter for uploads; needs the ``pdf`` extra.

Install ``juena-core[pdf]``, then hand the converter to the API::

    from juena_core.pdf import DoclingPdfConverter, PdfSettings
    from juena_core.server.chat.pdf_conversion import PdfConversion

    settings = PdfSettings(artifacts_path=Path("/opt/docling-models"))
    create_app(..., pdf_conversion=PdfConversion(
        DoclingPdfConverter(settings), timeout_seconds=settings.timeout_seconds,
    ))

The options are deliberately minimal: no OCR, so a scan is refused rather
than read, and the fast table model. Nothing in ``juena_core`` imports this
module, so the base install never loads Docling or torch.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

__all__ = ["PdfSettings", "DoclingPdfConverter", "document_markdown", "PAGE_BREAK"]

#: Written between pages, so a reader can tell where each page starts.
PAGE_BREAK = "<!-- page break -->"


@dataclass(frozen=True, slots=True)
class PdfSettings:
    """How Docling converts an uploaded PDF.

    Attributes:
        max_pages: Longer PDFs are refused.
        timeout_seconds: Docling's own time limit for one PDF. Pass the same
            value to ``PdfConversion``.
        artifacts_path: Where the downloaded Docling models are; ``None``
            fetches them on first use, which needs internet access.
        num_threads: CPU threads for the models.
    """

    max_pages: int = 100
    timeout_seconds: float = 120
    artifacts_path: Path | None = None
    num_threads: int = 4

    def __post_init__(self) -> None:
        if self.max_pages < 1 or self.timeout_seconds <= 0 or self.num_threads < 1:
            raise ValueError("PDF settings must be positive")


def document_markdown(document: Any, filename: str) -> str:
    """Export a converted document as Markdown, refusing one with no readable text.

    Only what the export writes counts: text and table cells in the exported
    content layers. A page header Docling files as furniture, or a picture
    whose Markdown is just a placeholder, does not.

    Args:
        document: Docling's ``DoclingDocument``.
        filename: The upload's name, for the message.

    Returns:
        The Markdown, with a marker between pages.

    Raises:
        ValueError: Nothing the Markdown would contain is text.
    """

    from docling_core.types.doc import TableItem, TextItem
    from docling_core.types.doc.document import DEFAULT_CONTENT_LAYERS, DEFAULT_EXPORT_LABELS

    layers = set(DEFAULT_CONTENT_LAYERS)
    has_text = False
    for item, _level in document.iterate_items(included_content_layers=layers, traverse_pictures=False):
        if item.label not in DEFAULT_EXPORT_LABELS:
            continue
        if isinstance(item, TableItem):
            has_text = any(cell.text.strip() for cell in item.data.table_cells)
        elif isinstance(item, TextItem):
            has_text = bool(item.text.strip())
        if has_text:
            break
    if not has_text:
        raise ValueError(f"'{filename}' has no extractable text (a scanned PDF?); OCR is not supported.")
    return document.export_to_markdown(
        included_content_layers=layers, traverse_pictures=False, page_break_placeholder=PAGE_BREAK,
    )


class DoclingPdfConverter:
    """Convert a PDF's bytes to Markdown with Docling.

    Call it from one thread at a time, which ``PdfConversion`` does when its
    concurrency is 1. The models load on the first call.
    """

    def __init__(self, settings: PdfSettings | None = None) -> None:
        """Initialize the converter.

        Args:
            settings: Conversion limits and the models' location.

        Raises:
            ImportError: Docling is not installed.
        """

        try:
            import docling  # noqa: F401
        except ImportError as exc:
            raise ImportError("PDF conversion needs Docling: install juena-core[pdf]") from exc
        self.settings = settings or PdfSettings()
        self._converter: Any = None
        self._lock = threading.Lock()

    def _get(self) -> Any:
        with self._lock:
            if self._converter is None:
                from docling.datamodel.accelerator_options import AcceleratorOptions
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
                from docling.document_converter import DocumentConverter, PdfFormatOption

                options = PdfPipelineOptions(
                    do_ocr=False,
                    do_table_structure=True,
                    document_timeout=self.settings.timeout_seconds,
                    artifacts_path=self.settings.artifacts_path,
                    accelerator_options=AcceleratorOptions(num_threads=self.settings.num_threads),
                )
                options.table_structure_options.mode = TableFormerMode.FAST
                self._converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
                )
            return self._converter

    def __call__(self, content: bytes, filename: str) -> str:
        """Convert one PDF.

        Args:
            content: The PDF's bytes.
            filename: The upload's name, for Docling and for messages.

        Returns:
            The PDF as Markdown.

        Raises:
            ValueError: The PDF has too many pages, took too long, could not
                be read, or has no extractable text.
        """

        from docling.datamodel.base_models import ConversionStatus, DocumentStream

        result = self._get().convert(
            DocumentStream(name=filename, stream=BytesIO(content)),
            raises_on_error=False,
            max_num_pages=self.settings.max_pages,
        )
        if result.status is not ConversionStatus.SUCCESS:
            if any("max_num_pages" in error.error_message for error in result.errors):
                raise ValueError(f"'{filename}' has more than {self.settings.max_pages} pages, the limit.")
            if result.has_timeout_errors():
                raise ValueError(f"Converting '{filename}' took longer than {self.settings.timeout_seconds:g} seconds.")
            raise ValueError(f"'{filename}' could not be converted to Markdown; is it a valid PDF?")
        return document_markdown(result.document, filename)

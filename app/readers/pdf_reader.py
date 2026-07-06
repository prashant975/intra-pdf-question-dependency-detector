from pathlib import Path
import fitz

from app.models.document import Document
from app.models.page import Page
from app.models.block import Block


class PDFReader:
    """
    Production PDF Reader.

    Responsibilities
    ----------------
    ✔ Read PDF
    ✔ Read Metadata
    ✔ Read Pages
    ✔ Preserve Layout
    ✔ Preserve Typography
    """

    def __init__(self, pdf_path):

        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

    # ---------------------------------------------------------

    def read(self) -> Document:

        pdf = fitz.open(self.pdf_path)

        document = Document(
            filename=self.pdf_path.name
        )

        for page_index, pdf_page in enumerate(pdf):

            page = self._build_page(
                pdf_page,
                page_index + 1
            )

            document.pages.append(page)

        pdf.close()

        return document

    # ---------------------------------------------------------

    def _build_page(
        self,
        pdf_page,
        page_number
    ) -> Page:

        page = Page(
            page_number=page_number,

            text=pdf_page.get_text(),

            metadata={
                "width": pdf_page.rect.width,
                "height": pdf_page.rect.height,
                "rotation": pdf_page.rotation
            }
        )

        page.blocks = self._extract_blocks(
            pdf_page,
            page_number
        )

        return page

    # ---------------------------------------------------------

    def _extract_blocks(
        self,
        pdf_page,
        page_number
    ):

        extracted_blocks = []

        data = pdf_page.get_text("dict", sort=True)

        block_number = 0

        for block in data["blocks"]:

            if block["type"] != 0:
                continue

            lines = block.get("lines", [])

            if not lines:
                continue

            text_lines = []

            font_name = ""
            font_size = 0.0
            is_bold = False

            for line in lines:

                spans = line.get("spans", [])

                line_parts = []

                for span in spans:

                    text = span["text"].strip()

                    if not text:
                        continue

                    line_parts.append(text)

                    if not font_name:
                        font_name = span.get("font", "")

                    if font_size == 0:
                        font_size = span.get("size", 0)

                    if "bold" in span.get("font", "").lower():
                        is_bold = True

                if line_parts:
                    text_lines.append(" ".join(line_parts))

            final_text = "\n".join(text_lines).strip()

            if not final_text:
                continue

            x0, y0, x1, y1 = block["bbox"]

            extracted_blocks.append(

                Block(

                    page_number=page_number,

                    block_number=block_number,

                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,

                    text=final_text,

                    font_name=font_name,

                    font_size=font_size,

                    is_bold=is_bold,

                    metadata={
                        "line_count": len(lines),
                        "block_type": block["type"]
                    }

                )

            )

            block_number += 1

        return extracted_blocks

    # ---------------------------------------------------------

    def page_count(self):

        pdf = fitz.open(self.pdf_path)

        count = len(pdf)

        pdf.close()

        return count

    # ---------------------------------------------------------

    def document_metadata(self):

        pdf = fitz.open(self.pdf_path)

        metadata = pdf.metadata

        pdf.close()

        return metadata
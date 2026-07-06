from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class Block:
    """
    Represents a single text block extracted from a PDF page.

    A block is a rectangular region containing one or more lines of text.
    """

    # Page where block belongs
    page_number: int

    # Block number on the page
    block_number: int

    # Bounding Box
    x0: float
    y0: float
    x1: float
    y1: float

    # Extracted text
    text: str

    # Typography (used for layout analysis)
    font_name: str = ""
    font_size: float = 0.0
    is_bold: bool = False

    # Extra information
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "block_number": self.block_number,
            "text": self.text,
            "bbox": [
                self.x0,
                self.y0,
                self.x1,
                self.y1
            ],
            "font_name": self.font_name,
            "font_size": self.font_size,
            "is_bold": self.is_bold,
            "metadata": self.metadata
        }

    def __repr__(self):
        preview = self.text.replace("\n", " ")

        if len(preview) > 60:
            preview = preview[:60] + "..."

        return (
            f"Block("
            f"page={self.page_number}, "
            f"id={self.block_number}, "
            f"font={self.font_size:.1f}, "
            f"bold={self.is_bold}, "
            f"text='{preview}')"
        )
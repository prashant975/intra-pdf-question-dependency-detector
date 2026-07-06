from __future__ import annotations

from copy import deepcopy

from app.models.block import Block
from app.models.document import Document
from app.models.page import Page


class BlockMerger:
    """
    Merges fragmented PDF text blocks into logical blocks based on layout.

    Responsibilities:
        - Remove empty blocks
        - Merge adjacent text fragments
        - Preserve layout information

    This class DOES NOT identify questions or options.
    """

    def __init__(
        self,
        max_vertical_gap: float = 12.0,
        max_horizontal_offset: float = 25.0,
    ):
        self.max_vertical_gap = max_vertical_gap
        self.max_horizontal_offset = max_horizontal_offset

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def merge_document(self, document: Document) -> Document:
        """
        Merge blocks for every page in the document.
        """

        pages = []

        for page in document.pages:
            pages.append(self.merge_page(page))

        document.pages = pages
        return document

    def merge_page(self, page: Page) -> Page:
        """
        Merge fragmented blocks on a single page.
        """

        blocks = self._prepare_blocks(page.blocks)

        if not blocks:
            page.blocks = []
            return page

        merged_blocks = []

        current = deepcopy(blocks[0])

        for nxt in blocks[1:]:

            if self.should_merge(current, nxt):
                current = self.merge_blocks(current, nxt)
            else:
                merged_blocks.append(current)
                current = deepcopy(nxt)

        merged_blocks.append(current)

        page.blocks = merged_blocks
        return page

    # ---------------------------------------------------------
    # Merge Logic
    # ---------------------------------------------------------

    def should_merge(self, first: Block, second: Block) -> bool:
        """
        Decide whether two blocks belong to the same paragraph.
        """

        if first.page_number != second.page_number:
            return False

        gap = second.y0 - first.y1

        if gap > self.max_vertical_gap:
            return False

        if abs(first.x0 - second.x0) > self.max_horizontal_offset:
            return False

        return True

    def merge_blocks(self, first: Block, second: Block) -> Block:
        """
        Merge two adjacent blocks into one.
        """

        merged = deepcopy(first)

        merged.text = (
            first.text.rstrip()
            + " "
            + second.text.lstrip()
        ).strip()

        merged.x0 = min(first.x0, second.x0)
        merged.y0 = min(first.y0, second.y0)

        merged.x1 = max(first.x1, second.x1)
        merged.y1 = max(first.y1, second.y1)

        return merged

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    def _prepare_blocks(self, blocks: list[Block]) -> list[Block]:
        """
        Remove empty blocks and sort in reading order.
        """

        cleaned = [
            block
            for block in blocks
            if block.text and block.text.strip()
        ]

        cleaned.sort(
            key=lambda b: (
                b.y0,
                b.x0,
            )
        )

        return cleaned
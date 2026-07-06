from statistics import median
from typing import List

from app.models.block import Block


class LayoutAnalyzer:
    """
    Detects page layout and restores natural reading order.

    Responsibilities
    ----------------
    ✔ Detect one-column / two-column pages
    ✔ Sort blocks into human reading order
    ✔ Preserve block information

    It does NOT:
    -------------
    ✘ Merge questions
    ✘ Remove headers
    ✘ Parse options
    """

    def reorder(self, blocks: List[Block]) -> List[Block]:

        if len(blocks) <= 5:
            return sorted(
                blocks,
                key=lambda b: (b.y0, b.x0)
            )

        if self._is_two_column(blocks):
            return self._reorder_two_columns(blocks)

        return sorted(
            blocks,
            key=lambda b: (b.y0, b.x0)
        )

    # -----------------------------------------------------

    def _is_two_column(
        self,
        blocks: List[Block]
    ) -> bool:
        """
        Detect whether the page is likely two-column.
        """

        centers = sorted(
            block.center_x
            for block in blocks
        )

        page_left = min(block.x0 for block in blocks)
        page_right = max(block.x1 for block in blocks)

        page_width = page_right - page_left

        split = median(centers)

        left = sum(
            1
            for c in centers
            if c < split
        )

        right = len(centers) - left

        if left < 3 or right < 3:
            return False

        imbalance = abs(left - right)

        return (
            imbalance <= len(blocks) * 0.40
            and page_width > 350
        )

    # -----------------------------------------------------

    def _reorder_two_columns(
        self,
        blocks: List[Block]
    ) -> List[Block]:

        centers = [
            block.center_x
            for block in blocks
        ]

        split = median(centers)

        left_column = []
        right_column = []

        for block in blocks:

            if block.center_x <= split:
                left_column.append(block)
            else:
                right_column.append(block)

        left_column.sort(
            key=lambda b: (
                b.y0,
                b.x0
            )
        )

        right_column.sort(
            key=lambda b: (
                b.y0,
                b.x0
            )
        )

        return left_column + right_column
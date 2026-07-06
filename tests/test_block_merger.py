import pytest

from app.models.block import Block
from app.models.page import Page
from app.parsers.block_merger import BlockMerger


def create_page(blocks):
    return Page(
        page_number=1,
        text="",
        metadata={"width": 595, "height": 842},
        blocks=blocks,
    )


def create_block(
    block_number,
    text,
    x0,
    y0,
    x1,
    y1,
):
    return Block(
        page_number=1,
        block_number=block_number,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        text=text,
    )


# ---------------------------------------------------------
# Empty Block Removal
# ---------------------------------------------------------

def test_remove_empty_blocks():

    page = create_page([
        create_block(1, "", 50, 50, 200, 70),
        create_block(2, "   ", 50, 80, 200, 100),
        create_block(3, "Hello World", 50, 110, 200, 130),
    ])

    merger = BlockMerger()

    merged_page = merger.merge_page(page)

    assert len(merged_page.blocks) == 1
    assert merged_page.blocks[0].text == "Hello World"


# ---------------------------------------------------------
# Merge Adjacent Blocks
# ---------------------------------------------------------

def test_merge_adjacent_blocks():

    page = create_page([
        create_block(
            1,
            "What is the SI unit",
            50,
            100,
            300,
            120,
        ),
        create_block(
            2,
            "of force?",
            52,
            123,
            220,
            143,
        ),
    ])

    merger = BlockMerger(max_vertical_gap=10)

    merged_page = merger.merge_page(page)

    assert len(merged_page.blocks) == 1

    assert (
        merged_page.blocks[0].text
        == "What is the SI unit of force?"
    )


# ---------------------------------------------------------
# Do Not Merge Distant Blocks
# ---------------------------------------------------------

def test_do_not_merge_large_vertical_gap():

    page = create_page([
        create_block(
            1,
            "Question",
            50,
            100,
            250,
            120,
        ),
        create_block(
            2,
            "Another Block",
            50,
            180,
            250,
            200,
        ),
    ])

    merger = BlockMerger(max_vertical_gap=12)

    merged_page = merger.merge_page(page)

    assert len(merged_page.blocks) == 2


# ---------------------------------------------------------
# Do Not Merge Different Indentation
# ---------------------------------------------------------

def test_do_not_merge_large_horizontal_offset():

    page = create_page([
        create_block(
            1,
            "Question",
            50,
            100,
            250,
            120,
        ),
        create_block(
            2,
            "Indented Text",
            120,
            123,
            300,
            143,
        ),
    ])

    merger = BlockMerger(max_horizontal_offset=20)

    merged_page = merger.merge_page(page)

    assert len(merged_page.blocks) == 2


# ---------------------------------------------------------
# Reading Order
# ---------------------------------------------------------

def test_blocks_are_sorted_before_merging():

    page = create_page([
        create_block(
            2,
            "Second",
            50,
            130,
            200,
            150,
        ),
        create_block(
            1,
            "First",
            50,
            100,
            200,
            120,
        ),
    ])

    merger = BlockMerger()

    merged_page = merger.merge_page(page)

    assert merged_page.blocks[0].text == "First Second"


# ---------------------------------------------------------
# Bounding Box Update
# ---------------------------------------------------------

def test_bounding_box_updates_after_merge():

    page = create_page([
        create_block(
            1,
            "Hello",
            50,
            100,
            200,
            120,
        ),
        create_block(
            2,
            "World",
            52,
            123,
            250,
            145,
        ),
    ])

    merger = BlockMerger(max_vertical_gap=10)

    merged_page = merger.merge_page(page)

    block = merged_page.blocks[0]

    assert block.x0 == 50
    assert block.y0 == 100
    assert block.x1 == 250
    assert block.y1 == 145


# ---------------------------------------------------------
# Single Block
# ---------------------------------------------------------

def test_single_block_page():

    page = create_page([
        create_block(
            1,
            "Only Block",
            50,
            100,
            200,
            120,
        )
    ])

    merger = BlockMerger()

    merged_page = merger.merge_page(page)

    assert len(merged_page.blocks) == 1
    assert merged_page.blocks[0].text == "Only Block"
from app.config import INPUT_DIR
from app.parsers.layout_analyzer import LayoutAnalyzer
from app.readers.pdf_reader import PDFReader


reader = PDFReader(INPUT_DIR / "neet.pdf")

document = reader.read()

page = document.pages[0]

print("=" * 80)
print("Before")
print("=" * 80)

for block in page.blocks[:20]:
    print(
        block.block_number,
        f"x={block.center_x:.1f}",
        block.text.split("\n")[0]
    )

layout = LayoutAnalyzer()

ordered = layout.reorder(page.blocks)

print()
print("=" * 80)
print("After")
print("=" * 80)

for block in ordered[:20]:
    print(
        block.block_number,
        f"x={block.center_x:.1f}",
        block.text.split("\n")[0]
    )
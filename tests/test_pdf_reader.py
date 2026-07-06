from app.readers.pdf_reader import PDFReader
from app.config import INPUT_DIR


def print_separator():
    print("=" * 100)


def main():
    pdf_path = INPUT_DIR / "neet.pdf"

    reader = PDFReader(pdf_path)

    document = reader.read()

    print_separator()
    print(f"Document : {document.filename}")
    print(f"Total Pages : {len(document.pages)}")
    print_separator()

    for page in document.pages:

        print(f"\nPAGE {page.page_number}")
        print("-" * 100)

        print(f"Total Blocks : {len(page.blocks)}")
        print(f"Page Type    : {page.page_type}")
        print()

        for block in page.blocks:

            print(f"Block #{block.block_number}")

            print(
                f"BBox : "
                f"({block.x0:.1f}, {block.y0:.1f}) "
                f"-> "
                f"({block.x1:.1f}, {block.y1:.1f})"
            )

            print(f"Font      : {block.font_name}")
            print(f"Font Size : {block.font_size:.1f}")
            print(f"Bold      : {block.is_bold}")

            preview = block.text.replace("\n", " ")

            if len(preview) > 120:
                preview = preview[:120] + "..."

            print(f"Text : {preview}")

            print("-" * 100)


if __name__ == "__main__":
    main()
"""Cut the poster into A4 pages for printing.

    python scripts/figures/poster_sheets.py POSTER.pdf [--page 2] [--sheets 6|9]

POSTER.pdf is the Google Slides poster exported as PDF (File > Download > PDF). The poster
slide (48 x 36 in) is a 3 x 3 grid of 16 x 12 in sheets; each becomes one A4 landscape page
at 69%, vector content kept. The first 6 sheets (top two rows) are the complete poster; the
last row adds detail. Writes docs/poster/poster-a4-<n>-sheets.pdf. Print at actual size
(100%); each page is labelled with its row and column in the bottom-right corner.
"""

import argparse
from pathlib import Path

import pymupdf

ROWS, COLUMNS = 3, 3
A4_LANDSCAPE = pymupdf.Rect(0, 0, 842, 595)
OUT = Path(__file__).resolve().parents[2] / "docs" / "poster"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("poster")
    parser.add_argument("--page", type=int, default=2, help="the poster slide, counting from 1")
    parser.add_argument("--sheets", type=int, default=9, choices=(6, 8, 9),
                        help="6: top two rows; 8: also the first two sheets of the last row")
    args = parser.parse_args()

    source = pymupdf.open(args.poster)
    page = source[args.page - 1]
    width, height = page.rect.width / COLUMNS, page.rect.height / ROWS
    scale = min(A4_LANDSCAPE.width / width, A4_LANDSCAPE.height / height)
    left = (A4_LANDSCAPE.width - width * scale) / 2
    top = (A4_LANDSCAPE.height - height * scale) / 2

    out = pymupdf.open()
    cells = [(row, column) for row in range(ROWS) for column in range(COLUMNS)]
    for row, column in cells[:args.sheets]:
        sheet = out.new_page(width=A4_LANDSCAPE.width, height=A4_LANDSCAPE.height)
        clip = pymupdf.Rect(column * width, row * height, (column + 1) * width,
                            (row + 1) * height)
        target = pymupdf.Rect(left, top, left + width * scale, top + height * scale)
        sheet.show_pdf_page(target, source, args.page - 1, clip=clip)
        sheet.insert_text((A4_LANDSCAPE.width - 62, A4_LANDSCAPE.height - 14),
                          f"row {row + 1}, column {column + 1}", fontsize=6,
                          color=(0.6, 0.6, 0.6))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"poster-a4-{args.sheets}-sheets.pdf"
    out.save(path, garbage=3, deflate=True)
    print(f"wrote {path}: {len(out)} A4 pages at {scale:.0%}")


if __name__ == "__main__":
    main()

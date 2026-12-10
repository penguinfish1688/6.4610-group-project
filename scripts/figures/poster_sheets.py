"""Cut the poster into 4 x 4 US Letter sheets that join into one large poster.

    python scripts/figures/poster_sheets.py POSTER.pdf [--page 2]

POSTER.pdf is the Google Slides file "6.4610 Project Poster" exported as PDF. Its poster slide
is 48 x 36 in. Google's export shrinks every picture to at most 2,048 pixels wide, so the
script first puts back the full-resolution figures (from git, see ORIGINALS) and writes the
whole poster to docs/poster/poster-48x36.pdf. Then it writes two sets of 16 landscape Letter
sheets, each with a page of assembly instructions first and vector text kept:

- poster-letter-borderless.pdf: for printers with borderless printing. The picture runs to
  every paper edge, so the sheets butt together with nothing to cut. 44 x 33 in.
- poster-letter-trim.pdf: for any printer. Each sheet keeps a 0.3 in margin and repeats the
  first 0.4 in of the sheets to its right and below. Cut the left and top margins off along
  grey lines and lay each cut edge on its neighbour's grey line. 40 x 30 in.
"""

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "poster"

# Figures on the poster slide, as "commit:name" for docs/figures/poster/<name>.png; the commit
# is the one in the image's URL on the slide. Matched to the exported images by shape.
ORIGINALS = ["7a3220e:full_duplex", "7a3220e:architecture", "7a3220e:conditions",
             "7a3220e:avqa_results", "7a3220e:matching_results", "7a3220e:example_failure",
             "7c4fe74:picture_over_sound", "7f2d907:early_responses", "4afe297:fdb_comparison"]

INCH = 72
SHEET = pymupdf.Rect(0, 0, 11 * INCH, 8.5 * INCH)  # US Letter, landscape
ROWS, COLUMNS = 4, 4
ROW_NAMES = "ABCD"
GUIDE = (0.62, 0.62, 0.62)
RED = (0.64, 0.12, 0.2)

# Borderless: the 4 x 4 sheets make 44 x 34 in; the poster fills the width (44 x 33 in),
# with half an inch of white above and below.
BORDERLESS_SCALE = 44 / 48
BORDERLESS_TOP = 0.5 * INCH
# Trim: 0.3 in margins that any printer can print inside, a 0.4 in repeated strip.
TRIM_SCALE = 40 / 48
MARGIN = 0.3 * INCH
OVERLAP = 0.4 * INCH


def original(spec):
    commit, name = spec.split(":")
    data = subprocess.run(["git", "show", f"{commit}:docs/figures/poster/{name}.png"],
                          cwd=ROOT, capture_output=True, check=True).stdout
    return name, data


def restore_figures(doc, page_number):
    """Swap each exported (shrunk) picture for its full-resolution original. A picture is
    matched by width-to-height ratio, then checked by comparing the two images' pixels."""
    page = doc[page_number]
    candidates = [original(spec) for spec in ORIGINALS]
    replaced = []
    for xref, *_ in page.get_images(full=True):
        exported = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("L")
        ratio = exported.width / exported.height
        for name, data in candidates:
            full = Image.open(io.BytesIO(data))
            if abs(full.width / full.height / ratio - 1) > 0.01:
                continue
            small = full.convert("L").resize(exported.size, Image.Resampling.BILINEAR)
            difference = np.abs(np.asarray(small, float) - np.asarray(exported, float)).mean()
            if difference < 6:  # mean difference in grey level, out of 255
                page.replace_image(xref, stream=data)
                replaced.append(f"{name} ({exported.width} -> {full.width} px)")
                break
    return replaced


def place(page, poster, scale, origin, visible):
    """Draw the part of the poster that lands in `visible` (sheet coordinates), where a
    poster point p lands at p * scale - origin."""
    clip = pymupdf.Rect((visible.x0 + origin.x) / scale, (visible.y0 + origin.y) / scale,
                        (visible.x1 + origin.x) / scale, (visible.y1 + origin.y) / scale)
    clip &= poster.rect
    if clip.is_empty:
        return None
    target = pymupdf.Rect(clip.x0 * scale - origin.x, clip.y0 * scale - origin.y,
                          clip.x1 * scale - origin.x, clip.y1 * scale - origin.y)
    page.show_pdf_page(target, poster.parent, poster.number, clip=clip)
    return target


def borderless_sheet(out, poster, row, column):
    page = out.new_page(width=SHEET.width, height=SHEET.height)
    origin = pymupdf.Point(column * SHEET.width, row * SHEET.height - BORDERLESS_TOP)
    place(page, poster, BORDERLESS_SCALE, origin, SHEET)


def borderless_cells(poster):
    """Each sheet's area in poster coordinates, for the instructions' thumbnail."""
    s = BORDERLESS_SCALE
    return [pymupdf.Rect(c * SHEET.width / s, (r * SHEET.height - BORDERLESS_TOP) / s,
                         (c + 1) * SHEET.width / s, ((r + 1) * SHEET.height - BORDERLESS_TOP) / s)
            & poster.rect for r in range(ROWS) for c in range(COLUMNS)]


def trim_sheet(out, poster, row, column):
    page = out.new_page(width=SHEET.width, height=SHEET.height)
    cell_w = poster.rect.width / COLUMNS * TRIM_SCALE
    cell_h = poster.rect.height / ROWS * TRIM_SCALE
    origin = pymupdf.Point(column * cell_w - MARGIN, row * cell_h - MARGIN)
    visible = pymupdf.Rect(MARGIN, MARGIN, MARGIN + cell_w + OVERLAP, MARGIN + cell_h + OVERLAP)
    place(page, poster, TRIM_SCALE, origin, visible)
    # Cut lines through the whole sheet, just outside the picture so none of the line stays.
    edge = MARGIN - 0.5
    if column > 0:
        page.draw_line((edge, 0), (edge, SHEET.height), color=GUIDE, width=0.5)
    if row > 0:
        page.draw_line((0, edge), (SHEET.width, edge), color=GUIDE, width=0.5)
    # Name in the corner that the next sheets cover (only the bottom row's stays visible).
    page.insert_text((MARGIN + cell_w + 4, MARGIN + cell_h + 20), f"{ROW_NAMES[row]}{column + 1}",
                     fontsize=10, color=GUIDE)


def trim_cells(poster):
    w, h = poster.rect.width / COLUMNS, poster.rect.height / ROWS
    return [pymupdf.Rect(c * w, r * h, (c + 1) * w, (r + 1) * h)
            for r in range(ROWS) for c in range(COLUMNS)]


def instructions(out, poster, title, cells, steps):
    page = out.new_page(width=SHEET.width, height=SHEET.height)
    left = 0.6 * INCH
    page.insert_text((left, 0.75 * INCH), title, fontsize=16, fontname="hebo")
    # Thumbnail of the poster with each sheet's area outlined and named.
    box = pymupdf.Rect(left, 1.0 * INCH, left + 6.2 * INCH, 1.0 * INCH + 4.65 * INCH)
    page.show_pdf_page(box, poster.parent, poster.number)
    page.draw_rect(box, color=GUIDE, width=0.5)
    k = box.width / poster.rect.width
    for index, cell in enumerate(cells):
        rect = pymupdf.Rect(box.x0 + cell.x0 * k, box.y0 + cell.y0 * k,
                            box.x0 + cell.x1 * k, box.y0 + cell.y1 * k)
        page.draw_rect(rect, color=RED, width=0.8)
    for index, cell in enumerate(cells):  # labels last, so no grid line crosses them
        text = f"{ROW_NAMES[index // COLUMNS]}{index % COLUMNS + 1}, page {index + 2}"
        x, y = box.x0 + cell.x0 * k + 3, box.y0 + cell.y0 * k + 3
        width = pymupdf.get_text_length(text, fontname="hebo", fontsize=7.5)
        page.draw_rect(pymupdf.Rect(x, y, x + width + 6, y + 12), color=None, fill=(1, 1, 1))
        page.insert_text((x + 3, y + 9), text, fontsize=7.5, fontname="hebo", color=RED)
    room = page.insert_textbox(pymupdf.Rect(box.x1 + 0.3 * INCH, box.y0,
                                            SHEET.width - 0.5 * INCH, SHEET.height - 0.9 * INCH),
                               steps, fontsize=9, lineheight=1.2)
    assert room >= 0, "instructions do not fit"
    y = SHEET.height - 0.75 * INCH
    page.draw_rect(pymupdf.Rect(left, y, left + 2 * INCH, y + 0.12 * INCH),
                   color=None, fill=(0, 0, 0))
    page.insert_text((left + 2 * INCH + 8, y + 8),
                     "This bar must measure exactly 2 inches when printed.", fontsize=9)


BORDERLESS_STEPS = (
    "1. Use a printer with borderless printing (most inkjets have it; most laser printers do "
    "not). Print pages 2-17 on US Letter, landscape, borderless, at Actual size (100%), not "
    "\"Fit to page\". If the printer offers a borderless \"extension\" or \"expansion\" "
    "setting, set it to the minimum.\n\n"
    "2. The sheets come in reading order: page 2 is A1 (top left), page 5 is A4, page 17 is "
    "D4 (bottom right). They carry no labels, so number the backs in pencil as they come "
    "out of the printer.\n\n"
    "3. Lay the sheets face up and butt the edges together, with no overlap, so the "
    "picture lines up. Tape the seams on the back, joining two sheets at a time.\n\n"
    "Finished size: 44 x 34 in (the poster is 44 x 33 in), which fits a 48 x 36 in board.\n\n"
    "If the printer cannot print borderless, it leaves about 0.2 in of white on every edge "
    "and cuts content at the seams. Use poster-letter-trim.pdf instead.")

TRIM_STEPS = (
    "1. Print pages 2-17 on US Letter, landscape, at Actual size (100%), not \"Fit to "
    "page\". Any printer works.\n\n"
    "2. Lay the sheets out as in the picture: A1 at the top left, D4 at the bottom right. "
    "Each sheet's name is in small grey type near its bottom-right corner.\n\n"
    "3. Cut the white margin off along the thin grey line at the left edge of every sheet in "
    "columns 2-4, and at the top edge of every sheet in rows B-D. Cutting slightly inside "
    "the line is fine.\n\n"
    "4. Join each row from left to right: lay the next sheet over the right edge of the "
    "sheet before it and slide it until the picture lines up. The sheet underneath repeats "
    "the first 0.4 in, so the seam shows no gap. Glue the hidden strip, or tape the seam on "
    "the back.\n\n"
    "5. Join the rows from top to bottom the same way.\n\n"
    "Finished size: 40 x 30 in, which fits a 48 x 36 in board with a border.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("poster", help="the Google Slides file exported as PDF")
    parser.add_argument("--page", type=int, default=2, help="the poster slide, counting from 1")
    args = parser.parse_args()

    source = pymupdf.open(args.poster)
    full = pymupdf.open()
    full.insert_pdf(source, from_page=args.page - 1, to_page=args.page - 1)
    for line in restore_figures(full, 0):
        print("full resolution:", line)
    OUT.mkdir(parents=True, exist_ok=True)
    full.save(OUT / "poster-48x36.pdf", garbage=3, deflate=True)
    poster = full[0]

    for name, title, cells, steps, draw in (
            ("borderless", "Poster on 16 borderless Letter sheets", borderless_cells(poster),
             BORDERLESS_STEPS, borderless_sheet),
            ("trim", "Poster on 16 Letter sheets, any printer", trim_cells(poster),
             TRIM_STEPS, trim_sheet)):
        out = pymupdf.open()
        instructions(out, poster, title, cells, steps)
        for row in range(ROWS):
            for column in range(COLUMNS):
                draw(out, poster, row, column)
        path = OUT / f"poster-letter-{name}.pdf"
        out.save(path, garbage=3, deflate=True)
        print(f"wrote {path} ({len(out)} pages)")


if __name__ == "__main__":
    main()

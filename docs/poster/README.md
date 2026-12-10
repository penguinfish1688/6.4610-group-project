# Poster print files

| File | What it is | Finished size |
|---|---|---|
| `poster-48x36.pdf` | The whole poster on one page, with full-resolution figures. Send this to a large-format printer (print at 36 × 48 in; the printer's roll is 42 in wide). | 48 × 36 in |
| `poster-letter-borderless.pdf` | 16 US Letter sheets (4 × 4) whose picture runs to every paper edge. Needs a printer with borderless printing; the sheets butt together with nothing to cut. | 44 × 34 in |
| `poster-letter-cut.pdf` | 16 US Letter sheets for any printer. Cut every sheet on its four grey lines and butt the pieces together. The picture runs 1/8 in past each line, so a cut slightly outside a line shows picture, not white. | 40.8 × 30.6 in |

Page 1 of each Letter file explains how to put it together and has a 2-inch bar to check that
the printer did not rescale. Print at Actual size (100%), never "Fit to page".

Source: the slide `poster_main` (slide 2) of the Google Slides file "6.4610 Project Poster";
slide 1 is the original poster. After editing the slide, download the deck as PDF and run

    python scripts/figures/poster_sheets.py "6.4610 Project Poster.pdf"

Google's PDF export shrinks pictures to 2,048 pixels wide, so the script swaps the
full-resolution figures back in from git. If you change a figure on the slide, update
`ORIGINALS` in the script to the commit in the new image's URL.

`scripts/figures/poster_free.py` holds the slide's layout and text and writes the Google
Slides requests that built it; `scripts/figures/poster_figures.py` renders its figures.

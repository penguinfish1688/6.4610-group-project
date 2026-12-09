# Poster on A4 sheets

| File | Pages | Size when the sheets touch |
|---|---|---|
| `poster-a4-6-sheets.pdf` | The complete poster: 3 columns × 2 rows | 35 × 16.5 in |
| `poster-a4-8-sheets.pdf` | Adds two test examples and early answers below the first two columns | 35 × 25 in, bottom-right corner empty |
| `poster-a4-9-sheets.pdf` | Also adds v1 memorization (bottom right, the least important sheet) | 35 × 25 in |

The Key results sheet (top right) has a dashed box for the demo QR code: paste the QR image
over it in Google Slides and delete the box.

Print on A4 landscape at actual size (100%, not "fit"). Each page has its row and column
in small grey type at the bottom right.

Source: slide 2 of the Google Slides file "6.4610 Project Poster" (slide 1 is the earlier
version). The slide is 48 × 36 in, a 3 × 3 grid of 16 × 12 in sheets, so nothing crosses a
paper edge. After editing it, download it as PDF and run

    python scripts/figures/poster_sheets.py poster.pdf --sheets 6   # or 8, 9

`scripts/figures/poster_layout.py` holds the slide's text and layout and writes the Google
Slides requests that built it; `scripts/figures/poster_figures.py` renders its figures.

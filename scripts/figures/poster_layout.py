"""Lay out the poster and write the Google Slides requests that build it.

The poster is one 48 x 36 in Google Slides page, cut into a 3 x 3 grid of 16 x 12 in sheets.
Each sheet prints on one A4 landscape page at 69% (poster_sheets.py), so no figure or
sentence crosses a paper edge. Sheets read left to right, top to bottom. The top two rows
are the complete poster (6 sheets); the bottom row adds detail when 9 sheets fit.

    python scripts/figures/poster_layout.py OUTPUT_DIR

writes row1.json ... row3.json, each a request list for one batchUpdate; row1.json first
adds the poster as a new blank slide after the existing one. Text is measured
with Times New Roman, which has the same metrics as Tinos, the poster's font.
"""

import json
import re
import sys
from pathlib import Path

from PIL import ImageFont

SLIDE = "poster_a4_grid"  # a new slide after the original poster, which is kept
REPLACES = "poster_a4_sheets"  # an earlier draft of this slide, deleted first
IMAGES = ("https://raw.githubusercontent.com/penguinfish1688/6.4610-group-project/"
          "6f5edac076777a32bf465475f4b9d1ba9061f235/docs/figures/poster/")
ASPECT = {"full_duplex": 2.245, "architecture": 2.038, "conditions": 3.907,
          "avqa_results": 1.572, "picture_over_sound": 2.167, "examples": 2.050, "matching_results": 1.717,
          "early_responses": 1.260, "fdb_results": 4.234, "train_vs_heldout": 2.901}
FONT = "Tinos"
MEASURE = {(False, False): "times.ttf", (True, False): "timesbd.ttf",
           (False, True): "timesi.ttf", (True, True): "timesbi.ttf"}
INK, GREY, RED = "#1d1d1d", "#5c5c5c", "#a31f34"
MODEL_COLOUR = {"v2": "#257de0", "v1": "#f47230", "D2": "#00b894"}  # as in the charts
HEADING, BODY, NOTE = 52, 32, 26
PREFIX = "g9"  # object IDs; Google's own layout IDs look like p11_i2, so avoid "p"
GRAY_FILL, NEW_FILL, NEW_FILL_2 = "#e4e4e4", "#e6f0fc", "#c9ddf7"
EMU = 914400
SHEET_W, SHEET_H = 16, 12
LEFT, RIGHT, TOP, BOTTOM = 0.7, 15.3, 0.6, 11.35
WIDTH = RIGHT - LEFT
INSET = 0.1      # Slides' text box padding on each side, in inches
LINE = 1.17      # line height as a multiple of the font size
BULLET = 0.42    # indent that bullets add, in inches


def rgb(hex_colour):
    value = hex_colour.lstrip("#")
    return {"red": round(int(value[0:2], 16) / 255, 3), "green": round(int(value[2:4], 16) / 255, 3),
            "blue": round(int(value[4:6], 16) / 255, 3)}


def box(x, y, w, h):
    return {"pageObjectId": SLIDE,
            "size": {"width": {"magnitude": round(w * EMU), "unit": "EMU"},
                     "height": {"magnitude": round(h * EMU), "unit": "EMU"}},
            "transform": {"scaleX": 1, "scaleY": 1, "translateX": round(x * EMU),
                          "translateY": round(y * EMU), "unit": "EMU"}}


def runs(markup):
    """Split '**bold** text' into plain text and the bold ranges."""
    text, bold, position = "", [], 0
    for k, part in enumerate(re.split(r"\*\*", markup)):
        if k % 2:
            bold.append((position, position + len(part)))
        text += part
        position += len(part)
    return text, bold


def lines_needed(text, size, width, bold=False, italic=False):
    font = ImageFont.truetype(MEASURE[bold, italic], size * 4)  # 4 px per point
    limit = width * 72 * 4
    total = 0
    for paragraph in text.split("\n"):
        line, count = "", 1
        for word in paragraph.split(" "):
            trial = f"{line} {word}".strip()
            if font.getlength(trial) > limit and line:
                count, line = count + 1, word
            else:
                line = trial
        total += count
    return total


class Sheet:
    """One sheet of the grid, or with origin and size, any rectangle (a poster section)."""

    def __init__(self, row, col, requests, *, origin=None, size=None):
        self.row, self.col, self.requests = row, col, requests
        if size:
            self.x0, self.y0 = origin
            self.left, self.right, self.top, self.bottom = 0.0, size[0], 0.0, size[1]
        else:
            self.x0, self.y0 = col * SHEET_W, row * SHEET_H
            self.left, self.right, self.top, self.bottom = LEFT, RIGHT, TOP, BOTTOM
        self.width = self.right - self.left
        self.y = self.top
        self.count = 0

    def id(self, kind):
        self.count += 1
        return f"{PREFIX}_{self.row}{self.col}_{kind}{self.count}"

    def at(self, x, y):
        return self.x0 + x, self.y0 + y

    def check(self, bottom, what):
        if bottom > self.bottom + 1e-6:
            print(f"!! sheet {self.row + 1}-{self.col + 1}: {what} ends at {bottom:.2f} in "
                  f"(limit {self.bottom:.2f})", file=sys.stderr)

    def text(self, markup, size, *, x=None, width=None, y=None, colour=INK, bold=False,
             italic=False, bullets=None, space=0.0, gap=0.25, align=None, space_below=0):
        """A text box; markup uses **bold** and newlines between paragraphs. Returns its
        bottom edge and moves the sheet's cursor below it unless y is given."""
        x = self.left if x is None else x
        width = self.right - x if width is None else width
        text, bold_ranges = runs(markup)
        usable = width - 2 * INSET - (BULLET if bullets else 0)
        n = lines_needed(text, size, usable, bold=bold, italic=italic)
        paragraphs = text.count("\n") + 1
        height = (n * size * LINE + (paragraphs - 1) * space_below) / 72 + 0.16 + space
        top = self.y if y is None else y
        shape = self.id("t")
        self.requests += [
            {"createShape": {"objectId": shape, "shapeType": "TEXT_BOX",
                             "elementProperties": box(*self.at(x, top), width, height)}},
            {"insertText": {"objectId": shape, "text": text}},
            {"updateTextStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                 "style": {"fontFamily": FONT,
                                           "fontSize": {"magnitude": size, "unit": "PT"},
                                           "foregroundColor": {"opaqueColor": {"rgbColor": rgb(colour)}},
                                           "bold": bold, "italic": italic},
                                 "fields": "fontFamily,fontSize,foregroundColor,bold,italic"}},
        ]
        for start, end in bold_ranges:
            self.requests.append({"updateTextStyle": {
                "objectId": shape, "textRange": {"type": "FIXED_RANGE", "startIndex": start,
                                                 "endIndex": end},
                "style": {"bold": True}, "fields": "bold"}})
        paragraph = {"lineSpacing": 100, "spaceBelow": {"magnitude": space_below, "unit": "PT"}}
        fields = "lineSpacing,spaceBelow"
        if align:
            paragraph["alignment"], fields = align, fields + ",alignment"
        self.requests.append({"updateParagraphStyle": {
            "objectId": shape, "textRange": {"type": "ALL"}, "style": paragraph, "fields": fields}})
        if bullets:
            self.requests.append({"createParagraphBullets": {
                "objectId": shape, "textRange": {"type": "ALL"}, "bulletPreset": bullets}})
        bottom = top + height
        self.check(bottom, repr(text[:30]))
        if y is None:
            self.y = bottom + gap
        return bottom

    def heading(self, markup):
        return self.text(markup, HEADING, bold=True, gap=0.25)

    def key(self, items, size=BODY, x=None, width=None):
        """One line per model, each after a dot in the model's chart colour."""
        x = self.left if x is None else x
        width = self.right - x if width is None else width
        dot = size / 72 * 0.55
        for colour, markup in items:
            line = size * LINE / 72 + 0.16
            shape = self.id("d")
            self.requests += [
                {"createShape": {"objectId": shape, "shapeType": "ELLIPSE",
                                 "elementProperties": box(*self.at(x + 0.1, self.y + (line - dot) / 2),
                                                          dot, dot)}},
                {"updateShapeProperties": {"objectId": shape, "shapeProperties": {
                    "shapeBackgroundFill": {"solidFill": {"color": {"rgbColor": rgb(colour)}}},
                    "outline": {"propertyState": "NOT_RENDERED"}},
                    "fields": "shapeBackgroundFill.solidFill.color,outline.propertyState"}},
            ]
            self.text(markup, size, x=x + 0.25 + dot, width=width - 0.25 - dot, gap=0.02)

    def placeholder(self, x, y, width, height, label):
        shape = self.id("q")
        self.requests += [
            {"createShape": {"objectId": shape, "shapeType": "RECTANGLE",
                             "elementProperties": box(*self.at(x, y), width, height)}},
            {"updateShapeProperties": {"objectId": shape, "shapeProperties": {
                "shapeBackgroundFill": {"propertyState": "NOT_RENDERED"},
                "outline": {"outlineFill": {"solidFill": {"color": {"rgbColor": rgb("#9a9a9a")}}},
                            "weight": {"magnitude": 2, "unit": "PT"}, "dashStyle": "DASH"},
                "contentAlignment": "MIDDLE"},
                "fields": "shapeBackgroundFill.propertyState,outline.outlineFill.solidFill.color,"
                          "outline.weight,outline.dashStyle,contentAlignment"}},
            {"insertText": {"objectId": shape, "text": label}},
            {"updateTextStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                 "style": {"fontFamily": FONT,
                                           "fontSize": {"magnitude": 22, "unit": "PT"},
                                           "foregroundColor": {"opaqueColor": {"rgbColor": rgb(GREY)}}},
                                 "fields": "fontFamily,fontSize,foregroundColor"}},
            {"updateParagraphStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                      "style": {"alignment": "CENTER"}, "fields": "alignment"}},
        ]
        self.check(y + height, "placeholder")

    def numbers(self, items, size=110, label=30):
        """Big numbers side by side, each with a short label under it."""
        column = self.width / len(items)
        top, bottom = self.y, self.y
        for k, (number, text) in enumerate(items):
            x = self.left + k * column
            under = self.text(number, size, bold=True, colour=RED, x=x, width=column - 0.2, y=top)
            bottom = max(bottom, self.text(text, label, x=x, width=column - 0.2, y=under - 0.1))
        self.y = bottom + 0.45

    def bullets(self, items, size=26, **options):
        options.setdefault("space_below", 10)
        return self.text("\n".join(items), size, bullets="BULLET_DISC_CIRCLE_SQUARE", **options)

    def image(self, name, *, width=None, height=None, x=None, y=None, gap=0.3):
        x = self.left if x is None else x
        aspect = ASPECT[name]
        width = width or height * aspect
        height = width / aspect
        top = self.y if y is None else y
        self.requests.append({"createImage": {
            "objectId": self.id("i"), "url": IMAGES + f"{name}.png",
            "elementProperties": box(*self.at(x, top), width, height)}})
        bottom = top + height
        self.check(bottom, name)
        if y is None:
            self.y = bottom + gap
        return bottom

    def bar(self, segments, height):
        """A horizontal bar split by count, with each label inside its segment."""
        total = sum(count for count, _, _ in segments)
        x = self.left
        for count, label, fill in segments:
            width = self.width * count / total
            shape = self.id("b")
            self.requests += [
                {"createShape": {"objectId": shape, "shapeType": "RECTANGLE",
                                 "elementProperties": box(*self.at(x + 0.03, self.y),
                                                          width - 0.06, height)}},
                {"updateShapeProperties": {"objectId": shape, "shapeProperties": {
                    "shapeBackgroundFill": {"solidFill": {"color": {"rgbColor": rgb(fill)}}},
                    "outline": {"propertyState": "NOT_RENDERED"}, "contentAlignment": "MIDDLE"},
                    "fields": "shapeBackgroundFill.solidFill.color,outline.propertyState,contentAlignment"}},
                {"insertText": {"objectId": shape, "text": label}},
                {"updateTextStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                     "style": {"fontFamily": FONT,
                                               "fontSize": {"magnitude": 24, "unit": "PT"},
                                               "foregroundColor": {"opaqueColor": {"rgbColor": rgb(INK)}}},
                                     "fields": "fontFamily,fontSize,foregroundColor"}},
                {"updateTextStyle": {"objectId": shape, "textRange": {
                    "type": "FIXED_RANGE", "startIndex": 0, "endIndex": label.index("\n")},
                    "style": {"bold": True}, "fields": "bold"}},
                {"updateParagraphStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                          "style": {"alignment": "CENTER"}, "fields": "alignment"}},
            ]
            x += width
        self.y += height + 0.12

    def table(self, rows, widths, row_height, size=24):
        """A table with a bold header row, bold first column, numbers right-aligned and only
        horizontal rules."""
        shape = self.id("tab")
        n_rows, n_cols = len(rows), len(rows[0])
        x, y = self.at(self.left, self.y)
        self.requests.append({"createTable": {"objectId": shape, "rows": n_rows, "columns": n_cols,
                                              "elementProperties": box(x, y, sum(widths), n_rows * row_height)}})
        for c, width in enumerate(widths):
            self.requests.append({"updateTableColumnProperties": {
                "objectId": shape, "columnIndices": [c],
                "tableColumnProperties": {"columnWidth": {"magnitude": round(width * EMU), "unit": "EMU"}},
                "fields": "columnWidth"}})
        self.requests.append({"updateTableRowProperties": {
            "objectId": shape, "rowIndices": list(range(n_rows)),
            "tableRowProperties": {"minRowHeight": {"magnitude": round(row_height * EMU), "unit": "EMU"}},
            "fields": "minRowHeight"}})
        for r, cells in enumerate(rows):
            for c, value in enumerate(cells):
                if not value:
                    continue
                where = {"rowIndex": r, "columnIndex": c}
                self.requests += [
                    {"insertText": {"objectId": shape, "cellLocation": where, "text": value}},
                    {"updateTextStyle": {"objectId": shape, "cellLocation": where,
                                         "textRange": {"type": "ALL"},
                                         "style": {"fontFamily": FONT,
                                                   "fontSize": {"magnitude": size, "unit": "PT"},
                                                   "foregroundColor": {"opaqueColor": {"rgbColor": rgb(INK)}},
                                                   "bold": r == 0 or c == 0},
                                         "fields": "fontFamily,fontSize,foregroundColor,bold"}},
                ]
                if c > 0:
                    self.requests.append({"updateParagraphStyle": {
                        "objectId": shape, "cellLocation": where, "textRange": {"type": "ALL"},
                        "style": {"alignment": "END"}, "fields": "alignment"}})
        white = {"tableBorderFill": {"solidFill": {"color": {"rgbColor": rgb("#ffffff")}}},
                 "weight": {"magnitude": 1, "unit": "PT"}, "dashStyle": "SOLID"}
        rule = dict(white, tableBorderFill={"solidFill": {"color": {"rgbColor": rgb("#cfcfcf")}}})
        dark = {"tableBorderFill": {"solidFill": {"color": {"rgbColor": rgb("#555555")}}},
                "weight": {"magnitude": 1.5, "unit": "PT"}, "dashStyle": "SOLID"}
        everything = {"location": {"rowIndex": 0, "columnIndex": 0}, "rowSpan": n_rows,
                      "columnSpan": n_cols}
        header = {"location": {"rowIndex": 0, "columnIndex": 0}, "rowSpan": 1, "columnSpan": n_cols}
        fields = "tableBorderFill,weight,dashStyle"
        self.requests += [
            {"updateTableCellProperties": {"objectId": shape, "tableRange": everything,
                                           "tableCellProperties": {
                                               "tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": rgb("#ffffff")}}},
                                               "contentAlignment": "MIDDLE"},
                                           "fields": "tableCellBackgroundFill.solidFill.color,contentAlignment"}},
            {"updateTableBorderProperties": {"objectId": shape, "tableRange": everything,
                                             "borderPosition": "ALL", "tableBorderProperties": white,
                                             "fields": fields}},
            {"updateTableBorderProperties": {"objectId": shape, "tableRange": everything,
                                             "borderPosition": "INNER_HORIZONTAL",
                                             "tableBorderProperties": rule, "fields": fields}},
            {"updateTableBorderProperties": {"objectId": shape, "tableRange": everything,
                                             "borderPosition": "BOTTOM",
                                             "tableBorderProperties": rule, "fields": fields}},
            {"updateTableBorderProperties": {"objectId": shape, "tableRange": header,
                                             "borderPosition": "BOTTOM",
                                             "tableBorderProperties": dark, "fields": fields}},
        ]
        self.y += n_rows * row_height + 0.3
        self.check(self.y - 0.3, "table")


# ------------------------------------------------------------------------- the sheets

MID = LEFT + WIDTH / 2  # split point for two-column sheets


def title(s):
    s.text("Toward a Low-Latency Multimodal Full-Duplex Model", 64, bold=True, colour=RED,
           gap=0.2)
    s.text("Aidan Duncan, Arthur Ferencei, Cheng Kuang Chang, Emma Zheng", 28, gap=0.0)
    s.text("MIT 6.4610, Fall 2026", 26, colour=GREY, gap=0.4)
    s.text("Problem: full-duplex speech models can’t see", 40, bold=True, gap=0.25)
    top = s.y
    figure_bottom = s.image("full_duplex", width=9.0)
    text_bottom = s.bullets([
        "A spoken assistant that sees could discuss what is in front of the user, in "
        "real time.",
        "Full-duplex models (Moshi, D2) listen and speak at once, but hear only audio.",
        "Systems that add video (MiniCPM-o 4.5, Realtime-Venus) process it continuously, "
        "adding compute and latency.",
    ], 24, x=9.85, width=RIGHT - 9.85, y=top - 0.1, space_below=10)
    s.y = max(figure_bottom, text_bottom) + 0.3
    s.text("**Our approach, D2-Omni:** add Qwen3-Omni’s pretrained vision encoder to "
           "low-latency D2 instead of training a new model, and keep D2’s real-time "
           "turn-taking.", 28)


def method(s):
    s.heading("Method: a vision encoder added to D2")
    s.image("architecture", width=13.8, gap=0.3)
    s.text("Blue is new: Qwen3-Omni’s pretrained vision encoder turns one image per second "
           "into 12 tokens. Everything else is D2.", BODY, gap=0.2)
    s.text("Trained from D2 on 59 hours: 3,000 AVQA questions (24 h; 30% with video or "
           "sound removed), 3,000 sound–video matching examples (22 h) and 63 spoken chats "
           "(13 h); 3,000 updates on one H100.", NOTE, colour=GREY)


def key_results(s):
    s.heading("Key results")
    s.numbers([("+15", "points on held-out AVQA\nwith video (76% → 91%)"),
               ("76%", "sound–video matching\n(chance: 50%)"),
               ("½", "as many interruptions\nas D2")])
    top, qr = s.y, 2.9
    s.text("Limitations", 40, bold=True, gap=0.1, width=WIDTH - qr - 0.4)
    s.bullets([
        "Daily-Omni (longer, open-ended videos): 48%, partial run",
        "One 128×96 image per second; not yet tested live",
        "One training run per recipe",
    ], 26, space_below=8, gap=0.35, width=WIDTH - qr - 0.4)
    s.placeholder(RIGHT - qr, top, qr, qr, "QR code\nfor the demo")
    s.text("Demo", 28, bold=True, x=RIGHT - qr, width=qr, y=top + qr + 0.05, align="CENTER")
    s.y = max(s.y, top + qr + 0.75)
    s.text("D2 (Chang et al. 2026) · Moshi (Défossez et al. 2024) · Qwen3-Omni (Xu et al. "
           "2025) · AVQA (Yang et al. 2022) · Full-Duplex-Bench (Lin et al. 2025) · "
           "MiniCPM-o 4.5 (Cui et al. 2026) · Realtime-Venus (Zhao et al. 2026)\n"
           "Code and results: github.com/penguinfish1688/6.4610-group-project", 20,
           colour=GREY, space_below=6)


def avqa(s):
    s.heading("Video lifts accuracy from 76% to 91%")
    s.text("2,947 held-out AVQA questions, each asked with an input removed or swapped:",
           NOTE, colour=GREY, gap=0.15)
    s.image("conditions", width=13.6, gap=0.35)
    top = s.y
    s.image("avqa_results", height=4.85)
    s.y = top + 0.2
    s.key([(MODEL_COLOUR["D2"], "**Original D2:** audio only"),
           (MODEL_COLOUR["v1"], "**D2-Omni v1:** first run"),
           (MODEL_COLOUR["v2"], "**D2-Omni v2:** final model")], size=28, x=9.0,
          width=RIGHT - 9.0)
    s.y += 0.4
    s.text("With audio only, v2 matches the original D2.", 28, x=9.0, width=RIGHT - 9.0)


def inputs(s):
    s.heading("It uses both inputs and trusts the picture more")
    top = s.y
    s.text("**Sound–video matching**", BODY, x=LEFT, width=MID - LEFT - 0.2, gap=0.05)
    s.text("Is this the clip’s own sound?", NOTE, colour=GREY, x=LEFT,
           width=MID - LEFT - 0.2, gap=0.2)
    s.image("matching_results", width=MID - LEFT - 0.3)
    s.y = top
    s.text("**When sound and picture disagree**", BODY, x=MID + 0.2, width=RIGHT - MID - 0.2,
           gap=0.05)
    s.text("the final answer follows:", NOTE, colour=GREY, x=MID + 0.2,
           width=RIGHT - MID - 0.2, gap=0.2)
    s.image("picture_over_sound", width=RIGHT - MID - 0.3, x=MID + 0.2, gap=0.35)
    s.text("The picture alone is right 3× as often as the sound alone.", 28, x=MID + 0.2,
           width=RIGHT - MID - 0.2)


def conversation(s):
    s.heading("Turn-taking kept at little extra cost")
    s.text("Full-Duplex-Bench (Lin et al. 2025): timing in spoken conversations", NOTE,
           colour=GREY, gap=0.2)
    s.image("fdb_results", width=WIDTH, gap=0.5)
    s.numbers([("+12%", "compute per 80 ms\nstep vs D2"),
               ("0.74 s", "compute per second of\ninput on one H100")], size=96)


def examples(s):
    s.heading("Two held-out questions")
    s.image("examples", width=WIDTH)


def waiting(s):
    s.heading("It waits for the whole question")
    top = s.y
    s.image("early_responses", height=7.2)
    s.text("D2 and v1 start answering too early on 27–29% of questions.\nv2: 1 of 2,947.",
           BODY, x=10.0, width=RIGHT - 10.0, y=top + 0.6, space_below=24)


def memorization(s):
    s.heading("Our first run (v1) memorized its training clips")
    s.image("train_vs_heldout", width=WIDTH, gap=0.4)
    s.text("With audio only: 89% on clips it trained on, 72% on new clips.", BODY)


ROWS = [[title, method, key_results],
        [avqa, inputs, conversation],
        [examples, waiting, memorization]]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for r, row in enumerate(ROWS):
        requests = []
        if r == 0:
            requests.append({"deleteObject": {"objectId": REPLACES}})
            requests.append({"createSlide": {"objectId": SLIDE, "insertionIndex": 1,
                                             "slideLayoutReference": {"predefinedLayout": "BLANK"}}})
            requests.append({"updatePageProperties": {
                "objectId": SLIDE, "pageProperties": {"pageBackgroundFill": {
                    "solidFill": {"color": {"rgbColor": rgb("#ffffff")}}}},
                "fields": "pageBackgroundFill.solidFill.color"}})
        for c, make in enumerate(row):
            make(Sheet(r, c, requests))
        path = out / f"row{r + 1}.json"
        path.write_text(json.dumps(requests, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
        print(f"{path}: {len(requests)} requests, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

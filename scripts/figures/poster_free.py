"""The printed poster: one 48 x 36 in Google Slides slide, numbered sections of different
sizes, printed at full size on a 36 x 48 in poster.

    python scripts/figures/poster_free.py OUTPUT_DIR

writes part1.json and part2.json, the Google Slides requests that build the slide (part1
adds the slide at the end of the deck). Text and figures use the helpers in poster_layout.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_layout as pl  # noqa: E402

pl.SLIDE = "poster_main"
pl.PREFIX = "fr"
pl.IMAGES = ("https://raw.githubusercontent.com/penguinfish1688/6.4610-group-project/"
             "4afe2976c141e6b640769a4025be4872aa00efa9/docs/figures/poster/")
pl.ASPECT["example_failure"] = 3.457
pl.ASPECT["picture_over_sound"] = 3.236  # v2 only
pl.ASPECT["early_responses"] = 1.21  # no caption
pl.ASPECT["fdb_comparison"] = 1.375

W, H = 48.0, 36.0
MARGIN, GAP = 0.8, 0.55
HEADING, BODY, SMALL = 56, 32, 26


def section(s, number, title):
    """A section heading: its number in a red circle, then the title."""
    circle = 0.95
    line = HEADING * pl.LINE / 72 + 0.16
    shape = s.id("n")
    s.requests += [
        {"createShape": {"objectId": shape, "shapeType": "ELLIPSE",
                         "elementProperties": pl.box(*s.at(s.left, s.y + (line - circle) / 2),
                                                     circle, circle)}},
        {"updateShapeProperties": {"objectId": shape, "shapeProperties": {
            "shapeBackgroundFill": {"solidFill": {"color": {"rgbColor": pl.rgb(pl.RED)}}},
            "outline": {"propertyState": "NOT_RENDERED"}, "contentAlignment": "MIDDLE"},
            "fields": "shapeBackgroundFill.solidFill.color,outline.propertyState,contentAlignment"}},
        {"insertText": {"objectId": shape, "text": str(number)}},
        {"updateTextStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                             "style": {"fontFamily": pl.FONT, "bold": True,
                                       "fontSize": {"magnitude": 40, "unit": "PT"},
                                       "foregroundColor": {"opaqueColor": {"rgbColor": pl.rgb("#ffffff")}}},
                             "fields": "fontFamily,bold,fontSize,foregroundColor"}},
        {"updateParagraphStyle": {"objectId": shape, "textRange": {"type": "ALL"},
                                  "style": {"alignment": "CENTER"}, "fields": "alignment"}},
    ]
    s.text(title, HEADING, bold=True, x=s.left + circle + 0.3, gap=0.3)


def rule(s, x, y, width):
    shape = s.id("r")
    s.requests += [
        {"createShape": {"objectId": shape, "shapeType": "RECTANGLE",
                         "elementProperties": pl.box(*s.at(x, y), width, 0.03)}},
        {"updateShapeProperties": {"objectId": shape, "shapeProperties": {
            "shapeBackgroundFill": {"solidFill": {"color": {"rgbColor": pl.rgb("#c8c8c8")}}},
            "outline": {"propertyState": "NOT_RENDERED"}},
            "fields": "shapeBackgroundFill.solidFill.color,outline.propertyState"}},
    ]


def header(s):
    qr = 3.6
    s.text("Toward a Low-Latency Multimodal Full-Duplex Model", 100, bold=True,
           colour=pl.RED, width=s.width - qr - 4.5, gap=0.15)
    s.text("Aidan Duncan, Arthur Ferencei, Cheng Kuang Chang, Emma Zheng", 40, gap=0.0)
    s.text("MIT 6.4610, Fall 2026", 32, colour=pl.GREY)
    s.placeholder(s.right - qr, 0.0, qr, qr, "QR code\nfor the demo")
    s.text("**Demo**\nscan to watch", 32, x=s.right - qr - 4.4, width=4.1, y=1.1,
           align="END", space_below=4)
    rule(s, 0.0, s.bottom - 0.03, s.width)


def problem(s):
    section(s, 1, "The problem")
    s.text("Full-duplex speech models listen and speak at the same time, but they only hear: "
           "they cannot see.", 36, gap=0.3)
    s.image("full_duplex", width=14.6, gap=0.3)
    s.bullets([
        "A spoken assistant that sees could discuss what is in front of the user, in real "
        "time.",
        "Systems that add video (MiniCPM-o 4.5, Realtime-Venus) process it continuously, "
        "adding compute and latency.",
    ], 30, space_below=10, gap=0.35)
    s.text("**Our approach:** add a pretrained vision encoder to low-latency D2 and keep its "
           "real-time turn-taking.", BODY)


def method(s):
    section(s, 2, "Method: D2-Omni adds a vision encoder to D2")
    top = s.y
    figure = 22.6
    s.image("architecture", width=figure)
    s.bullets([
        "**New (blue):** Qwen3-Omni’s pretrained vision encoder turns one image per second "
        "into 12 tokens.",
        "**From D2:** the audio encoder, the Thinker, the Talker and the 80 ms loop.",
        "**Training:** 59 hours: 3,000 AVQA questions (24 h; 30% with video or sound "
        "removed), 3,000 sound–video matching examples (22 h) and 63 spoken chats (13 h). "
        "3,000 updates on one H100, starting from D2.",
    ], 40, x=figure + 0.5, y=top + 0.3, space_below=24)


def accuracy(s):
    section(s, 3, "Video lifts accuracy from 76% to 91%")
    s.text("2,947 held-out AVQA questions, each asked with an input removed or swapped:",
           SMALL, colour=pl.GREY, gap=0.15)
    s.image("conditions", width=s.width, gap=0.35)
    top = s.y
    chart = s.image("avqa_results", height=5.5)
    s.y = top + 0.3
    s.key([(pl.MODEL_COLOUR["D2"], "**Original D2:** audio only"),
           (pl.MODEL_COLOUR["v1"], "**D2-Omni v1:** first run"),
           (pl.MODEL_COLOUR["v2"], "**D2-Omni v2:** final model")], size=28, x=9.2)
    s.y += 0.4
    s.text("With audio only, v2 matches the original D2.", 28, x=9.2)
    s.y = max(s.y, chart)


def inputs(s):
    section(s, 4, "It uses both sound and picture")
    half = (s.width - 0.5) / 2
    top = s.y
    s.text("**Sound–video matching**", 30, width=half, gap=0.0)
    s.text("Is this the clip’s own sound?", 24, colour=pl.GREY, width=half, gap=0.15)
    left = s.image("matching_results", width=half)
    s.y = top
    s.text("**When the two disagree**", 30, x=half + 0.5, gap=0.0)
    s.text("its final answer follows:", 24, colour=pl.GREY, x=half + 0.5, gap=0.15)
    right = s.image("picture_over_sound", width=half, x=half + 0.5)
    right = s.text("The picture alone is right 3× as often as the sound alone.", 28,
                   x=half + 0.5, y=right + 0.3)
    s.y = max(left, right) + 0.45
    s.image("example_failure", width=s.width)


def conversation(s):
    section(s, 5, "Turn-taking kept at little cost")
    s.text("Full-Duplex-Bench v1: v2 answers 97% of interruptions (D2: 98.5%). Other "
           "systems as published; their delays are not hardware-matched.", 24,
           colour=pl.GREY, gap=0.15)
    top = s.y
    chart = s.image("fdb_comparison", height=5.4)
    x = 8.1
    s.y = top + 0.3
    for number, label in (("+12%", "compute per 80 ms step vs D2"),
                          ("0.74 s", "compute per second of input, one H100")):
        s.text(number, 80, bold=True, colour=pl.RED, x=x, gap=0.0)
        s.text(label, 26, x=x, gap=0.4)
    top = max(s.y, chart) + 0.1
    s.image("early_responses", height=3.8, y=top)
    s.text("It waits for the whole question: D2 and v1 answer too early on 27–29% of "
           "questions, v2 on 1 of 2,947.", 30, x=5.4, y=top + 0.2)


def key_results(s):
    section(s, 6, "Key results")
    s.numbers([("+15 points", "on held-out AVQA with video (76% → 91%)"),
               ("76%", "sound–video matching (chance: 50%)"),
               ("12%", "talks during user pauses (D2: 45%)")], size=96, label=30)


def limitations(s):
    section(s, 7, "Limitations")
    s.bullets([
        "AVQA is mostly answerable from video alone (88.6%)",
        "One 128×96 image per second; not yet tested live",
    ], 28, space_below=4, gap=0.15)
    s.text("D2 (Chang et al. 2026) · Moshi (Défossez et al. 2024) · Qwen3-Omni (Xu et al. "
           "2025) · AVQA (Yang et al. 2022) · Full-Duplex-Bench (Lin et al. 2025) · "
           "MiniCPM-o 4.5 (Cui et al. 2026) · Realtime-Venus (Zhao et al. 2026) · "
           "github.com/penguinfish1688/6.4610-group-project", 20, colour=pl.GREY)


# (function, part, origin, size) in inches on the 48 x 36 in slide.
ROW_A, ROW_B, ROW_C = 5.0, 18.75, 31.35
COL_1 = 15.8
COL_2 = (W - 2 * MARGIN - COL_1 - 2 * GAP) / 2
SECTIONS = [
    (header, 1, (MARGIN, 0.6), (W - 2 * MARGIN, 4.0)),
    (problem, 1, (MARGIN, ROW_A), (COL_1, ROW_B - ROW_A - GAP)),
    (method, 1, (MARGIN + COL_1 + GAP, ROW_A), (W - 2 * MARGIN - COL_1 - GAP, ROW_B - ROW_A - GAP)),
    (accuracy, 2, (MARGIN, ROW_B), (COL_1, ROW_C - ROW_B - GAP)),
    (inputs, 2, (MARGIN + COL_1 + GAP, ROW_B), (COL_2, ROW_C - ROW_B - GAP)),
    (conversation, 2, (MARGIN + COL_1 + COL_2 + 2 * GAP, ROW_B), (COL_2, ROW_C - ROW_B - GAP)),
    (key_results, 2, (MARGIN, ROW_C), (COL_1 + COL_2 + GAP, H - 0.5 - ROW_C)),
    (limitations, 2, (MARGIN + COL_1 + COL_2 + 2 * GAP, ROW_C), (COL_2, H - 0.5 - ROW_C)),
]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    parts = {1: [{"createSlide": {"objectId": pl.SLIDE,
                                  "slideLayoutReference": {"predefinedLayout": "BLANK"}}},
                 {"updatePageProperties": {"objectId": pl.SLIDE, "pageProperties": {
                     "pageBackgroundFill": {"solidFill": {"color": {"rgbColor": pl.rgb("#ffffff")}}}},
                     "fields": "pageBackgroundFill.solidFill.color"}}],
             2: []}
    for number, (make, part, origin, size) in enumerate(SECTIONS):
        make(pl.Sheet(number, 0, parts[part], origin=origin, size=size))
    for part, requests in parts.items():
        path = out / f"part{part}.json"
        path.write_text(json.dumps(requests, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
        print(f"{path}: {len(requests)} requests, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

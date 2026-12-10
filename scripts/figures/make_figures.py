"""Make the report and poster figures from the data in docs/figures/data.

    python scripts/figures/make_figures.py                 # every figure
    python scripts/figures/make_figures.py avqa_results    # some of them

Each figure is written as docs/figures/<name>.pdf (vector, for LaTeX) and <name>.png (for
the poster and previews). Sizes are set for an ACL paper: one column is 3.03 in wide, the
full page 6.3 in, so the fonts print at 7 to 9 pt.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/figures/data"
OUT = ROOT / "docs/figures"
COLUMN, PAGE = 3.03, 6.3

# Model colours, checked with the dataviz palette validator (light mode, all pairs pass).
# Two are below 3:1 contrast on white, so every chart labels its marks directly.
COLOR = {"v2": "#257de0", "v1": "#f47230", "D2": "#00b894"}
NAME = {"v2": "D2-Omni v2", "v1": "D2-Omni v1", "D2": "Original D2"}
INK, INK2, RULE = "#222222", "#6b6b6b", "#d9d9d9"
NEW_FILL, NEW_EDGE = "#e6f0fc", "#257de0"  # parts D2-Omni adds
OLD_FILL, OLD_EDGE = "#f3f3f3", "#555555"  # parts taken from D2

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
})

CONDITION_ROWS = [  # (scorer condition, label)
    ("correct", "Audio + video"),
    ("scene_audio_muted", "Video only"),
    ("padding", "Audio only"),
    ("neither", "Neither"),
    ("mismatched", "Audio + wrong video"),
]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def wilson(right, total, z=1.959964):
    centre = (right + z * z / 2) / (total + z * z)
    half = z * math.sqrt(right * (total - right) / total + z * z / 4) / (total + z * z)
    return centre - half, centre + half


# Daily-Omni clips that also appear in a training source; their questions are not scored.
DAILYOMNI_IN_TRAINING = {"0aaLWD7TUSU"}


def load_answers(benchmark="avqa_test"):
    """Answers keyed by (model, condition) then question id, and the questions v2 answered."""
    questions = {}
    with gzip.open(DATA / f"{benchmark}_questions.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            if row.get("video_id") not in DAILYOMNI_IN_TRAINING:
                questions[row["id"]] = row
    answers = defaultdict(dict)
    with gzip.open(DATA / f"{benchmark}_answers.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if row["id"] in questions:
                answers[row["model"], row["condition"]][row["id"]] = row
    questions = {i: row for i, row in questions.items() if i in answers["v2", "correct"]}
    return answers, questions


def accuracy(rows):
    right = sum(row["choice"] == row["reference"] for row in rows)
    return right / len(rows), wilson(right, len(rows)), len(rows)


# ----------------------------------------------------------------------------- results

def avqa_results():
    """Choice-letter accuracy by input condition for the three models, with 95% intervals."""
    accuracy_by_condition("avqa_test", CONDITION_ROWS,
                          "Accuracy on 2,947 held-out AVQA test questions (%)", "avqa_results")


def dailyomni_results():
    """The same chart for the Daily-Omni questions (no wrong-video condition)."""
    answers, questions = load_answers("dailyomni")
    accuracy_by_condition("dailyomni", CONDITION_ROWS[:4],
                          f"Accuracy on {len(questions):,} Daily-Omni questions (%)",
                          "dailyomni_results", xmin=0)


def accuracy_by_condition(benchmark, rows, xlabel, name, xmin=20):
    answers, _ = load_answers(benchmark)

    def cell(model, condition):
        rows = answers.get((model, condition))
        if not rows:
            return None
        value, (low, high), _ = accuracy(list(rows.values()))
        return value, low, high

    condition_chart(rows, cell, xlabel, name, xmin=xmin, chance=25)


def matching_results():
    """Sound-video matching on the held-out episodes by input condition; chance is 50%."""
    data = json.loads((DATA / "matching_test.json").read_text())
    n = data["episodes"]

    def cell(model, condition):
        percent = data["accuracy"].get(model, {}).get(condition)
        if percent is None:
            return None
        low, high = wilson(round(percent / 100 * n), n)
        return percent / 100, low, high

    condition_chart(CONDITION_ROWS[:4], cell,
                    f"Matching accuracy on {n:,} held-out episodes (%)",
                    "matching_results", xmin=40, chance=50)


def condition_chart(rows, cell, xlabel, name, *, xmin, chance):
    """Accuracy by input condition (rows) for the three models, with 95% intervals.
    cell(model, condition) gives (accuracy, low, high) as fractions, or None."""
    fig, ax = plt.subplots(figsize=(COLUMN, 0.4 * len(rows) + 0.05))
    offsets = {"v2": -0.25, "v1": 0.0, "D2": 0.25}
    for row_index, (condition, label) in enumerate(rows):
        for model, offset in offsets.items():
            result = cell(model, condition)
            if result is None:
                continue
            value, low, high = result
            y = row_index + offset
            ax.plot([100 * low, 100 * high], [y, y], color=COLOR[model], lw=1.1,
                    solid_capstyle="butt")
            ax.plot(100 * value, y, "o", ms=4.2, color=COLOR[model], mec="white", mew=0.6,
                    zorder=3)
            ax.text(100 * high + 1.2, y, f"{100 * value:.1f}", va="center", ha="left",
                    fontsize=6.5, color=INK)
    ax.axvline(chance, color=INK2, lw=0.6, ls=(0, (2, 2)))
    if chance == 25:
        ax.text(25.8, len(rows) - 1.45, "chance\n(25%)", fontsize=6.5, color=INK2, va="center")
    else:  # points sit on the chance line, so label it at the bottom, to its left
        ax.text(chance - 0.8, len(rows) - 0.45, f"chance ({chance}%)", fontsize=6.5, color=INK2,
                ha="right", va="center")
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.invert_yaxis()
    ax.set_xlim(xmin, 100)
    ax.set_ylim(len(rows) - 0.3, -0.5)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="-", lw=1.1, ms=4.2, color=COLOR[m],
                          mec="white", mew=0.6, label=NAME[m]) for m in ("v2", "v1", "D2")]
    ax.legend(handles=handles, loc="lower left", frameon=False, handlelength=1.6,
              borderaxespad=0.2, ncol=3, columnspacing=1.0, bbox_to_anchor=(-0.32, 1.0))
    save(fig, name)


FDB_RUNS = {"v2": "mixv2", "v1": "step9000", "D2": "based2"}  # data/fdb/<run>-scores.json


def fdb_results():
    """Full-Duplex-Bench: replies after an interruption, how fast, and talking over pauses."""
    scores = {model: json.loads((DATA / f"fdb/{run}-scores.json").read_text())
              for model, run in FDB_RUNS.items() if (DATA / f"fdb/{run}-scores.json").exists()}
    panels = [  # (task, key, interval key, title, unit scale, x limits)
        ("synthetic_user_interruption", "turn_over_rate", "turn_over_rate_interval_95",
         "Replies after an interruption\n(higher is better)", 100, (0, 104)),
        ("synthetic_user_interruption", "latency_seconds", "latency_interval_95",
         "Milliseconds from interruption to reply\n(lower is better)", 1000, (0, None)),
        ("synthetic_pause_handling", "turn_over_rate", "turn_over_rate_interval_95",
         "Talks during the user's pause\n(lower is better)", 100, (0, 104)),
    ]
    models = [m for m in ("v2", "v1", "D2") if m in scores]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.05), sharey=True,
                             gridspec_kw=dict(wspace=0.35))
    for ax, (task, key, interval, title, scale, limits) in zip(axes, panels):
        top = 0
        for y, model in enumerate(models):
            entry = scores[model].get(task, {})
            if key not in entry:
                continue
            value, (low, high) = entry[key] * scale, [v * scale for v in entry[interval]]
            top = max(top, high)
            ax.plot([low, high], [y, y], color=COLOR[model], lw=1.1, solid_capstyle="butt")
            ax.plot(value, y, "o", ms=4.2, color=COLOR[model], mec="white", mew=0.6, zorder=3)
            text = f"{value:.1f}%" if scale == 100 else f"{value:.0f} ms"
            ax.text(high, y - 0.32, text, ha="right", va="bottom", fontsize=6.5, color=INK)
        ax.set_xlim(limits[0], limits[1] if limits[1] else top * 1.15)
        if scale == 100:
            ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_title(title, loc="left", fontsize=7.2, color=INK)
        ax.grid(axis="x", color=RULE, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), [NAME[m] for m in models])
    axes[0].set_ylim(len(models) - 0.5, -0.7)
    save(fig, "fdb_results")


def fdb_comparison():
    """Full-Duplex-Bench v1 against other full-duplex systems: how often each talks during the
    user's pause (synthetic pauses) against its delay in replying to an interruption. Other
    systems are published numbers; D2 is our run with the official scoring. v2 uses the
    report's Table 2 run when fdb_published.json has it, otherwise our run."""
    data = json.loads((DATA / "fdb_published.json").read_text())
    published = data["systems"]
    ours = {model: json.loads((DATA / f"fdb/{run}-scores.json").read_text())
            for model, run in FDB_RUNS.items() if model in ("v2", "D2")}
    if "d2_omni_v2_report" in data:
        row = data["d2_omni_v2_report"]
        ours["v2"] = {"synthetic_user_interruption": {"latency_seconds": row["interruption_latency"]},
                      "synthetic_pause_handling": {"turn_over_rate": row["synthetic_pause"]}}
    fig, ax = plt.subplots(figsize=(COLUMN, 2.25))
    nudge = {"Moshi": (6, -3), "Freeze-Omni": (-6, 5), "PersonaPlex": (6, 3),
             "GPT-Realtime": (-6, 5), "MiniCPM-o 4.5": (-6, 5), "AdaptDuplex": (6, 3)}
    for name, row in published.items():
        x, y = 1000 * row["interruption_latency"], 100 * row["synthetic_pause"]
        ax.plot(x, y, "o", ms=4.2, color="#9a9a9a", mec="white", mew=0.6, zorder=3)
        dx, dy = nudge[name]
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3,
                    color=INK2, ha="left" if dx > 0 else "right", va="center")
    points = {}
    for model, scores in ours.items():
        x = 1000 * scores["synthetic_user_interruption"]["latency_seconds"]
        y = 100 * scores["synthetic_pause_handling"]["turn_over_rate"]
        points[model] = (x, y)
        ax.plot(x, y, "o", ms=5.2, color=COLOR[model], mec="white", mew=0.7, zorder=4)
        ax.annotate(NAME[model], (x, y), xytext=(6, 0), textcoords="offset points",
                    fontsize=6.8, color=INK, fontweight="bold" if model == "v2" else "normal",
                    ha="left", va="center")
    ax.annotate("", xy=points["v2"], xytext=points["D2"],
                arrowprops=dict(arrowstyle="-|>", color=COLOR["v2"], lw=0.8,
                                shrinkA=4, shrinkB=4, mutation_scale=7))
    ax.set_xscale("log")
    ax.set_xlim(100, 2200)
    ax.set_xticks([100, 200, 500, 1000, 2000], ["100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Reply delay after an interruption (ms)")
    ax.set_ylabel("Talks during the user's pause")
    ax.grid(color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.03, "lower left is better", transform=ax.transAxes, fontsize=6.3, color=INK2,
            ha="left", va="bottom")
    save(fig, "fdb_comparison")


def train_vs_heldout():
    """AVQA accuracy on training episodes against held-out test questions, by model and input."""
    train = json.loads((DATA / "train_avqa_counts.json").read_text())  # {model: {cond: [r, n]}}
    answers, _ = load_answers()
    rows = [(m, c) for m in ("v1", "v2") if m in train
            for c in ("correct", "padding") if c in train[m]]
    fig, ax = plt.subplots(figsize=(COLUMN, 0.3 * len(rows) + 0.55))
    for y, (model, condition) in enumerate(rows):
        right, total = train[model][condition]
        seen = 100 * right / total
        held, _, _ = accuracy(list(answers[model, condition].values()))
        held *= 100
        ax.plot([held, seen], [y, y], color=COLOR[model], lw=1.1, zorder=2)
        ax.plot(held, y, "o", ms=4.6, color=COLOR[model], mec="white", mew=0.6, zorder=3)
        ax.plot(seen, y, "o", ms=4.6, mfc="white", mec=COLOR[model], mew=1.1, zorder=3)
        ax.text(min(held, seen) - 1.2, y, f"{held:.1f}", ha="right", va="center", fontsize=6.5)
        ax.text(max(held, seen) + 1.2, y, f"{seen:.1f}  (n = {total})", ha="left",
                va="center", fontsize=6.5)
    ax.set_yticks(range(len(rows)),
                  [f"{NAME[m]}, {dict(CONDITION_ROWS)[c].lower()}" for m, c in rows])
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.set_xlim(60, 104)
    ax.set_xlabel("AVQA accuracy (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4.6, color=INK2, mec="white",
                          label="held-out test questions"),
               plt.Line2D([], [], marker="o", ls="", ms=4.6, mfc="white", mec=INK2, mew=1.1,
                          label="training episodes")]
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2, handletextpad=0.3,
              bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.0, columnspacing=1.0)
    save(fig, "train_vs_heldout")


def picture_over_sound():
    """When sound alone and picture alone give different answers, which one does v2 keep?"""
    answers, questions = load_answers()
    fig, ax = plt.subplots(figsize=(COLUMN, 0.6))
    sound_only, picture_only = answers["v2", "padding"], answers["v2", "scene_audio_muted"]
    disagree = [i for i in questions if sound_only[i]["choice"] != picture_only[i]["choice"]]
    full = [answers["v2", "correct"][i]["choice"] for i in disagree]
    video = sum(f == picture_only[i]["choice"] for f, i in zip(full, disagree))
    audio = sum(f == sound_only[i]["choice"] for f, i in zip(full, disagree))
    other = len(disagree) - video - audio
    # Picture and sound are inputs, not models, so their hues (plum, gold) stay clear of the
    # model colours. Checked with the dataviz palette validator (light mode, passes).
    picture, sound, neither = "#8d2d7d", "#d5b02d", RULE
    left = 0
    for count, colour, text in ((video, picture, "white"), (audio, sound, INK),
                                (other, neither, INK)):
        share = 100 * count / len(disagree)
        ax.barh(0, share, left=left, height=0.55, color=colour, edgecolor="white", lw=1)
        if share > 8:
            ax.text(left + share / 2, 0, f"{share:.0f}%", ha="center", va="center",
                    fontsize=6.8, color=text)
        left += share
    ax.set_yticks([0], [f"{NAME['v2']}\n({len(disagree)} questions)"])
    ax.set_ylim(-0.4, 0.4)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, fc=colour) for colour in (picture, sound, neither)]
    ax.legend(handles, ["the picture-only answer", "the sound-only answer", "neither"],
              loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(0.4, -0.63),
              handlelength=1.0, columnspacing=1.2, borderaxespad=0.0)
    save(fig, "picture_over_sound")


def early_responses():
    """When each model would start answering, measured from the start of the spoken question."""
    answers, questions = load_answers()
    models = [("D2", "padding"), ("v1", "correct"), ("v2", "correct")]
    fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 2.15), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.25))
    bins = np.arange(0, 25.01, 0.32)
    lengths = []
    for ax, (model, condition) in zip(axes, models):
        early, on_time = [], []
        for i, row in answers[model, condition].items():
            q_ticks = int(questions[i]["question_seconds"] / 0.08 + 1e-6)
            ticks = int(row["ticks"])
            start = ticks - 7 - q_ticks
            at = row["responds_early_at"]
            if at not in ("", None) and ticks - 2 - int(at) > 5:
                early.append((int(at) - start) * 0.08)
            else:
                on_time.append((ticks - 2 - start) * 0.08)
        lengths += [questions[i]["question_seconds"] for i in answers[model, condition]]
        ax.hist(on_time, bins=bins, color="#c8c8c8", lw=0)
        ax.hist(early, bins=bins, color=COLOR[model], lw=0)
        share = 100 * len(early) / (len(early) + len(on_time))
        ax.text(0.43, 0.9, f"{NAME[model]}" + (" (audio only)" if model == "D2" else ""),
                transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK)
        ax.text(0.43, 0.55, f"answers early: {share:.1f}%", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.8, color=COLOR[model] if share > 1 else INK2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 25)
    axes[-1].set_xlabel("Seconds after the spoken question starts")
    save(fig, "early_responses")


# ----------------------------------------------------------------------------- training

def training_loss():
    """v2 training: text loss on training batches and on held-out episodes, by data source."""
    rows = [json.loads(line) for line in
            gzip.open(ROOT / "docs/releases/mix-v2-step3000/metrics-rank0.jsonl.gz", "rt")]
    sources = [("avqa_shuffled", "AVQA questions"), ("av_match", "Sound–video matching"),
               ("instructs2s_dynamic", "Spoken conversation")]
    shades = {"avqa_shuffled": "#257de0", "av_match": "#6a4ce2", "instructs2s_dynamic": "#555555"}
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95))
    probes = {}
    for row in rows:
        if row["event"] == "probe":
            probes[row["update"]] = row  # keep the last probe at each update
    for source, label in sources:
        train = [(row["update"], row["text_loss"]) for row in rows
                 if row["event"] == "update" and row["source"] == source]
        x, y = np.array(train).T
        window = 15
        smooth = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], smooth, color=shades[source], lw=0.6, alpha=0.35)
        held = sorted((update, row["by_source"][source]["text_loss"])
                      for update, row in probes.items() if source in row["by_source"])
        hx, hy = np.array(held).T
        ax.plot(hx, hy, color=shades[source], lw=1.3, marker="o", ms=2.2)
        ax.text(hx[-1] + 60, hy[-1], label, va="center", fontsize=6.8, color=shades[source])
    ax.set_yscale("log")
    ax.set_xlim(0, 3000)
    ax.set_xlabel("Training update")
    ax.set_ylabel("Text loss (log scale)")
    ax.grid(axis="y", color=RULE, lw=0.5, which="major")
    ax.set_axisbelow(True)
    ax.plot([], [], color=INK2, lw=1.3, marker="o", ms=2.2, label="held-out episodes")
    ax.plot([], [], color=INK2, lw=0.6, alpha=0.5, label="training batches (smoothed)")
    ax.legend(loc="lower left", frameon=False, borderaxespad=0.1)
    save(fig, "training_loss")


# ----------------------------------------------------------------------------- diagrams

def _box(ax, x, y, w, h, title, subtitle="", new=False, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                                fc=NEW_FILL if new else OLD_FILL,
                                ec=NEW_EDGE if new else OLD_EDGE, lw=0.8))
    if subtitle:
        ax.text(x + w / 2, y + h / 2 + 0.55, title, ha="center", va="center", fontsize=size,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - 0.75, subtitle, ha="center", va="center",
                fontsize=size - 1.3, color=INK2, linespacing=1.05)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size,
                fontweight="bold", color=INK)


def _arrow(ax, start, end, *, dashed=False, color=INK, lw=0.8, connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>,head_length=3,head_width=1.8",
                                 lw=lw, color=color, ls=(0, (2.5, 1.8)) if dashed else "-",
                                 connectionstyle=connection, shrinkA=0, shrinkB=0))


def _wave(ax, path, x, y, w, h, seconds=None, color=INK):
    from scipy.io import wavfile

    rate, wave = wavfile.read(path)
    wave = wave.astype(np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if seconds:
        wave = wave[: int(seconds * rate)]
    wave /= np.abs(wave).max() + 1e-9
    bins = 160
    size = len(wave) // bins
    peaks = np.abs(wave[: bins * size]).reshape(bins, size).max(axis=1)
    xs = x + np.linspace(0, w, bins)
    ax.plot([x, x + w], [y + h / 2, y + h / 2], color=color, lw=0.5)
    ax.fill_between(xs, y + h / 2 - peaks * h / 2, y + h / 2 + peaks * h / 2, color=color,
                    lw=0)
    return xs, peaks


def architecture():
    """What D2-Omni does (top) and how four inputs share each 80-ms step (bottom)."""
    from PIL import Image

    example_dir = DATA / "examples" / "avqatest-14634"
    fig = plt.figure(figsize=(PAGE, 3.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 63), ax.set_ylim(0, 30.5)
    ax.set_axis_off()
    dashed = dict(color=INK2, lw=0.7, ls=(0, (2.5, 1.8)))

    # (a) The system.
    ax.text(0.3, 29.9, "(a) D2-Omni listens, watches and speaks at the same time",
            fontsize=8.5, fontweight="bold", va="top", color=INK)
    ax.add_patch(Rectangle((43.6, 28.1), 1.4, 1.0, fc=NEW_FILL, ec=NEW_EDGE, lw=0.8))
    ax.text(45.4, 28.6, "added by D2-Omni", fontsize=6.5, va="center", color=INK)
    ax.add_patch(Rectangle((54.6, 28.1), 1.4, 1.0, fc=OLD_FILL, ec=OLD_EDGE, lw=0.8))
    ax.text(56.4, 28.6, "from D2", fontsize=6.5, va="center", color=INK)

    ax.text(0.5, 26.2, "Microphone (user and scene)", fontsize=7, color=INK)
    _wave(ax, example_dir / "scene.wav", 0.5, 23.6, 10.6, 2.0, color="#7a7a7a")
    ax.text(0.5, 20.6, "Camera (1 image per second)", fontsize=7, color=INK)
    frames = sorted(example_dir.glob("frame_*.jpg"))[1:8:3]
    for k, path in enumerate(frames):
        image = Image.open(path).convert("RGB").resize((128, 96), Image.Resampling.BICUBIC)
        x = 0.5 + 3.65 * k
        ax.imshow(np.asarray(image), extent=(x, x + 3.1, 17.9, 20.2), interpolation="nearest",
                  zorder=2)
        ax.add_patch(Rectangle((x, 17.9), 3.1, 2.3, fc="none", ec=INK2, lw=0.4, zorder=3))

    _box(ax, 13.5, 21.0, 8.6, 5.4, "Audio encoder", "streaming, one\ntoken per 80 ms")
    _box(ax, 13.5, 16.6, 8.6, 3.4, "Vision encoder", "12 tokens per image", new=True)
    _arrow(ax, (11.4, 24.6), (13.5, 24.6))
    _arrow(ax, (11.4, 19.0), (13.5, 18.3), color=NEW_EDGE)

    # Each step: four tokens, joined into one input.
    ax.text(26.8, 26.9, "Each 80 ms", ha="center", fontsize=7, color=INK2, va="bottom")
    tokens = [("user audio", OLD_FILL, OLD_EDGE), ("own speech", OLD_FILL, OLD_EDGE),
              ("video", NEW_FILL, NEW_EDGE), ("last word", "#ffffff", OLD_EDGE)]
    centre = {}
    for k, (name, fill, edge) in enumerate(tokens):
        y = 24.1 - k * 3.05
        ax.add_patch(Rectangle((24.4, y), 4.8, 2.3, fc=fill, ec=edge, lw=0.8))
        ax.text(26.8, y + 1.15, name, ha="center", va="center", fontsize=6.8, color=INK)
        centre[name] = y + 1.15
        ax.plot([29.2, 30.0], [y + 1.15, y + 1.15], color=INK, lw=0.8)
    ax.plot([30.0, 30.0], [centre["last word"], centre["user audio"]], color=INK, lw=0.8)
    _arrow(ax, (22.1, 25.0), (24.4, centre["user audio"]))
    _arrow(ax, (22.1, 22.2), (24.4, centre["own speech"]))
    _arrow(ax, (22.1, 18.3), (24.4, centre["video"]), color=NEW_EDGE)
    _arrow(ax, (30.0, 20.7), (31.5, 20.7), lw=1.0)

    ax.add_patch(FancyBboxPatch((31.5, 14.95), 10.2, 11.45,
                                boxstyle="round,pad=0,rounding_size=0.35", fc=OLD_FILL,
                                ec=OLD_EDGE, lw=0.8))
    ax.text(36.6, 25.4, "Thinker", ha="center", va="top", fontsize=7.5, fontweight="bold",
            color=INK)
    ax.text(36.6, 23.7, "Qwen3-Omni language\nmodel (30B, mixture\nof experts)", ha="center",
            va="top", fontsize=6.2, color=INK2, linespacing=1.05)
    ax.text(36.6, 19.4, "Every 80 ms it decides:\nkeep listening, or\nsay the next word",
            ha="center", va="top", fontsize=6.5, color=INK, linespacing=1.1)

    _box(ax, 45.0, 21.8, 8.4, 4.6, "Talker", "turns words into\nspeech codes")
    _box(ax, 45.0, 14.95, 8.4, 4.6, "Speech decoder", "80 ms of audio\nper step")
    _arrow(ax, (41.7, 24.1), (45.0, 24.1))
    ax.text(43.35, 24.4, "word", ha="center", fontsize=6.2, color=INK2)
    _arrow(ax, (49.2, 21.8), (49.2, 19.55))
    _arrow(ax, (53.4, 17.25), (55.1, 17.25))
    ax.text(58.9, 19.2, "Speaker", ha="center", fontsize=7, color=INK)
    _wave(ax, DATA / "examples/model_answer.wav", 55.3, 16.2, 7.0, 2.1, color=INK)

    # Feedback: the model hears its own speech and reads the word it just said.
    ax.plot([58.9, 58.9, 12.4, 12.4], [15.9, 13.5, 13.5, 22.2], **dashed)
    _arrow(ax, (12.4, 22.2), (13.5, 22.2), color=INK2, lw=0.7)
    ax.text(35.0, 12.7, "it hears its own speech", fontsize=6.3, color=INK2, ha="center",
            va="center")
    ax.plot([43.35, 43.35, 26.8, 26.8], [24.1, 14.25, 14.25, 14.6], **dashed)
    _arrow(ax, (26.8, 14.6), (26.8, 14.95), color=INK2, lw=0.7)

    # (b) The input stream.
    ax.text(0.3, 11.0, "(b) How the four inputs share each 80 ms step (first 2 seconds)",
            fontsize=8.5, fontweight="bold", va="top", color=INK)
    x0, width, height = 9.6, 2.07, 1.3
    rows = ["user audio", "own speech", "video", "last word"]
    for r, name in enumerate(rows):
        y = 7.4 - r * 1.55
        ax.text(x0 - 0.5, y + height / 2, name + (" (\u00b7 silent)" if name == "last word"
                                                   else ""),
                ha="right", va="center", fontsize=6.8, color=INK)
        for tick in range(25):
            x = x0 + tick * width
            if name == "video":
                pad = tick == 12
                ax.add_patch(Rectangle((x, y), width - 0.25, height,
                                       fc="#ffffff" if pad else NEW_FILL,
                                       ec="#b0b0b0" if pad else NEW_EDGE, lw=0.6,
                                       hatch="////" if pad else None))
                if not pad:
                    token = tick if tick < 12 else tick - 13
                    ax.text(x + (width - 0.25) / 2, y + height / 2, str(token + 1),
                            ha="center", va="center", fontsize=5.2, color=NEW_EDGE)
            else:
                fill = {"user audio": "#d6d6d6", "own speech": "#f3f3f3",
                        "last word": "#ffffff"}[name]
                ax.add_patch(Rectangle((x, y), width - 0.25, height, fc=fill, ec="#9a9a9a",
                                       lw=0.5))
                if name == "last word":
                    ax.text(x + (width - 0.25) / 2, y + height / 2, "\u00b7", ha="center",
                            va="center", fontsize=7, color=INK2)
    for second, tick in ((0, 0), (1, 12.5), (2, 25)):
        x = x0 + tick * width - (0.12 if tick else 0)
        ax.plot([x, x], [8.85, 2.5], color=INK2, lw=0.5, ls=(0, (1, 1.5)))
        ax.text(x, 8.95, f"{second} s", ha="center", va="bottom", fontsize=6.3, color=INK2)
    for tick, text in ((5.5, "12 tokens from the image taken at 0 s"),
                       (18.5, "12 tokens from the image taken at 1 s")):
        ax.text(x0 + tick * width + width / 2, 2.2, text, ha="center", va="top", fontsize=6.2,
                color=NEW_EDGE)
    ax.text(x0 + 12 * width + width / 2 - 0.12, 2.2, "empty", ha="center", va="top",
            fontsize=6.0, color=INK2)
    save(fig, "architecture")


def conditions():
    """One test episode on a timeline, and what each input condition keeps or removes."""
    from PIL import Image

    answers, questions = load_answers()
    case = "avqatest-14634"
    folder = DATA / "examples" / case
    clip, question = 10.0, questions[case]["question_seconds"]
    answer = clip + question + 0.48
    fig = plt.figure(figsize=(PAGE, 1.85))
    ax = fig.add_axes([0.085, 0.16, 0.56, 0.74])
    ax.set_xlim(0, answer + 2.9)
    lanes = {"Video": 3.0, "Scene sound": 2.0, "Spoken question": 1.0, "Model's answer": 0.0}
    ax.set_ylim(-0.55, 3.55)
    for name, y in lanes.items():
        ax.text(-0.4, y, name, ha="right", va="center", fontsize=7, color=INK)
    # Video: one frame per second, as the model gets them (128 x 96).
    frames = sorted(folder.glob("frame_*.jpg"))
    for k, index in enumerate((0, 3, 5, 8)):  # 4:3 frames need about 2.5 s of width each
        image = Image.open(frames[index]).convert("RGB").resize((128, 96),
                                                                 Image.Resampling.BICUBIC)
        ax.imshow(np.asarray(image), extent=(2.5 * k + 0.05, 2.5 * k + 2.45, 2.65, 3.35),
                  aspect="auto", interpolation="nearest", zorder=2)
    _wave(ax, folder / "scene.wav", 0, 1.62, clip, 0.76, color="#7a7a7a")
    _wave(ax, folder / "question.wav", clip, 0.62, question, 0.76, color="#4a4a4a")
    ax.add_patch(Rectangle((answer, -0.33), 2.6, 0.66, fc=COLOR["v2"], ec="none"))
    ax.text(answer + 1.3, 0, "C. lion", ha="center", va="center", fontsize=6.5, color="white")
    ax.text(clip + question / 2, 1.5, "“What animal makes a sound in the video? "
            "Choices: A. cheetah … D. chimpanzee”", ha="center", va="center",
            fontsize=5.8, color=INK2, style="italic")
    for x, text in ((clip, "clip ends"), (clip + question, "question ends")):
        ax.axvline(x, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.text(x, -0.75, text, ha="center", va="top", fontsize=6.3, color=INK2)
    ax.text(0, -0.75, "0 s", ha="left", va="top", fontsize=6.3, color=INK2)
    ax.text(clip + question - 0.3, 0.0, "answering before this\nline counts as early",
            ha="right", va="center", fontsize=5.8, color=INK2)
    ax.set_axis_off()

    # Key: what each condition keeps (solid), removes (empty) or replaces (hatched).
    key = fig.add_axes([0.69, 0.06, 0.31, 0.86])
    key.set_xlim(0, 10), key.set_ylim(5.9, -1.3)
    key.set_axis_off()
    columns = [("video", 4.35), ("sound", 5.95), ("question", 7.55)]
    for name, x in columns:
        key.text(x, -0.55, name, ha="center", va="bottom", fontsize=6.1, color=INK2)
    key.text(9.3, -0.55, "v2", ha="center", va="bottom", fontsize=6.1, color=INK2)
    rows = [("correct", "Audio + video", ("on", "on", "on")),
            ("scene_audio_muted", "Video only", ("on", "off", "on")),
            ("padding", "Audio only", ("off", "on", "on")),
            ("neither", "Neither", ("off", "off", "on")),
            ("mismatched", "Audio + wrong video", ("other", "on", "on"))]
    for r, (condition, label, state) in enumerate(rows):
        y = r * 1.12
        key.text(3.7, y, label, ha="right", va="center", fontsize=6.8, color=INK)
        for (_, x), value in zip(columns, state):
            box = dict(xy=(x - 0.42, y - 0.32), width=0.84, height=0.64, lw=0.6)
            if value == "on":
                key.add_patch(Rectangle(**box, fc="#5a5a5a", ec="#5a5a5a"))
            elif value == "off":
                key.add_patch(Rectangle(**box, fc="white", ec="#9a9a9a", ls=(0, (1.5, 1))))
            else:
                key.add_patch(Rectangle(**box, fc="white", ec="#5a5a5a", hatch="//////"))
        value, _, _ = accuracy(list(answers["v2", condition].values()))
        key.text(9.3, y, f"{100 * value:.1f}%", ha="center", va="center", fontsize=6.8,
                 color=INK)
    key.text(0.0, 5.75, "solid: kept   dashed: removed   hatched: another clip's video",
             fontsize=5.8, color=INK2, va="center")
    save(fig, "conditions")


# ----------------------------------------------------------------------------- examples

SUCCESS = ("avqatest-14634", "Right only with both inputs")
FAILURE = ("avqatest-46975", "The picture overrides the right sound")


def draw_example(fig, cell, answers, questions, case, title, *, top=True, bottom=True):
    """One AVQA test question in one row: the frames the model sees, the scene sound, and
    v2's probability for each option with both inputs and with each input alone. In a
    stacked figure only the top row labels the frame times and only the bottom row has
    the time axis and the legend."""
    from PIL import Image
    from scipy.io import wavfile
    from scipy.signal import spectrogram

    q = questions[case]
    folder = DATA / "examples" / case
    frames = sorted(folder.glob("frame_*.jpg"))[::2]
    grid = cell.subgridspec(3, 7, height_ratios=[0.55, 0.45, 0.5],
                            width_ratios=[1] * 5 + [0.42, 2.25], hspace=0.1, wspace=0.06)
    for k, path in enumerate(frames):
        ax = fig.add_subplot(grid[0:2, k])
        # The model sees each image at 128 x 96 pixels.
        image = Image.open(path).convert("RGB").resize((128, 96), Image.Resampling.BICUBIC)
        ax.imshow(np.asarray(image), interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True), spine.set_linewidth(0.4), spine.set_color(INK2)
        if top:
            ax.set_title(f"{float(path.stem.split('_')[1]):.0f} s", fontsize=6.5, color=INK2,
                         pad=1.5)
        if k == 0:
            ax.annotate(title, xy=(0, 1), xycoords="axes fraction",
                        xytext=(0, 11 if top else 3), textcoords="offset points",
                        fontsize=8, fontweight="bold", color=INK, va="bottom")
    ax = fig.add_subplot(grid[2, :5])
    rate, wave = wavfile.read(folder / "scene.wav")
    f, t, power = spectrogram(wave.astype(np.float32), fs=rate, nperseg=512, noverlap=384)
    keep = f <= 6000
    ax.pcolormesh(t, f[keep] / 1000, 10 * np.log10(power[keep] + 1e-10), cmap="Greys",
                  shading="auto", rasterized=True)
    ax.set_xlim(0, 10)
    ax.set_ylabel("kHz", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6, length=1.5, pad=1)
    if bottom:
        ax.set_xlabel("Scene sound (spectrogram), seconds", fontsize=6.5, labelpad=1)
    else:
        ax.tick_params(axis="x", labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = fig.add_subplot(grid[0, 6])
    ax.set_axis_off()
    ax.text(0, 0.75, f"“{q['question']}”", fontsize=7.2, va="top", style="italic",
            color=INK, transform=ax.transAxes)
    conditions = [("correct", "audio\n+ video"), ("padding", "audio\nonly"),
                  ("scene_audio_muted", "video\nonly")]
    ax = fig.add_subplot(grid[1:, 6])
    ax.set_xlim(-1.55, 3.0)
    ax.set_ylim(3.5, -0.75)
    ax.set_axis_off()
    for c, (condition, label) in enumerate(conditions):
        row = answers["v2", condition][case]
        scores = np.array([float(row[f"score_{x}"]) for x in "ABCD"])
        probability = np.exp(scores - scores.max())
        probability /= probability.sum()
        ax.text(c + 0.4, -0.5, label, fontsize=6.3, color=INK2, ha="center", va="bottom",
                linespacing=0.95)
        for k, letter in enumerate("ABCD"):
            chosen = row["choice"] == letter
            ax.add_patch(Rectangle((c, k - 0.3), 0.8, 0.6, fc="#f0f0f0", ec="none"))
            ax.add_patch(Rectangle((c, k - 0.3), 0.8 * probability[k], 0.6,
                                   fc=COLOR["v2"] if chosen else "#a9c9f2", ec="none"))
            if probability[k] >= 0.02:
                inside = probability[k] > 0.55
                ax.text(c + (0.8 * probability[k] - 0.04 if inside else 0.8 * probability[k] + 0.04),
                        k, f"{100 * probability[k]:.0f}%", fontsize=5.8, va="center",
                        ha="right" if inside else "left", color="white" if inside else INK2)
    for k, letter in enumerate("ABCD"):
        correct = letter == q["answer"]
        ax.text(-0.1, k, f"{letter}. {q['choices'][k]}", fontsize=7, va="center", ha="right",
                color=INK, fontweight="bold" if correct else "normal")
    if bottom:
        ax.text(-1.55, 3.75, "Bold: correct option. Dark bar: v2's answer.", fontsize=6.2,
                color=INK2, va="top")


def examples():
    """The success and the failure example stacked, sharing labels, for the report."""
    answers, questions = load_answers()
    fig = plt.figure(figsize=(PAGE, 3.2))
    outer = fig.add_gridspec(2, 1, hspace=0.2)
    for i, ((case, title), letter) in enumerate(zip((SUCCESS, FAILURE), "ab")):
        draw_example(fig, outer[i], answers, questions, case, f"({letter}) {title}",
                     top=i == 0, bottom=i == 1)
    save(fig, "examples")


def example_success():
    answers, questions = load_answers()
    fig = plt.figure(figsize=(PAGE, 1.8))
    draw_example(fig, fig.add_gridspec(1, 1)[0], answers, questions, *SUCCESS)
    save(fig, "example_success")


def example_failure():
    answers, questions = load_answers()
    fig = plt.figure(figsize=(PAGE, 1.8))
    draw_example(fig, fig.add_gridspec(1, 1)[0], answers, questions, *FAILURE)
    save(fig, "example_failure")


FIGURES = dict(architecture=architecture, conditions=conditions, avqa_results=avqa_results,
               picture_over_sound=picture_over_sound, early_responses=early_responses,
               training_loss=training_loss, examples=examples,
               example_success=example_success, example_failure=example_failure)
# These need results that arrive later: each is made only once its data file exists.
LATER = dict(dailyomni_results=(dailyomni_results, "dailyomni_answers.csv.gz"),
             fdb_results=(fdb_results, "fdb/mixv2-scores.json"),
             train_vs_heldout=(train_vs_heldout, "train_avqa_counts.json"),
             matching_results=(matching_results, "matching_test.json"),
             fdb_comparison=(fdb_comparison, "fdb_published.json"))


def main():
    figures = dict(FIGURES)
    figures.update({name: make for name, (make, data) in LATER.items() if (DATA / data).exists()})
    names = sys.argv[1:] or list(figures)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        figures[name]()


if __name__ == "__main__":
    main()

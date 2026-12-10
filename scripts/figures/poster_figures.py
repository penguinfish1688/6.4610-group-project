"""Render the poster's figures: the report figures as 600 dpi PNGs in docs/figures/poster/.

    python scripts/figures/poster_figures.py

The poster (Google Slides, 48 x 36 in) places these images from the repository's public
raw URLs, so push them to main after rendering.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402

POSTER = mf.OUT / "poster"
NAMES = ["full_duplex", "architecture", "conditions", "avqa_results", "picture_over_sound",
         "examples", "example_failure", "matching_results", "early_responses", "fdb_results",
         "train_vs_heldout", "fdb_comparison"]


def full_duplex():
    """A full-duplex conversation on a timeline: the model can talk while the user talks and
    stops when interrupted; D2-Omni also sees one camera image per second."""
    from PIL import Image
    from matplotlib.patches import Rectangle

    plt, INK, INK2 = mf.plt, mf.INK, mf.INK2
    fig, ax = plt.subplots(figsize=(3.0, 1.6))
    rows = {"You": 2.0, "Camera": 1.0, "Model": 0.0}
    you = [(0.1, 2.7), (4.25, 5.6)]
    model = [(1.35, 1.75), (2.95, 4.55), (5.85, 7.9)]
    for start, end in you:
        ax.add_patch(Rectangle((start, 1.78), end - start, 0.44, fc="#a6a6a6", ec="none"))
    for start, end in model:
        ax.add_patch(Rectangle((start, -0.22), end - start, 0.44, fc=INK, ec="none"))
    frames = sorted((mf.DATA / "examples" / "avqatest-14634").glob("frame_*.jpg"))
    for k, path in enumerate(frames[:8]):
        image = Image.open(path).convert("RGB").resize((128, 96))
        ax.imshow(image, extent=(k + 0.06, k + 0.94, 0.68, 1.32), aspect="auto", zorder=2)
        ax.add_patch(Rectangle((k + 0.06, 0.68), 0.88, 0.64, fill=False, ec=mf.COLOR["v2"],
                               lw=0.9, zorder=3))
    note = dict(fontsize=6.3, color=INK2, ha="center", va="top")
    ax.text(1.55, -0.32, "“mm-hm” while\nyou talk", **note)
    ax.text(4.4, -0.32, "stops when\nyou interrupt", **note)
    ax.text(8.05, 1.0, "new: one image\nper second", fontsize=6.3, color=mf.COLOR["v2"],
            va="center", ha="left")
    ax.set_yticks(list(rows.values()), list(rows))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 8)
    ax.set_ylim(-1.05, 2.45)
    ax.set_xticks(range(0, 9, 2), [f"{t} s" for t in range(0, 9, 2)])
    save_png(fig, "full_duplex")


def save_png(fig, name):
    fig.savefig(POSTER / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=600)
    mf.plt.close(fig)
    print("wrote", POSTER / f"{name}.png")


def main():
    POSTER.mkdir(exist_ok=True)
    mf.save = save_png
    figures = dict(mf.FIGURES)
    figures.update({name: make for name, (make, _) in mf.LATER.items()})
    figures["full_duplex"] = full_duplex
    for name in sys.argv[1:] or NAMES:
        figures[name]()


if __name__ == "__main__":
    main()

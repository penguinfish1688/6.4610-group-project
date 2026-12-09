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
NAMES = ["architecture", "conditions", "avqa_results", "picture_over_sound", "examples",
         "matching_results", "early_responses", "fdb_results", "train_vs_heldout"]


def save_png(fig, name):
    fig.savefig(POSTER / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=600)
    mf.plt.close(fig)
    print("wrote", POSTER / f"{name}.png")


def main():
    POSTER.mkdir(exist_ok=True)
    mf.save = save_png
    figures = dict(mf.FIGURES)
    figures.update({name: make for name, (make, _) in mf.LATER.items()})
    for name in sys.argv[1:] or NAMES:
        figures[name]()


if __name__ == "__main__":
    main()

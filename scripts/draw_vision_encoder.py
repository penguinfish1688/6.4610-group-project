"""Render the native encoder architecture PNG from the checked-in checkpoint config.

Run from any directory with matplotlib installed:
    python scripts/draw_vision_encoder.py
This documents the official tower; streaming adapters are separate proposed work.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "model/vision_encoder/config.json").read_text())
    width = config["hidden_size"]
    out = config["out_hidden_size"]
    merged_width = width * config["spatial_merge_size"] ** 2
    taps = config["deepstack_visual_indexes"]
    ink, muted = "#152D45", "#526579"
    blue, teal, amber = "#3079AF", "#128279", "#AD7217"
    fig, ax = plt.subplots(figsize=(16, 13))
    fig.patch.set_facecolor("#FAFCFE")
    ax.set(xlim=(0, 16), ylim=(0, 13))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def label(x, y, text, size=13, color=ink, weight="normal", ha="center"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight,
                ha=ha, va="center", linespacing=1.5)

    def box(x, y, w, h, title, detail, edge=blue, fill="#EAF3FB"):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.12",
            linewidth=1.5, edgecolor=edge, facecolor=fill,
        ))
        label(x + w / 2, y + h * 0.67, title, 14, edge, "bold")
        label(x + w / 2, y + h * 0.30, detail, 12.5)

    def arrow(start, end, color=blue):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=15,
            linewidth=1.7, color=color, shrinkA=4, shrinkB=4,
        ))

    label(0.55, 12.52, "Qwen3-Omni · native vision encoder", 25, weight="bold", ha="left")
    label(0.55, 12.06, "30B-A3B-Instruct checkpoint  |  Dense ViT + four spatial mergers  |  ~539M parameters",
          13, color=muted, ha="left")

    x, w = 0.55, 5.45
    cx = x + w / 2
    box(x, 10.65, w, 1.0, "RGB image / sampled video frames",
        "Resize + normalize + pack 2 × 16 × 16 patches")
    box(x, 9.30, w, 1.0, "Patch embedding · Conv3d",
        f"[N, 1536] → [N, {width}]   |   kernel = stride = (2,16,16)")
    box(x, 8.13, w, 0.82, "Add learned spatial positions",
        "48 × 48 grid, bilinearly interpolated to H × W")
    arrow((cx, 10.65), (cx, 10.30))
    arrow((cx, 9.30), (cx, 8.95))

    # The main path follows the actual forward order, with zero-based tap indices.
    rows = [6.72, 5.42, 4.12, 2.82]
    starts = [0] + [i + 1 for i in taps]
    ends = taps + [config["depth"] - 1]
    arrow((cx, 8.13), (cx, rows[0] + 0.86))
    for idx, (y, start, end) in enumerate(zip(rows, starts, ends)):
        detail = f"{end - start + 1} blocks   |   [N, {width}] → [N, {width}]"
        if idx == len(rows) - 1:
            detail = f"{end - start + 1} blocks   |   last_hidden_state: [N, {width}]"
        box(x, y, w, 0.86, f"Vision blocks {start}–{end}",
            detail)
        if idx:
            arrow((cx, rows[idx - 1]), (cx, y + 0.86))
        if idx < len(taps):
            bx = 7.08
            box(bx, y, 4.0, 0.86, f"DeepStack merger {idx}",
                f"2 × 2 group → LN → MLP → {out}",
                edge=teal, fill="#E6F4F0")
            arrow((x + w, y + 0.43), (bx, y + 0.43), teal)
            arrow((bx + 4.0, y + 0.43), (11.85, y + 0.43), teal)
    label(8.98, 7.86, "Tap after blocks 8 / 16 / 24", 12, teal)

    # Branch outputs are collected separately from the final sequence embeddings.
    ax.add_patch(FancyBboxPatch(
        (11.85, 4.1), 3.6, 3.49, boxstyle="round,pad=0.015,rounding_size=0.12",
        linewidth=1.5, edgecolor=teal, facecolor="#E6F4F0",
    ))
    label(13.65, 7.12, "DeepStack outputs", 15, teal, "bold")
    label(13.65, 6.55, f"3 tensors: [N/4, {out}]", 13)
    label(13.65, 5.71, "Added at visual positions\nafter Thinker layers\n0, 1, 2 respectively", 13)
    label(13.65, 4.62, "No extra sequence tokens", 12, teal)

    box(x, 1.15, w, 1.05, "Final spatial merger",
        f"LN → 2 × 2 group → {merged_width} → GELU → {out}",
        edge=amber, fill="#FFF3DC")
    arrow((cx, rows[-1]), (cx, 2.20))
    box(7.08, 1.15, 8.37, 1.05, "Main visual tokens → Thinker input embeddings",
        f"pooler_output: [N/4, {out}]   |   replaces image/video placeholders",
        edge=amber, fill="#FFF3DC")
    arrow((x + w, 1.675), (7.08, 1.675), amber)
    label(11.26, 2.72, "Each merger MLP: 4608 → 4608 → GELU → 2048\n"
          "448 × 448 image: 784 patches → 196 visual tokens", 12, muted)

    # A block detail inset clarifies attention and distinguishes time from space.
    ax.add_patch(FancyBboxPatch(
        (7.08, 8.35), 8.37, 3.30, boxstyle="round,pad=0.015,rounding_size=0.12",
        linewidth=1.3, edgecolor="#B8C7D6", facecolor="#F0F5FA",
    ))
    label(11.26, 11.22, "Inside each of the 27 transformer blocks", 15, weight="bold")
    label(11.26, 10.57, "LayerNorm → 16-head attention + residual\n"
          "LayerNorm → MLP (1152 → 4304 → 1152) + residual", 13)
    label(11.26, 9.52, "2D rotary positions on Q/K  ·  72 dimensions/head\n"
          "Full spatial attention within each two-frame group\n"
          "Separate attention segments for different temporal groups", 12.5)
    label(11.26, 8.66, "Still-image path: repeat the current frame to fill the pair", 12, muted)

    label(0.55, 0.60, "N = Σ(T × H × W); T counts temporal groups, H/W count 16-pixel patches. All layer indices are zero-based.",
          11.5, muted, ha="left")
    label(0.55, 0.22, "Source: official checkpoint 26291f7 + Transformers v5.13.0. Streaming compression and D2 integration are separate work.",
          11, muted, ha="left")
    output = ROOT / "docs/assets/qwen3_omni_vision_encoder.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

"""Combine prepared datasets into one training manifest and config.

Use this to train on several sources together, for example the released InstructS2S
conversations with the new audiovisual episodes. Nothing is copied: the new manifest refers
to the existing prepared files, so it must be written in a folder that contains them all.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def merge(datasets, pattern, output):
    """Return a manifest with the rows of every dataset whose source is in the pattern."""
    output = Path(output).resolve()
    rows = []
    for dataset in datasets:
        dataset = Path(dataset).resolve()
        manifest = json.loads((dataset / "manifest.json").read_text())
        if manifest.get("format") != "d2_omni.dataset.v1":
            raise ValueError(f"Unsupported prepared dataset: {dataset}")
        if manifest.get("official_test_used_for_training") is not False:
            raise ValueError(f"Dataset must exclude official test media: {dataset}")
        if not dataset.is_relative_to(output.parent):
            raise ValueError(f"Write the manifest in a folder that contains {dataset}")
        for row in manifest["rows"]:
            if row["source"] in pattern:
                path = (dataset / row["path"]).relative_to(output.parent).as_posix()
                rows.append(dict(row, path=path))
    # Training rows first, then probe rows grouped by source, in the order of the pattern.
    order = list(dict.fromkeys(pattern))
    rows.sort(key=lambda row: (row["split"] != "train", order.index(row["source"])))
    counts = Counter((row["split"], row["source"]) for row in rows)
    for source in order:
        if counts["train", source] < 4:
            raise ValueError(f"{source}: the trainer needs at least four training conversations")
        if counts["probe", source] % 4:
            raise ValueError(f"{source}: probe conversations must come in blocks of four")
    if not any(split == "probe" for split, _ in counts):
        raise ValueError("The trainer needs probe conversations")
    return dict(
        format="d2_omni.dataset.v1",
        rows=rows,
        source_pattern=list(pattern),
        official_test_used_for_training=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", type=Path, nargs="+", required=True,
                        help="Prepared dataset folders, each with a manifest.json")
    parser.add_argument("--pattern", nargs="+", required=True,
                        help="Training order of sources; repeat a source to train on it more often")
    parser.add_argument("--output", type=Path, required=True, help="Manifest file to write")
    parser.add_argument("--config", type=Path, default=Path("configs/train-step9000-phase2.json"),
                        help="Training config to copy settings from")
    parser.add_argument("--bundle", type=Path, default=Path("weight/base_1030"))
    parser.add_argument("--max-updates", type=int, default=3000)
    parser.add_argument("--train-talker", action="store_true",
                        help="Also train the Talker; by default it is frozen and only the "
                             "text loss is trained")
    parser.add_argument("--gpu-name", default="A6000",
                        help="Text every GPU's name must contain; '' accepts any GPU")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    manifest = merge(args.datasets, args.pattern, args.output)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    config = json.loads(args.config.read_text())
    config.update(
        prepared_manifest=str(args.output.resolve()),
        prepared_root=str(args.output.resolve().parent),
        d2_source=str((args.bundle / "base_d2").resolve()),
        source_pattern=list(args.pattern),
        output=str(args.output.resolve().with_suffix("")) + "-run",
        max_updates=args.max_updates,
        freeze_talker=not args.train_talker,
        gpu_name=args.gpu_name,
    )
    config_path = args.output.with_name(args.output.stem + "-train-config.json")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    counts = Counter(f"{row['split']}/{row['source']}" for row in manifest["rows"])
    print(json.dumps(dict(manifest=str(args.output), config=str(config_path),
                          conversations=dict(counts)), indent=2))


if __name__ == "__main__":
    main()

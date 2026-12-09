"""Score multiple-choice answers with one forward pass per episode.

The model reads an episode's clip and spoken question up to the tick where the answer starts.
The score is its prediction for the answer's first text token, which is the choice letter.
Nothing from that tick onward is given to the model: the sequence ends there and the
assistant's own audio lane is silent, as in a new session before the assistant has spoken.

This differs from free-running generation in one way: the text tokens before the answer are
the reference ones, not the model's own. A free-running model that starts to respond before
the question ends gives a wrong answer, so each score also records the first earlier tick at
which the model would have responded. An answer counts as correct end to end when the letter
is right and the model does not respond early. It is about a hundred
times faster than generation, so thousands of clips and several input conditions are
affordable.

Conditions remove or replace inputs: ``padding`` hides the video, ``scene_audio_muted``
silences the clip's sound but keeps the spoken question, ``neither`` does both, and
``mismatched`` shows another clip's video.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

CONDITIONS = ("correct", "padding", "scene_audio_muted", "neither", "mismatched")
RESPONSE = 151669
SILENT_MEL = -1.5  # The audio frontend's value for zero energy.
EARLY_TICKS = 5  # 0.4 seconds.


def episode_spans(payload):
    """Each episode's place in a prepared conversation."""
    if "episodes" in payload:
        return [dict(id=row["id"], start_tick=row["start_tick"], end_tick=row["end_tick"],
                     scene_ms=row["scene_ms"]) for row in payload["episodes"]]
    # Released step-9,000 AVQA files: one vision segment per clip, in order.
    return [dict(id=f"{clip}", start_tick=segment["start_tick"], end_tick=segment["end_tick"],
                 scene_ms=segment["end_ms"])
            for clip, segment in zip(payload["source_members"], payload["vision_segments"],
                                     strict=True)]


class NoVideo(ValueError):
    """An episode with no image, such as a training episode whose video was removed."""


def answer_case(payload, span, pad_id):
    """The model inputs for one episode, ending at the answer's first tick.

    Returns the batch and the reference token at that tick.
    """
    import torch
    from scripts.xl_data import chunk_tensors

    start = span["start_tick"]
    targets = payload["tensors"]["text_target"][0, start:span["end_tick"]]
    responses = (targets == RESPONSE).nonzero().flatten().tolist()
    if len(responses) != 1 or responses[0] + 1 >= len(targets):
        raise ValueError(f"Expected exactly one answer in episode {span['id']}")
    count = responses[0] + 2  # Through the tick after RESPONSE, where the answer starts.
    tensors = {}
    for name, value in payload["tensors"].items():
        if name in {"system_prompt_input_ids", "speaker_ids"}:
            tensors[name] = value
        elif name.endswith("_mel"):
            tensors[name] = value[:, :, start * 8:(start + count) * 8]
        else:
            tensors[name] = value[:, start:start + count]
    segments = [dict(segment, start_tick=segment["start_tick"] - start,
                     end_tick=segment["end_tick"] - start)
                for segment in payload["vision_segments"]
                if segment["start_tick"] < start + count and segment["end_tick"] > start]
    if not segments:
        raise NoVideo(f"Episode {span['id']} has no video")
    batch = chunk_tensors(dict(tensors=tensors, ticks=count, vision_segments=segments),
                          0, count, pad_id)
    # The assistant has not spoken yet in a new session.
    batch["self_mel"] = torch.full_like(batch["self_mel"], SILENT_MEL)
    return batch, int(targets[responses[0] + 1])


def apply_condition(batch, condition, scene_ms, donor=None):
    """Remove or replace inputs. ``donor`` is another episode's batch, for ``mismatched``."""
    import torch

    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    result = dict(batch)
    if condition in {"scene_audio_muted", "neither"}:
        # 10-ms mel frames; two more cover the analysis window that crosses the clip's end.
        end = math.ceil(scene_ms / 10) + 2
        if end >= batch["env_mel"].shape[-1]:
            raise ValueError("The clip leaves no room for the spoken question")
        result["env_mel"] = batch["env_mel"].clone()
        result["env_mel"][..., :end] = SILENT_MEL
    if condition in {"padding", "neither", "mismatched"}:
        for name in ("vision_features", "vision_mask", "vision_deepstack"):
            result[name] = torch.zeros_like(batch[name])
    if condition == "mismatched":
        if donor is None:
            raise ValueError("The mismatched condition needs another episode's video")
        # Keep each image at its own time; ticks without an image in both clips stay empty.
        ticks = min(batch["vision_mask"].shape[1], donor["vision_mask"].shape[1])
        mask = batch["vision_mask"][:, :ticks] & donor["vision_mask"][:, :ticks]
        result["vision_mask"][:, :ticks] = mask
        result["vision_features"][:, :ticks] = donor["vision_features"][:, :ticks] * mask[..., None]
        result["vision_deepstack"][:, :, :ticks] = (
            donor["vision_deepstack"][:, :, :ticks] * mask[None, ..., None])
    return result


def wilson(correct, total, z=1.959964):
    """95% confidence interval for a proportion."""
    if total == 0:
        return [0.0, 1.0]
    rate = correct / total
    center = (rate + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [center - half, center + half]


def mcnemar(only_first, only_second):
    """Exact two-sided p-value that two conditions are equally accurate on the same episodes."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1)) / 2**total
    return min(1.0, 2 * tail)


def responds_early(row):
    """Whether the model would start to respond well before the question ends.

    Generation often responds one tick before the reference and still answers the question,
    so only a response more than EARLY_TICKS before the reference tick counts.
    """
    at = row["responds_early_at"]
    return at is not None and row["ticks"] - 2 - at > EARLY_TICKS


def end_to_end(row):
    """Whether free-running generation would start its answer with the right letter."""
    return row["top_token_is_reference"] and not responds_early(row)


def summarize(rows):
    """Accuracy by source and condition, and paired differences from the correct inputs."""
    cells = defaultdict(dict)
    for row in rows:
        cells[row["source"], row["condition"]][row["id"]] = row
    summary = {}
    for (source, condition), found in sorted(cells.items()):
        total = len(found)
        right = sum(row["choice"] == row["reference"] for row in found.values())
        strict = sum(row["top_token_is_reference"] for row in found.values())
        entry = dict(
            episodes=total, correct=right, accuracy=right / total, interval_95=wilson(right, total),
            # Stricter: the most likely token of the whole vocabulary is the right letter.
            correct_any_token=strict, accuracy_any_token=strict / total,
            response_token_predicted=sum(row["response_predicted"] for row in found.values()) / total,
        )
        if all("responds_early_at" in row for row in found.values()):
            whole = sum(end_to_end(row) for row in found.values())
            entry.update(
                responds_early=sum(responds_early(row) for row in found.values()) / total,
                correct_end_to_end=whole, accuracy_end_to_end=whole / total,
                interval_95_end_to_end=wilson(whole, total),
            )
        base = cells.get((source, "correct"))
        if base and condition != "correct":
            shared = sorted(set(base) & set(found))
            lost = sum(base[i]["choice"] == base[i]["reference"]
                       and found[i]["choice"] != found[i]["reference"] for i in shared)
            gained = sum(base[i]["choice"] != base[i]["reference"]
                         and found[i]["choice"] == found[i]["reference"] for i in shared)
            entry["against_correct_inputs"] = dict(
                episodes=len(shared), right_only_with_correct_inputs=lost,
                right_only_with_this_condition=gained,
                accuracy_difference=(gained - lost) / len(shared) if shared else None,
                p_value=mcnemar(lost, gained),
            )
        summary.setdefault(source, {})[condition] = entry
    return summary


def load_model(bundle, variant, device):
    """Load the model as free-running inference does (scripts.infer_omni)."""
    from d2_qwen.model.loading import load_model as load_backbone
    from model.release_bundle import inference_config
    from scripts.inference_checkpoint import restore_inference_checkpoint
    from scripts.quantize_experts import quantize

    cfg = inference_config(bundle)
    model, _ = load_backbone(cfg["d2_source"], device="cpu", offline=True, training=True)
    if variant == "finetuned":
        model.enable_vision()
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    quantize(model, cfg, device, training=False)
    # Inference's expert kernel copies one expert's weights per token, which only fits a
    # single streaming tick. Whole episodes need the grouped kernel that training uses.
    from model import int8_runtime

    int8_runtime.kernels._frozen_int8_grouped_linear = (
        int8_runtime._REFERENCE_FROZEN_INT8_GROUPED_LINEAR)
    step =(restore_inference_checkpoint(model, cfg["output"])["step"]
            if variant == "finetuned" else "base-d2")
    model.to(device=device).eval().requires_grad_(False)
    return model, cfg, step


def run(args):
    import torch
    from scripts.causal_attention import set_causal_path
    from scripts.evaluation.report import digest

    root = args.dataset.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    files = [row for row in manifest["rows"]
             if row["split"] in args.splits and (not args.sources or row["source"] in args.sources)]
    if args.shard:
        files = files[args.shard[0]::args.shard[1]]
    if not files:
        raise ValueError("No prepared files selected")
    args.output.mkdir(parents=True, exist_ok=True)
    name = "answers-{:03d}-of-{:03d}.jsonl".format(*args.shard) if args.shard else "answers.jsonl"
    answers = args.output / name
    done = set()
    if answers.exists():
        done = {(row["id"], row["condition"])
                for row in map(json.loads, answers.read_text().splitlines())}
    device = torch.device("cuda:0")
    model, cfg, step = load_model(args.bundle.resolve(), args.model, device)
    tokenizer = model.processor.tokenizer
    letters = {}
    for letter in "ABCD":
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Choice letter {letter} is not one token")
        letters[ids[0]] = letter
    captured = {}
    run_thinker = model._run_thinker

    def keep_text_logits(*positional, **named):
        result = run_thinker(*positional, **named)
        captured["text_logits"] = result[1]
        return result

    model._run_thinker = keep_text_logits
    set_causal_path(model, True)
    print(json.dumps(dict(event="model_ready", checkpoint=step, files=len(files),
                          conditions=args.conditions)), flush=True)
    donor = donor_id = None
    scored = skipped = 0
    with answers.open("a") as stream:
        for row in files:
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or digest(path) != row["sha256"]:
                raise ValueError(f"Prepared file differs from the manifest: {path}")
            payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            stem = Path(row["path"]).stem
            for index, span in enumerate(episode_spans(payload)):
                # Released files name episodes by clip; add the file and position, as the
                # free-running runner does, so results can be joined.
                identity = span["id"] if "episodes" in payload else f"{stem}-{index:03d}"
                try:
                    batch, reference = answer_case(payload, span, model.pad_id)
                except NoVideo:
                    # Training files hold episodes whose video was removed on purpose; they
                    # have no image to remove or replace, so they are left out and counted.
                    skipped += 1
                    continue
                if reference not in letters:
                    raise ValueError(f"The answer of {identity} does not start with a choice letter")
                # Sound matching has two choices; AVQA questions have four.
                choices = "AB" if "match" in row["source"] else "ABCD"
                for condition in args.conditions:
                    if (identity, condition) in done:
                        continue
                    if condition == "mismatched" and donor is None:
                        continue  # The first episode has no earlier clip to borrow from.
                    inputs = apply_condition(batch, condition, span["scene_ms"], donor)
                    if args.model == "base-d2":  # The original model has no visual lane.
                        inputs = {key: value for key, value in inputs.items()
                                  if not key.startswith("vision_")}
                    inputs = {key: value.to(device) for key, value in inputs.items()}
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        model(**inputs, audio_start_frame=0, state=None,
                              memory_frames=cfg["memory_frames"])
                    logits = captured.pop("text_logits")
                    count = batch["text_target"].shape[1]
                    if logits.shape[:2] != (1, count):
                        raise ValueError(f"Unexpected text logits shape: {tuple(logits.shape)}")
                    final = logits[0, -1].float()
                    # Ticks before the reference RESPONSE where the model would respond.
                    early = (logits[0, :-2].argmax(dim=-1) == RESPONSE).nonzero().flatten()
                    scores = {letter: float(final[token]) for token, letter in letters.items()}
                    top = int(final.argmax())
                    record = dict(
                        id=identity, source=row["source"], condition=condition,
                        reference=letters[reference],
                        choice=max(choices, key=scores.get), scores=scores,
                        top_token=tokenizer.decode([top]),
                        top_token_is_reference=top == reference,
                        response_predicted=int(logits[0, -2].argmax()) == RESPONSE,
                        responds_early_at=int(early[0]) if len(early) else None,
                        ticks=count, checkpoint=step,
                    )
                    if condition == "mismatched":
                        record["video_from"] = donor_id
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    scored += 1
                    if scored % 200 == 0:
                        print(json.dumps(dict(event="progress", scored=scored)), flush=True)
                donor, donor_id = batch, identity
    print(json.dumps(dict(event="done", scored=scored, skipped_without_video=skipped)), flush=True)
    if not args.shard:
        write_summary(args.output)


def write_summary(output):
    rows = {}
    for path in sorted(Path(output).glob("answers*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            rows[row["id"], row["condition"]] = row
    summary = summarize(rows.values())
    (Path(output) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, help="Prepared dataset folder with a manifest.json")
    parser.add_argument("--bundle", type=Path, default=Path("weight/base_1030"))
    parser.add_argument("--model", choices=("finetuned", "base-d2"), default="finetuned")
    parser.add_argument("--splits", nargs="+", default=["test", "probe"],
                        help="Splits to score; training files are never scored by default")
    parser.add_argument("--sources", nargs="+", help="Only these sources; default: all")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        default=["correct", "padding", "scene_audio_muted", "neither"])
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"),
                        help="Score every COUNT-th file starting at INDEX, for parallel jobs")
    parser.add_argument("--summarize", action="store_true",
                        help="Only combine the answers already in --output into summary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.summarize:
        write_summary(args.output)
        return
    if not args.dataset:
        raise ValueError("--dataset is required")
    if args.model == "base-d2" and set(args.conditions) - {"padding", "neither"}:
        raise ValueError("Original D2 has no visual lane; use --conditions padding neither")
    run(args)


if __name__ == "__main__":
    main()

"""Build D2-Omni training tensors from planned audiovisual episodes.

Each episode is a video clip with scene sound, then a spoken question, then the spoken answer.
The layout matches the released step-9,000 AVQA tensors: the question starts on the first tick
after the clip ends, INTERRUPT and RESPONSE sit six ticks after the question starts and stops,
and eleven ticks follow the end-of-speech code. Runs without the private SLS data loaders.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

from d2.prompts import task_system_prompt_token_ids
from d2_qwen.model.constants import CODEC_SILENCE_FRAME
from d2_qwen.model.mel import causal_log_mel
from d2_qwen.model.utils import ensure_duplex_control_token
from scripts.prepare_audio_dataset import (
    BOS,
    EOS,
    INTERRUPT,
    MIMI_REVISION,
    RESPONSE,
    SAMPLES_PER_TICK,
    MimiEncoder,
    read_audio,
    sha256,
    validate_targets,
)

TAIL_TICKS = 11  # Ticks after the end-of-speech code, as in the released AVQA tensors.
EPISODE_KEYS = {
    "id", "source", "split", "groups", "clip", "video", "scene_audio", "user_text",
    "user_voice", "user_audio", "assistant_text", "assistant_audio", "label",
}


def read_clip_audio(path):
    """The clip's complete mono 24-kHz sound track, untrimmed so it stays aligned with video."""
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=24000)
    parts = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"Clip has no sound track: {path}")
        for frame in container.decode(container.streams.audio[0]):
            parts.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(frame))
        parts.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(None))
    values = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
    if len(values) < 24000 or not np.isfinite(values).all():
        raise ValueError(f"Clip sound is shorter than one second or nonfinite: {path}")
    return torch.from_numpy(np.clip(values, -1.0, 1.0))


def read_episodes(path, root):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError("Empty episode list")
    identities, group_split = set(), {}
    for row in rows:
        if set(row) != EPISODE_KEYS:
            raise ValueError(f"Episode fields differ from the planned format: {sorted(row)}")
        if row["id"] in identities:
            raise ValueError(f"Duplicate episode id: {row['id']}")
        identities.add(row["id"])
        if row["split"] not in {"train", "probe", "test"} or not row["groups"]:
            raise ValueError("Each episode needs a train, probe or test split and its source videos")
        if not isinstance(row["video"], bool) or not (row["video"] or row["scene_audio"]):
            raise ValueError("An episode needs its video, its scene sound, or both")
        for group in row["groups"]:
            if group_split.setdefault(group, row["split"]) != row["split"]:
                raise ValueError(f"Source video appears in both splits: {group}")
        for name in (row["clip"], row["scene_audio"], row["user_audio"], row["assistant_audio"]):
            if name is not None and not (root / name).is_file():
                raise FileNotFoundError(f"Missing media for episode {row['id']}: {name}")
    return rows


def assemble_episode(row, root, tokenizer):
    """Place scene sound, spoken question and spoken answer on one 80-ms timeline."""
    clip = read_clip_audio(root / row["clip"])
    scene = torch.zeros_like(clip)
    if row["scene_audio"] == row["clip"]:
        scene = clip
    elif row["scene_audio"] is not None:
        # Another clip's sound, cut or zero-padded to this clip's length.
        donor = read_clip_audio(root / row["scene_audio"])
        count = min(len(clip), len(donor))
        scene[:count] = donor[:count]
    user = read_audio(root / row["user_audio"])
    assistant = read_audio(root / row["assistant_audio"])
    lexical = tokenizer.encode(row["assistant_text"], add_special_tokens=False)
    if not lexical or set(lexical) & set(tokenizer.all_special_ids):
        raise ValueError("Assistant text must contain lexical tokens and no special tokens")
    user_ticks = len(user) // SAMPLES_PER_TICK
    assistant_ticks = len(assistant) // SAMPLES_PER_TICK
    if user_ticks < 2:
        raise ValueError("Question audio needs at least two audible 80-ms frames")
    if len(lexical) > assistant_ticks:
        raise ValueError(
            f"{row['id']}: answer has {len(lexical)} tokens but only {assistant_ticks} audio frames"
        )
    question = math.ceil(len(clip) / SAMPLES_PER_TICK)
    interrupt, response = question + 6, question + user_ticks - 1 + 6
    speech_start = response + 1
    speech_end = speech_start + assistant_ticks
    ticks = speech_end + TAIL_TICKS
    environment = torch.zeros(ticks * SAMPLES_PER_TICK)
    environment[: len(scene)] = scene
    start = question * SAMPLES_PER_TICK
    environment[start : start + len(user)] = user
    own = torch.zeros(ticks * SAMPLES_PER_TICK)
    start = speech_start * SAMPLES_PER_TICK
    own[start : start + len(assistant)] = assistant
    return dict(
        id=row["id"],
        source=row["source"],
        split=row["split"],
        clip=row["clip"],
        video=row["video"],
        scene_audio=row["scene_audio"],
        ticks=ticks,
        environment=environment,
        assistant=own,
        scene_ms=len(clip) * 1000 / 24000,
        # One image per started second, as in the released AVQA preparation.
        images=math.ceil(len(clip) / 24000) if row["video"] else 0,
        event=dict(interrupt=interrupt, response=response, speech_start=speech_start,
                   speech_end=speech_end, lexical=lexical),
    )


def check_episodes(rows, root, tokenizer, load_images, workers=1):
    """Measure every episode and set aside those whose media cannot be used.

    Returns the usable episodes without their audio, and the skipped ones with the reason.
    A few clips in a large download have no sound track or too few frames; they must not stop
    the build or fail later, after conversations have been planned around them.
    """
    import av
    from concurrent.futures import ThreadPoolExecutor

    def check(row):
        try:
            episode = assemble_episode(row, root, tokenizer)
            if episode["images"]:
                load_images(root / row["clip"], episode["images"])
        except (ValueError, av.FFmpegError) as error:
            return None, dict(id=row["id"], clip=row["clip"], error=str(error))
        return {key: value for key, value in episode.items()
                if key not in {"environment", "assistant"}}, None

    usable, skipped = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for episode, problem in pool.map(check, rows):  # Results keep the order of the rows.
            if episode is None:
                skipped.append(problem)
            else:
                usable.append(episode)
    return usable, skipped


def checked_episodes(path, episodes_sha256, check):
    """The media check's result, saved so that later and parallel runs do not repeat it."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["episodes_sha256"] != episodes_sha256:
            raise ValueError("The episode list changed since this build started; start a new output")
        return saved["usable"], saved["skipped"]
    usable, skipped = check()
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(dict(episodes_sha256=episodes_sha256, usable=usable,
                                         skipped=skipped)) + "\n", encoding="utf-8")
    temporary.replace(path)
    return usable, skipped


def pack_episodes(episodes, minimum_ticks, probe_conversations=4):
    """Group episodes into conversations of one split and one source.

    Training conversations are filled until they reach the minimum length. Probe episodes are
    divided evenly into exactly four conversations per source, because the trainer measures
    development loss in blocks of four conversations of the same source. A test episode is a
    file of its own, so its audio features are those of a new session, as in evaluation.
    """
    groups = [[row] for row in episodes if row["split"] == "test"]
    for split in ("train", "probe"):
        for source in sorted({row["source"] for row in episodes if row["split"] == split}):
            members = [row for row in episodes if (row["split"], row["source"]) == (split, source)]
            if split == "probe":
                count = len(members)
                chunks = [members[index * count // probe_conversations :
                                  (index + 1) * count // probe_conversations]
                          for index in range(probe_conversations)]
            else:
                chunks, current, ticks = [], [], 0
                for row in members:
                    current.append(row)
                    ticks += row["ticks"]
                    if ticks >= minimum_ticks:
                        chunks.append(current)
                        current, ticks = [], 0
                if current and chunks:
                    chunks[-1].extend(current)
                elif current:
                    chunks.append(current)
            for chunk in chunks:
                if sum(row["ticks"] for row in chunk) < minimum_ticks:
                    raise ValueError(
                        f"{split}/{source}: too few episodes for conversations of "
                        f"{minimum_ticks * 0.08:g} seconds"
                    )
            groups.extend(chunks)
    return groups


def make_payload(group, processor, codec, encode_frames, pad_id, blank):
    """One prepared conversation in the trainer's ``d2_omni.prepared.xl.v1`` format.

    ``blank`` is the encoding of one image, used only for its shape when every episode in the
    conversation has its video hidden.
    """
    ticks = sum(row["ticks"] for row in group)
    environment = torch.cat([row["environment"] for row in group])
    clean_self = torch.cat([row["assistant"] for row in group])
    # Encode the complete assistant timeline once; never join separately encoded codes.
    codes = codec.encode(clean_self).clone()
    text = torch.full((ticks,), pad_id, dtype=torch.long)
    activity = torch.zeros(ticks, dtype=torch.bool)
    interrupt_class = torch.zeros(ticks, dtype=torch.long)
    boundaries, segments, spans, offset = [], [], [], 0
    for row in group:
        event = row["event"]
        interrupt, response = offset + event["interrupt"], offset + event["response"]
        start, end = offset + event["speech_start"], offset + event["speech_end"]
        text[interrupt], text[response] = INTERRUPT, RESPONSE
        # The model requires every INTERRUPT target to carry a nonzero class; the released
        # AVQA tensors use class 1.
        interrupt_class[interrupt] = 1
        text[response + 1 : response + 1 + len(event["lexical"])] = torch.tensor(event["lexical"])
        activity[start:end] = True
        boundaries.append((response, end))
        if row["images"]:
            features, deepstack = encode_frames(row)
            if features.shape[:2] != (row["images"], 12):
                raise ValueError(f"{row['id']}: expected {row['images']} images of 12 tokens")
            segments.append(dict(start_tick=offset, end_tick=offset + row["ticks"],
                                 features=features, deepstack=deepstack, end_ms=row["scene_ms"]))
        spans.append(dict(id=row["id"], clip=row["clip"], start_tick=offset,
                          end_tick=offset + row["ticks"], scene_ms=row["scene_ms"],
                          video=row["video"], scene_audio=row["scene_audio"]))
        offset += row["ticks"]
    if not segments:
        # The trainer reads feature sizes from the first segment. With no video at all, give
        # it one zero image that ends at time zero, so every visual position is padding.
        features, deepstack = blank
        segments.append(dict(start_tick=0, end_tick=ticks, features=torch.zeros_like(features),
                             deepstack=[torch.zeros_like(layer) for layer in deepstack],
                             end_ms=0.0))
    codes[~activity] = torch.tensor(CODEC_SILENCE_FRAME)
    for response, end in boundaries:
        codes[response, 0], codes[end, 0] = BOS, EOS
    env16 = torch.from_numpy(resample_poly(environment.numpy(), 2, 3).astype(np.float32))
    self16 = torch.from_numpy(resample_poly(clean_self.numpy(), 2, 3).astype(np.float32))
    # Code2Wav playback delay; the model adds its own 80-ms delay to the self lane.
    self16 = F.pad(self16, (371, 0))[: ticks * 1280]
    batch = dict(
        env_mel=causal_log_mel(env16, processor.feature_extractor)[None],
        self_mel=causal_log_mel(self16, processor.feature_extractor)[None],
        text_target=text[None],
        codec_target=codes[None],
        frame_mask=torch.ones(1, ticks, dtype=torch.bool),
        assistant_mask=activity[None],
        interrupt_end_weight_class=interrupt_class[None],
        system_prompt_input_ids=torch.tensor(
            task_system_prompt_token_ids(processor.tokenizer)["avqa"]
        )[None],
    )
    validate_targets(batch, pad_id)
    return dict(
        format="d2_omni.prepared.xl.v1",
        tensors=batch,
        ticks=ticks,
        source=group[0]["source"],
        task="avqa",
        split=group[0]["split"],
        vision_segments=segments,
        source_members=[Path(row["clip"]).stem for row in group],
        episodes=spans,
        control_offset_frames=6,
    )


def read_progress(folder, episodes_sha256, name="progress.jsonl"):
    """Conversations already finished in this output folder, by file name.

    Each run appends to its own progress file ``name``; parallel shards use different names.
    The first line of every progress file records the episode list, so a build never
    continues with a different plan.
    """
    own = Path(folder) / name
    if not own.exists():
        own.write_text(json.dumps(dict(episodes_sha256=episodes_sha256)) + "\n", encoding="utf-8")
    finished = {}
    for path in sorted(Path(folder).glob("progress*.jsonl")):
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if not lines or lines[0].get("episodes_sha256") != episodes_sha256:
            raise ValueError(
                "The episode list changed since this build started; start a new output")
        finished.update({line["record"]["path"]: line for line in lines[1:]})
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=Path, required=True, help="episodes.jsonl from the plan")
    parser.add_argument("--media-root", type=Path,
                        help="Folder holding videos/ and speech/; default: the episode list's folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path("weight/base_1030"))
    parser.add_argument("--mimi", default="kyutai/mimi")
    parser.add_argument("--mimi-revision", default=MIMI_REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--minimum-seconds", type=float, default=720)
    parser.add_argument("--codec-chunk-frames", type=int, default=65)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted build in its existing output folder")
    parser.add_argument("--check-only", action="store_true",
                        help="Only check the media and save the result for later runs")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"),
                        help="Build only every COUNT-th conversation, starting at INDEX, so "
                             "several jobs can share one output folder; finish with a run "
                             "without --shard")
    parser.add_argument("--workers", type=int, default=1, help="Threads for the media check")
    args = parser.parse_args()
    if args.shard and not 0 <= args.shard[0] < args.shard[1]:
        raise ValueError("--shard INDEX must be at least 0 and below COUNT")
    progress_name = ("progress-{:03d}-of-{:03d}.jsonl".format(*args.shard) if args.shard
                     else "progress.jsonl")
    if (args.output / "manifest.json").exists():
        raise FileExistsError("This dataset is complete; existing datasets are immutable")
    if args.output.exists() and not args.resume:
        raise FileExistsError("The output folder exists; pass --resume to continue that build")
    if not math.isfinite(args.minimum_seconds) or args.minimum_seconds <= 0:
        raise ValueError("minimum-seconds must be positive and finite")
    root = args.media_root or args.episodes.parent
    rows = read_episodes(args.episodes, root)
    from transformers import Qwen3OmniMoeProcessor
    from model.vision_encoder import Qwen3OmniMoeVisionEncoder
    from model.vision_stream import encode_images
    from scripts.prepare_avqa import sample_images

    processor = Qwen3OmniMoeProcessor.from_pretrained(
        args.bundle / "base_model", local_files_only=True
    )
    cfg = json.loads((args.bundle / "base_model/config.json").read_text())
    pad_id = ensure_duplex_control_token(
        processor.tokenizer, vocab_size=cfg["thinker_config"]["text_config"]["vocab_size"]
    )
    # First pass: check media and measure lengths, to plan conversations without holding audio.
    by_id = {row["id"]: row for row in rows}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_sha256 = sha256(args.episodes)
    lengths, skipped = checked_episodes(
        args.output / "checked.json", plan_sha256,
        lambda: check_episodes(rows, root, processor.tokenizer, sample_images, args.workers),
    )
    print(json.dumps(dict(usable_episodes=len(lengths), skipped_episodes=len(skipped))), flush=True)
    groups = pack_episodes(lengths, math.ceil(args.minimum_seconds / 0.08))
    if args.check_only:
        print(json.dumps(dict(conversations=len(groups))))
        return
    vision = Qwen3OmniMoeVisionEncoder.from_pretrained(args.bundle / "vision_encoder")
    vision.to(device=args.device, dtype=torch.bfloat16).eval()

    def encode_frames(episode):
        images, _ = sample_images(root / episode["clip"], episode["images"])
        return encode_images(vision, processor.image_processor, images)

    from PIL import Image

    blank = encode_images(vision, processor.image_processor, [Image.new("RGB", (128, 96))])
    codec = MimiEncoder(args.mimi, args.mimi_revision, args.device, args.codec_chunk_frames)
    (args.output / "prepared").mkdir(parents=True, exist_ok=True)
    finished = read_progress(args.output, plan_sha256, progress_name)
    records = []
    for index, group in enumerate(groups):
        if args.shard and index % args.shard[1] != args.shard[0]:
            continue
        name = f"prepared/{group[0]['source']}-{group[0]['split']}-{index:06d}.pt"
        members = [row["id"] for row in group]
        if name in finished:
            if finished[name]["members"] != members:
                raise ValueError(f"{name} was built from different episodes; start a new output")
            records.append(finished[name]["record"])
            continue
        materialized = [assemble_episode(by_id[row["id"]], root, processor.tokenizer)
                        for row in group]
        payload = make_payload(materialized, processor, codec, encode_frames, pad_id, blank)
        del materialized
        path = args.output / name
        # Write under a temporary name so an interrupted save never looks complete.
        temporary = path.with_suffix(f".{progress_name}.partial")
        torch.save(payload, temporary)
        temporary.replace(path)
        records.append(dict(
            path=name,
            source=payload["source"],
            split=payload["split"],
            ticks=payload["ticks"],
            bytes=path.stat().st_size,
            sha256=sha256(path),
        ))
        del payload
        with (args.output / progress_name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(members=members, record=records[-1])) + "\n")
        print(f"Prepared {index + 1}/{len(groups)}: {path}", flush=True)
    if args.shard:
        print(json.dumps(dict(shard=args.shard, conversations=len(records))))
        return
    sources = sorted({row["source"] for row in records})
    manifest = dict(
        format="d2_omni.dataset.v1",
        rows=records,
        source_pattern=sources,
        official_test_used_for_training=False,
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    counts = Counter(f"{row['split']}/{row['source']}" for row in records)
    ready = all(counts[f"{split}/{source}"] >= 4 for split in ("train", "probe")
                for source in sources)
    provenance = dict(
        format="d2_omni.av_episodes.v1",
        episodes_sha256=plan_sha256,
        mimi=args.mimi,
        mimi_revision=args.mimi_revision,
        codec_chunk_frames=args.codec_chunk_frames,
        training_ready=ready,
        conversation_counts=dict(counts),
        episodes=lengths,
        skipped=skipped,
    )
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(dict(
        output=str(args.output),
        training_ready=ready,
        conversations=dict(counts),
        skipped_episodes=len(skipped),
        note="The trainer needs four conversations per source in each split.",
    )))


if __name__ == "__main__":
    main()

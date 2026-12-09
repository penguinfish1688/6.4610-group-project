"""Plan audiovisual training episodes from AVQA annotations.

Two episode types are planned, both answered with a choice letter and its wording:

* ``avqa_shuffled``: an AVQA question with its four options in a new random order. In the
  training split, some episodes hide the video or mute the scene sound.
* ``av_match``: the clip plays with its own sound or with another clip's sound, and the
  question asks whether sound and video belong together. Neither input alone can answer it.

This step is pure Python and reads no media. It writes the episode list for
``scripts.av_dataset.build``, the sentences to synthesize, and the clips to download.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

LETTERS = "ABCD"
# The spoken frame around every question, transcribed from the recorded step-9,000 AVQA demo
# inputs. The words are as spoken there; the punctuation is reconstructed.
OPENING = "Listen to the preceding audio."
INSTRUCTION = (
    "Say only the correct choice letter, a period, and that choice's complete answer text, "
    "in the format X. answer text. Do not say anything else."
)
MATCH_QUESTIONS = (
    "Does the sound you hear match what you see in the video?",
    "Is the sound coming from the scene shown in the video?",
    "Do the audio and the video belong together?",
    "Does this sound go with this video?",
)


def clip_key(name):
    """Same normalization as scripts.prepare_avqa.clip_key, repeated so planning needs no torch."""
    video, second = Path(name).stem.rsplit("_", 1)
    return f"{video}_{int(second):06d}"


def source_video(clip):
    return clip.rsplit("_", 1)[0]


def release_sources(path):
    """Source videos an earlier prepared release already used, by split."""
    used = {"train": set(), "probe": set()}
    for split, sources in used.items():
        for line in (Path(path) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["source"] == "avqa":
                sources.update(source_video(clip_key(clip)) for clip in row["source_members"])
    return used


def select_clips(train_rows, test_rows, *, train, probe, seed, available=None, earlier=None):
    """Choose one clip per source video for each split.

    Every source video in the official test file is excluded. Splits never share a source
    video. A source video in an earlier release's probe split stays out of the new training
    split, so that earlier development set remains valid; new probe clips are new to both.
    """
    earlier = earlier or {"train": set(), "probe": set()}
    test_sources = {source_video(clip_key(row["video_name"])) for row in test_rows}
    by_source = {}
    for row in sorted(train_rows, key=lambda row: row["id"]):
        clip = clip_key(row["video_name"])
        source = source_video(clip)
        if source in test_sources or (available is not None and clip not in available):
            continue
        if len(row["multi_choice"]) != 4 or not 0 <= row["answer"] < 4:
            continue
        by_source.setdefault(source, dict(row, clip=clip))
    sources = sorted(by_source)
    random.Random(seed).shuffle(sources)
    fresh = [s for s in sources if s not in earlier["train"] and s not in earlier["probe"]]
    if len(fresh) < probe:
        raise ValueError(f"Only {len(fresh)} unused source videos for {probe} probe clips")
    probe_sources = fresh[:probe]
    taken = set(probe_sources)
    train_sources = [s for s in sources if s not in taken and s not in earlier["probe"]][:train]
    if len(train_sources) < train:
        raise ValueError(f"Only {len(train_sources)} source videos for {train} training clips")
    return dict(
        train=[by_source[source] for source in train_sources],
        probe=[by_source[source] for source in probe_sources],
    )


def speech_path(role, voice, text):
    digest = hashlib.sha1(f"{role}|{voice}|{text}".encode()).hexdigest()[:16]
    return f"speech/{role}/{digest}.wav"


def clean(option):
    return " ".join(str(option).split()).rstrip(".")


def spoken_question(question, choices):
    options = " ".join(f"{LETTERS[index]}. {choice}" for index, choice in enumerate(choices))
    return f"{OPENING} {question.strip()} Choices: {options} {INSTRUCTION}"


def episode(identity, source, split, row, *, video, scene_audio, groups, user_text,
            assistant_text, voice, label):
    return dict(
        id=identity,
        source=source,
        split=split,
        groups=sorted(groups),
        clip=row["media"],
        video=video,
        scene_audio=scene_audio,
        user_text=user_text,
        user_voice=voice,
        user_audio=speech_path("user", voice, user_text),
        assistant_text=assistant_text,
        assistant_audio=speech_path("assistant", 0, assistant_text),
        label=label,
    )


def avqa_episode(row, split, rng, *, video_dropout, scene_mute, voices):
    order = list(range(4))
    rng.shuffle(order)
    choices = [clean(row["multi_choice"][index]) for index in order]
    answer = order.index(row["answer"])
    # Inputs are removed only in training; probe episodes always have video and scene sound.
    draw = rng.random() if split == "train" else 1.0
    video = draw >= video_dropout
    muted = video_dropout <= draw < video_dropout + scene_mute
    return episode(
        f"avqa-{row['clip']}", "avqa_shuffled", split, row,
        video=video,
        scene_audio=None if muted else row["media"],
        groups=[source_video(row["clip"])],
        user_text=spoken_question(row["question_text"], choices),
        assistant_text=f"{LETTERS[answer]}. {choices[answer]}",
        voice=rng.randrange(voices),
        label=dict(qa_id=row["id"], choices=choices, answer=answer, option_order=order,
                   question_type=row.get("question_type")),
    )


def match_episode(row, donor, matched, split, rng, *, voices):
    words = ["Yes", "No"]
    rng.shuffle(words)
    answer = words.index("Yes" if matched else "No")
    question = rng.choice(MATCH_QUESTIONS)
    return episode(
        f"match-{row['clip']}", "av_match", split, row,
        video=True,
        scene_audio=row["media"] if matched else donor["media"],
        groups={source_video(row["clip"]), source_video((row if matched else donor)["clip"])},
        user_text=spoken_question(question, words),
        assistant_text=f"{LETTERS[answer]}. {words[answer]}",
        voice=rng.randrange(voices),
        label=dict(matched=matched, choices=words, answer=answer,
                   sound_from=(row if matched else donor)["clip"]),
    )


def plan(train_rows, test_rows, *, avqa, match, video_dropout=0.15, scene_mute=0.15, voices=4,
         seed=1337, available=None, earlier=None):
    """Return the episodes. ``avqa`` and ``match`` map each split to an episode count."""
    if not 0 <= video_dropout < 1 or not 0 <= scene_mute < 1 or video_dropout + scene_mute >= 1:
        raise ValueError("Dropout rates must be nonnegative and sum to less than one")
    if voices < 1:
        raise ValueError("At least one user voice is required")
    clips = select_clips(
        train_rows, test_rows, seed=seed, available=available, earlier=earlier,
        **{split: max(avqa[split], match[split]) for split in ("train", "probe")},
    )
    rng = random.Random(f"{seed}-episodes")
    episodes = []
    for split in ("train", "probe"):
        rows = [dict(row, media=f"videos/{(available or {}).get(row['clip'], row['clip'] + '.mp4')}")
                for row in clips[split]]
        for row in rows[: avqa[split]]:
            episodes.append(avqa_episode(row, split, rng, video_dropout=video_dropout,
                                         scene_mute=scene_mute, voices=voices))
        if match[split] == 1:
            raise ValueError("Sound matching needs at least two clips in a split")
        for index, row in enumerate(rows[: match[split]]):
            # Donors come from the same split, so a swapped sound never crosses splits.
            donor = rng.choice([other for other in rows if other is not row])
            episodes.append(match_episode(row, donor, index % 2 == 0, split, rng, voices=voices))
    return episodes


def write_plan(episodes, output, settings, exist_ok=False):
    """Write the plan files. exist_ok allows a folder that already holds the media."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=exist_ok)
    if (output / "episodes.jsonl").exists():
        raise FileExistsError(f"A plan already exists in {output}")
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for row in episodes:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    speech = {}
    for row in episodes:
        speech[row["user_audio"]] = dict(path=row["user_audio"], role="user",
                                         voice=row["user_voice"], text=row["user_text"])
        speech[row["assistant_audio"]] = dict(path=row["assistant_audio"], role="assistant",
                                              voice=0, text=row["assistant_text"])
    with (output / "speech.jsonl").open("w", encoding="utf-8") as stream:
        for path in sorted(speech):
            stream.write(json.dumps(speech[path], ensure_ascii=False) + "\n")
    clips = sorted({name for row in episodes for name in (row["clip"], row["scene_audio"]) if name})
    (output / "clips.txt").write_text("\n".join(clips) + "\n", encoding="utf-8")
    training = [row for row in episodes if row["split"] == "train"]
    summary = dict(
        format="d2_omni.av_plan.v1",
        settings=settings,
        episodes=dict(Counter(f"{row['split']}/{row['source']}" for row in episodes)),
        training_without_video=sum(not row["video"] for row in training),
        training_without_scene_sound=sum(row["scene_audio"] is None for row in training),
        swapped_sound=sum(row["label"].get("matched") is False for row in episodes),
        answer_letters=dict(Counter(row["assistant_text"][0] for row in episodes)),
        sentences_to_synthesize=len(speech),
        clips=len(clips),
    )
    (output / "plan.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Folder with the official train_qa.json and val_qa.json")
    parser.add_argument("--output", type=Path, required=True, help="New folder for the plan")
    parser.add_argument("--available", type=Path,
                        help="Mirror listing from 'scripts.av_dataset.download list'; "
                             "only these clips are planned")
    parser.add_argument("--videos", type=Path,
                        help="Folder of downloaded clips; only these are planned when given")
    parser.add_argument("--earlier-release", type=Path,
                        help="Earlier prepared release (with train.jsonl and probe.jsonl) to respect")
    parser.add_argument("--avqa-train", type=int, default=3000)
    parser.add_argument("--avqa-probe", type=int, default=128)
    parser.add_argument("--match-train", type=int, default=3000)
    parser.add_argument("--match-probe", type=int, default=200)
    parser.add_argument("--video-dropout", type=float, default=0.15)
    parser.add_argument("--scene-mute", type=float, default=0.15)
    parser.add_argument("--user-voices", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    files = {name: args.annotations / f"{name}_qa.json" for name in ("train", "val")}
    train_rows = json.loads(files["train"].read_text(encoding="utf-8"))
    test_rows = json.loads(files["val"].read_text(encoding="utf-8"))
    if args.available and args.videos:
        raise ValueError("Give --available or --videos, not both")
    available = None
    if args.available:
        names = [Path(item["path"]).name for item in json.loads(args.available.read_text())["files"]]
        available = {clip_key(name): name for name in sorted(names)}
    elif args.videos:
        available = {clip_key(path.name): path.name for path in sorted(args.videos.glob("*.mp4"))}
    episodes = plan(
        train_rows, test_rows,
        avqa=dict(train=args.avqa_train, probe=args.avqa_probe),
        match=dict(train=args.match_train, probe=args.match_probe),
        video_dropout=args.video_dropout, scene_mute=args.scene_mute, voices=args.user_voices,
        seed=args.seed, available=available,
        earlier=release_sources(args.earlier_release) if args.earlier_release else None,
    )
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    settings["annotation_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()
    }
    print(json.dumps(write_plan(episodes, args.output, settings), indent=2))


if __name__ == "__main__":
    main()

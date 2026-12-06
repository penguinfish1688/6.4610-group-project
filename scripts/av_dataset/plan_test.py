"""Plan a held-out evaluation set from the official AVQA test questions.

Every official test question whose clip is available becomes one ``avqa_test`` episode, with
its four options in the official order. Each clip also becomes one ``match_test`` episode: it
plays with its own sound or another test clip's sound, and the question asks whether sound
and video belong together.

Source videos that a training run used are left out, so no model has seen them. All episodes
have the split ``test``, which the trainer refuses to load. This step is pure Python and
writes the same files as ``scripts.av_dataset.plan``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from scripts.av_dataset.plan import (
    LETTERS, clean, clip_key, episode, match_episode, release_sources, source_video,
    spoken_question, write_plan,
)


def trained_sources(release=None, plans=()):
    """Source videos in the training split of an earlier release or of planned episodes."""
    used = set(release_sources(release)["train"]) if release else set()
    for path in plans:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["split"] == "train":
                    used.update(row["groups"])
    return used


def plan_test(test_rows, *, available, excluded=(), voices=4, seed=1337):
    """Return the test episodes: one per usable question, then one sound-matching per clip."""
    excluded = set(excluded)
    rows = []
    for row in sorted(test_rows, key=lambda row: row["id"]):
        clip = clip_key(row["video_name"])
        if clip not in available or source_video(clip) in excluded:
            continue
        if len(row["multi_choice"]) != 4 or not 0 <= row["answer"] < 4:
            continue
        rows.append(dict(row, clip=clip, media=f"videos/{available[clip]}"))
    rng = random.Random(f"{seed}-test")
    episodes = []
    for row in rows:
        choices = [clean(option) for option in row["multi_choice"]]
        episodes.append(episode(
            f"avqatest-{row['id']}", "avqa_test", "test", row,
            video=True, scene_audio=row["media"], groups=[source_video(row["clip"])],
            user_text=spoken_question(row["question_text"], choices),
            assistant_text=f"{LETTERS[row['answer']]}. {choices[row['answer']]}",
            voice=rng.randrange(voices),
            label=dict(qa_id=row["id"], choices=choices, answer=row["answer"],
                       option_order=[0, 1, 2, 3], question_type=row.get("question_type")),
        ))
    clips = list({row["clip"]: row for row in rows}.values())
    if len({source_video(row["clip"]) for row in clips}) < 2:
        return episodes
    for index, row in enumerate(clips):
        # The swapped sound comes from a different source video.
        donor = rng.choice(clips)
        while source_video(donor["clip"]) == source_video(row["clip"]):
            donor = rng.choice(clips)
        match = match_episode(row, donor, index % 2 == 0, "test", rng, voices=voices)
        episodes.append(dict(match, id=f"matchtest-{row['clip']}", source="match_test"))
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Folder with the official val_qa.json (the AVQA test questions)")
    parser.add_argument("--available", type=Path, required=True,
                        help="Mirror listing from 'scripts.av_dataset.download list'")
    parser.add_argument("--output", type=Path, required=True, help="New folder for the plan")
    parser.add_argument("--trained-release", type=Path,
                        help="Earlier prepared release whose training videos are left out")
    parser.add_argument("--trained-plans", type=Path, nargs="*", default=[],
                        help="episodes.jsonl files whose training videos are left out")
    parser.add_argument("--user-voices", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    questions = args.annotations / "val_qa.json"
    names = [Path(item["path"]).name for item in json.loads(args.available.read_text())["files"]]
    excluded = trained_sources(args.trained_release, args.trained_plans)
    episodes = plan_test(
        json.loads(questions.read_text(encoding="utf-8")),
        available={clip_key(name): name for name in sorted(names)},
        excluded=excluded, voices=args.user_voices, seed=args.seed,
    )
    settings = {key: [str(item) for item in value] if isinstance(value, list)
                else str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    settings["annotation_sha256"] = hashlib.sha256(questions.read_bytes()).hexdigest()
    settings["training_videos_left_out"] = len(excluded)
    print(json.dumps(write_plan(episodes, args.output, settings), indent=2))


if __name__ == "__main__":
    main()

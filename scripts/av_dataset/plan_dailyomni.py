"""Plan a held-out evaluation set from the Daily-Omni benchmark (liarliar/Daily-Omni).

Every Daily-Omni question whose clip is available becomes one ``dailyomni`` episode: the
30- or 60-second clip plays with its own sound, then the question and its four options are
spoken in the official order, with the same spoken frame as the AVQA episodes. The answer
is the official letter. No D2-Omni run trained on Daily-Omni, and all episodes have the
split ``test``, which the trainer refuses to load. Writes the same files as
``scripts.av_dataset.plan``.

    python -m scripts.av_dataset.plan_dailyomni --questions qa.json \
        --videos data/raw/dailyomni/videos --output data/raw/dailyomni
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from scripts.av_dataset.plan import LETTERS, clean, episode, spoken_question, write_plan


def speakable(option):
    """An option without its letter prefix, with arrows read as 'then'."""
    option = re.sub(r"^\s*[A-D]\s*[.)]\s*", "", str(option))
    option = re.sub(r"\s*(→|->)\s*", " then ", option)
    return clean(option)


def plan_dailyomni(rows, *, available, voices=4, seed=1337):
    rng = random.Random(f"{seed}-dailyomni")
    episodes = []
    for index, row in enumerate(rows):
        media = available.get(row["video_id"])
        answer = str(row["Answer"]).strip()[:1]
        if media is None or len(row["Choice"]) != 4 or answer not in LETTERS:
            continue
        choices = [speakable(option) for option in row["Choice"]]
        correct = LETTERS.index(answer)
        episodes.append(episode(
            f"dailyomni-{index:04d}", "dailyomni", "test", dict(media=media),
            video=True, scene_audio=media, groups=[row["video_id"]],
            user_text=spoken_question(row["Question"], choices),
            assistant_text=f"{answer}. {choices[correct]}",
            voice=rng.randrange(voices),
            label=dict(qa_index=index, choices=choices, answer=correct,
                       question_type=row["Type"], duration=row["video_duration"],
                       video_id=row["video_id"]),
        ))
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, required=True, help="Daily-Omni qa.json")
    parser.add_argument("--videos", type=Path, required=True,
                        help="Folder inside --output with one <video_id>.mp4 per clip")
    parser.add_argument("--output", type=Path, required=True, help="New folder for the plan")
    parser.add_argument("--user-voices", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    folder = args.videos.resolve().relative_to(args.output.resolve())
    available = {path.stem: f"{folder.as_posix()}/{path.name}"
                 for path in sorted(args.videos.glob("*.mp4"))}
    rows = json.loads(args.questions.read_text(encoding="utf-8"))
    episodes = plan_dailyomni(rows, available=available, voices=args.user_voices,
                              seed=args.seed)
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    settings["questions_sha256"] = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    settings["questions_without_clip"] = len(rows) - len(episodes)
    # write_plan creates the output folder; the videos folder must already be inside it.
    print(json.dumps(write_plan(episodes, args.output, settings, exist_ok=True), indent=2))


if __name__ == "__main__":
    main()

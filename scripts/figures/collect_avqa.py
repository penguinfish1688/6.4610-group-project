"""Collect per-question test results (AVQA or Daily-Omni) into two small files for the figures.

Run on ORCD from the evaluation worktree:
    python scripts/figures/collect_avqa.py --runs runs --episodes data/raw/avqa-test/episodes.jsonl \
        --output docs/figures/data
    python scripts/figures/collect_avqa.py --benchmark dailyomni --runs runs \
        --episodes data/raw/dailyomni/episodes.jsonl --output docs/figures/data
Writes <name>_answers.csv.gz (one row per model, question and condition) and
<name>_questions.jsonl.gz (question text, options, answer, type, clip and the length of the
spoken question).
"""

import argparse
import csv
import glob
import gzip
import json
from pathlib import Path

import soundfile

BENCHMARKS = {
    "avqa": dict(
        name="avqa_test", source="avqa_test",
        runs={"D2": "test-based2-avqa", "v1": "test-step9000-avqa", "v2": "test-mixv2-avqa"},
    ),
    "dailyomni": dict(
        name="dailyomni", source="dailyomni",
        runs={"D2": "dailyomni-based2", "v1": "dailyomni-step9000", "v2": "dailyomni-mixv2"},
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="avqa")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = BENCHMARKS[args.benchmark]
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output / f"{benchmark['name']}_answers.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "id", "condition", "reference", "choice", "score_A", "score_B",
                         "score_C", "score_D", "responds_early_at", "ticks"])
        for model, run in benchmark["runs"].items():
            rows = {}
            for path in sorted(glob.glob(str(args.runs / run / "answers*.jsonl"))):
                for row in map(json.loads, open(path)):
                    rows[row["id"], row["condition"]] = row
            for (_, _), row in sorted(rows.items()):
                writer.writerow([model, row["id"], row["condition"], row["reference"], row["choice"],
                                 *(row["scores"][letter] for letter in "ABCD"),
                                 row["responds_early_at"], row["ticks"]])
    with gzip.open(args.output / f"{benchmark['name']}_questions.jsonl.gz", "wt") as stream:
        for line in open(args.episodes):
            row = json.loads(line)
            if row["source"] != benchmark["source"]:
                continue
            seconds = soundfile.info(str(args.episodes.parent / row["user_audio"])).duration
            question = row["user_text"].split("Listen to the preceding audio. ", 1)[-1]
            question = question.split(" Choices:", 1)[0]
            label = row["label"]
            stream.write(json.dumps(dict(
                id=row["id"], question=question, choices=label["choices"],
                answer="ABCD"[label["answer"]], question_type=label["question_type"],
                clip=row["clip"], user_audio=row["user_audio"],
                video_id=label.get("video_id"), clip_seconds=label.get("duration"),
                question_seconds=round(seconds, 3))) + "\n")


if __name__ == "__main__":
    main()

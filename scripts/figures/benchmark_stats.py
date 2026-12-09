"""Print the accuracy tables and paired tests for one benchmark as Markdown.

    PYTHONPATH=. python scripts/figures/benchmark_stats.py avqa_test
    PYTHONPATH=. python scripts/figures/benchmark_stats.py dailyomni

Reads the files scripts/figures/collect_avqa.py writes to docs/figures/data. Accuracy is the
share of questions whose highest-scoring letter is the right one; intervals are 95% Wilson
intervals and p-values are exact McNemar tests on the same questions.
"""

from __future__ import annotations

from collections import defaultdict
import math
import sys

from scripts.figures.make_figures import CONDITION_ROWS, load_answers, wilson

MODELS = ("D2", "v1", "v2")
LABEL = dict(CONDITION_ROWS)


def mcnemar(only_first, only_second):
    """Exact two-sided p-value that two conditions are equally accurate on the same questions."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1)) / 2**total
    return min(1.0, 2 * tail)


def right(row):
    return row["choice"] == row["reference"]


def cell(rows):
    hits = sum(map(right, rows))
    low, high = wilson(hits, len(rows))
    return f"{100 * hits / len(rows):.1f} ({100 * low:.1f}–{100 * high:.1f})"


def paired(first, second):
    """Questions only the first gets right, only the second gets right, and the p-value."""
    shared = first.keys() & second.keys()
    only_first = sum(right(first[i]) and not right(second[i]) for i in shared)
    only_second = sum(right(second[i]) and not right(first[i]) for i in shared)
    return only_first, only_second, mcnemar(only_first, only_second)


def early_share(rows):
    early = sum(row["responds_early_at"] not in ("", None)
                and int(row["ticks"]) - 2 - int(row["responds_early_at"]) > 5 for row in rows)
    return early, len(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    benchmark = sys.argv[1] if len(sys.argv) > 1 else "avqa_test"
    answers, questions = load_answers(benchmark)
    conditions = [c for c, _ in CONDITION_ROWS if any((m, c) in answers for m in MODELS)]
    print(f"## {benchmark}: {len(questions)} questions\n")
    print("| Input | " + " | ".join(MODELS) + " |")
    print("|---|" + "---:|" * len(MODELS))
    for condition in conditions:
        cells = [cell(list(answers[m, condition].values())) if (m, condition) in answers else "–"
                 for m in MODELS]
        print(f"| {LABEL[condition]} | " + " | ".join(cells) + " |")

    print("\n### Paired tests (only first right / only second right, exact McNemar p)\n")
    pairs = [(("v2", "correct"), ("v2", "padding")),
             (("v2", "correct"), ("v2", "scene_audio_muted")),
             (("v2", "padding"), ("v2", "neither")),
             (("v2", "scene_audio_muted"), ("v2", "neither"))]
    pairs += [(("v2", c), ("v1", c)) for c in conditions]
    pairs += [(("v2", c), ("D2", c)) for c in ("padding", "neither")]
    pairs += [(("v2", "correct"), ("D2", "padding"))]
    for first, second in pairs:
        if first in answers and second in answers:
            a, b, p = paired(answers[first], answers[second])
            print(f"- {first[0]} {LABEL[first[1]]} vs {second[0]} {LABEL[second[1]]}: "
                  f"{a} / {b}, p = {p:.2g}")

    print("\n### By question type (v2)\n")
    types = defaultdict(list)
    for i, row in questions.items():
        types[row["question_type"]].append(i)
    v2 = [c for c in conditions if ("v2", c) in answers]
    print("| Type | n | " + " | ".join(LABEL[c] for c in v2) + " | D2 audio only |")
    print("|---|---:|" + "---:|" * (len(v2) + 1))
    for kind, ids in sorted(types.items(), key=lambda item: -len(item[1])):
        cells = [cell([answers["v2", c][i] for i in ids if i in answers["v2", c]]) for c in v2]
        d2 = (cell([answers["D2", "padding"][i] for i in ids if i in answers["D2", "padding"]])
              if ("D2", "padding") in answers else "–")
        print(f"| {kind} | {len(ids)} | " + " | ".join(cells) + f" | {d2} |")

    print("\n### Would answer before the question ends\n")
    for model, condition in (("D2", "padding"), ("v1", "correct"), ("v2", "correct")):
        if (model, condition) in answers:
            early, total = early_share(answers[model, condition].values())
            print(f"- {model} {LABEL[condition]}: {early} of {total} ({100 * early / total:.1f}%)")


if __name__ == "__main__":
    main()

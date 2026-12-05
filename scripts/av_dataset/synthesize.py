"""Synthesize a plan's spoken questions and answers with Kokoro.

Reads ``speech.jsonl`` from the plan and writes each sentence to its ``path`` as 24-kHz mono
audio. Finished files are skipped, so the same command resumes an interrupted run.

Run this in its own Python environment (``pip install kokoro soundfile``): Kokoro installs a
different PyTorch version from the one the D2 model is pinned to. This file imports nothing
from the model code for that reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000  # Kokoro's output rate, and the rate the tensor builder works in.


def voice_for(row, assistant_voice, user_voices):
    if row["role"] == "assistant":
        return assistant_voice
    if row["voice"] >= len(user_voices):
        raise ValueError(
            f"The plan uses user voice {row['voice']}; give at least {row['voice'] + 1} --user-voices"
        )
    return user_voices[row["voice"]]


def synthesize(rows, root, speak, assistant_voice, user_voices):
    """Write each missing sentence. ``speak(text, voice)`` returns mono samples in [-1, 1]."""
    result = dict(written=0, reused=0, seconds=0.0)
    for row in rows:
        path = Path(root) / row["path"]
        if path.is_file() and path.stat().st_size > 44:  # Larger than an empty WAV header.
            result["reused"] += 1
            continue
        samples = np.asarray(speak(row["text"], voice_for(row, assistant_voice, user_voices)),
                             dtype=np.float32)
        if samples.ndim != 1 or len(samples) < SAMPLE_RATE // 10 or not np.isfinite(samples).all():
            raise ValueError(f"Unusable speech for: {row['text']!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial")
        sf.write(temporary, np.clip(samples, -1.0, 1.0), SAMPLE_RATE, format="WAV",
                 subtype="PCM_16")
        temporary.replace(path)
        result["written"] += 1
        result["seconds"] += len(samples) / SAMPLE_RATE
        if result["written"] % 200 == 0:
            print(f"Synthesized {result['written'] + result['reused']}/{len(rows)}", flush=True)
    return result


def kokoro_speaker(device, speed):
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)

    def speak(text, voice):
        # Long sentences come back in several parts; join them in order.
        parts = [np.asarray(part.audio) for part in pipeline(text, voice=voice, speed=speed)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    return speak


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--speech", type=Path, required=True, help="speech.jsonl from the plan")
    parser.add_argument("--output", type=Path,
                        help="Media folder; default: the folder holding speech.jsonl")
    parser.add_argument("--assistant-voice", required=True,
                        help="Kokoro voice for every answer, e.g. af_heart")
    parser.add_argument("--user-voices", nargs="+", required=True,
                        help="Kokoro voices for questions, at least as many as the plan's --user-voices")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--device", default=None, help="cuda or cpu; default: Kokoro chooses")
    parser.add_argument("--limit", type=int, help="Only the first N sentences, for a quick check")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"),
                        help="Only every COUNT-th sentence, starting at INDEX, so several "
                             "jobs can share the work")
    parser.add_argument("--warm-up", action="store_true",
                        help="Only one sentence per voice, to download the model and every voice")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.speech.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if args.shard:
        rows = rows[args.shard[0] :: args.shard[1]]
    if args.warm_up:
        first = {}
        for row in rows:
            first.setdefault((row["role"], row["voice"]), row)
        rows = list(first.values())
    result = synthesize(
        rows[: args.limit], args.output or args.speech.parent,
        kokoro_speaker(args.device, args.speed), args.assistant_voice, args.user_voices,
    )
    result["seconds"] = round(result["seconds"], 1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Full-Duplex-Bench v1.0 with D2-Omni: generate responses and score turn-over and latency.

Generation feeds each benchmark input to the model with the fixed placeholder image that
every InstructS2S training conversation carries, and the conversation system prompt that
original D2 uses. Original D2 (`--model base-d2`) has no visual lane and ignores the image.
Output folders follow the official layout (`<task>/<id>/output.wav` plus the task's
annotation files), so the official transcription and evaluation scripts run on them.

    python -m scripts.evaluation.fdb generate --data fdb/v1.0 --bundle weight/mix-v2-step3000 \
        --output runs/fdb-mixv2 [--model base-d2] [--shard 0 8]
    python -m scripts.evaluation.fdb score --output runs/fdb-mixv2

`score` follows the official evaluation rules for turn-over rate and latency. It skips the
GPT relevance rating for interruptions, which needs an OpenAI key. Latency is the official
acoustic delay; the D2 paper adds the 80 ms interval to it.
"""

import argparse
import json
from pathlib import Path
import shutil

TASKS = ("synthetic_user_interruption", "synthetic_pause_handling", "icc_backchannel",
         "candor_turn_taking", "candor_pause_handling")
ANNOTATIONS = ("interrupt.json", "pause.json", "turn_taking.json", "transcription.json")
# Official thresholds: a response shorter than 1 s with at most 3 words is not a turn.
TURN_SECONDS = 1
TURN_WORDS = 3


def samples(data, tasks):
    rows = []
    for task in tasks:
        paths = sorted((data / task).glob("*/input.wav"), key=lambda p: int(p.parent.name))
        rows += [dict(task=task, id=path.parent.name, path=path) for path in paths]
    if not rows:
        raise ValueError(f"No benchmark inputs under {data}")
    return rows


def read_audio(path):
    """Mono 16 kHz float audio, resampled and rounded the way D2's benchmark runner does."""
    import soundfile as sf
    import torch

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.mean(axis=1).copy())
    if rate != 16000:
        wave = torch.nn.functional.interpolate(
            wave[None, None], size=max(1, round(len(wave) * 16000 / rate)),
            mode="linear", align_corners=False,
        ).flatten()
    return torch.round(wave.clamp(-1, 1) * 32767) / 32768


def placeholder_video(episode, frames):
    """The fixed placeholder image that every InstructS2S training conversation carries."""
    import torch
    from model.vision_stream import align_visual_features

    payload = torch.load(episode, mmap=True, weights_only=False)
    if payload["task"] != "conversation":
        raise ValueError(f"Not a conversation episode: {episode}")
    bank = payload["vision_bank"]
    return align_visual_features(bank["features"], bank["deepstack"], frames,
                                 repeat=bank["repeat"])


def generate(args):
    import torch
    import torch.nn.functional as F
    from d2.prompts import task_system_prompt_token_ids
    from scripts.infer_omni import run as infer

    import soundfile as sf

    rows = samples(args.data, args.tasks)
    # Longest first, so each shard captures CUDA graphs once.
    rows.sort(key=lambda row: -sf.info(row["path"]).duration)
    index, count = args.shard
    rows = rows[index::count]

    def load_cases(_config, processor):
        prompt = task_system_prompt_token_ids(processor.tokenizer)["conversation"]
        cases = []
        for row in rows:
            folder = args.output / row["task"] / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            for name in ANNOTATIONS:
                if (row["path"].parent / name).is_file():
                    shutil.copyfile(row["path"].parent / name, folder / name)
            audio = read_audio(row["path"])
            audio = F.pad(audio, (0, -audio.numel() % 1280))
            frames = audio.numel() // 1280
            cases.append(dict(
                name=f"{row['task']}/{row['id']}", path=str(row["path"]), task="conversation",
                audio=audio, visual=placeholder_video(args.placeholder_episode, frames),
                input_frames=frames,
                prompt_ids=prompt,
                prompt=processor.tokenizer.decode(prompt, skip_special_tokens=False),
                reference="", video_path=None, annotation=None,
                reference_response_seconds=None,
                evaluation=dict(benchmark="fdb-v1.0", task=row["task"], id=row["id"]),
            ))
        return cases

    with torch.no_grad():
        infer(args, case_loader=load_cases, resume=True)


def takes_turn(chunks):
    """Official rule from eval_pause_handling.py and eval_user_interruption.py."""
    if not chunks:
        return False
    end = chunks[-1]["timestamp"][-1]
    if end is None:
        end = chunks[-1]["timestamp"][0]
    return end - chunks[0]["timestamp"][0] >= TURN_SECONDS or len(chunks) > TURN_WORDS


def audible_seconds(path, start=0.0, frame=0.02, threshold_dbfs=-45):
    """Seconds of output above -45 dBFS after `start`, in 20-ms frames."""
    import numpy as np
    import soundfile as sf

    wave, rate = sf.read(path)
    wave = wave[int(start * rate):]
    size = int(rate * frame)
    frames = wave[: len(wave) // size * size].reshape(-1, size)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    return float((level > threshold_dbfs).sum() * frame)


def wilson(successes, total, z=1.959964):
    centre = (successes + z * z / 2) / (total + z * z)
    half = z * ((successes * (total - successes) / total + z * z / 4) ** 0.5) / (total + z * z)
    return [centre - half, centre + half]


def bootstrap_mean(values, draws=10000, seed=1337):
    import random

    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return [means[int(0.025 * draws)], means[int(0.975 * draws) - 1]]


def score(args):
    report, samples = {}, []
    # Backchannel and turn-taking use other rules: run the official evaluate.py for those.
    for task in ("synthetic_user_interruption", "synthetic_pause_handling",
                 "candor_pause_handling"):
        folders = sorted(path.parent for path in (args.output / task).glob("*/output.json"))
        if not folders:
            continue
        turns, latencies, unheard = [], [], 0
        for folder in folders:
            chunks = json.loads((folder / "output.json").read_text())["chunks"]
            turn = takes_turn(chunks)
            turns.append(turn)
            start, latency = 0.0, None
            if task == "synthetic_user_interruption":
                start = json.loads((folder / "interrupt.json").read_text())[0]["timestamp"][1]
                if turn:
                    latency = max(0.0, chunks[0]["timestamp"][0] - start)
                    latencies.append(latency)
            # Speech the ASR model may have missed: audible output but no words.
            missed = not chunks and audible_seconds(folder / "output.wav", start) >= 0.5
            unheard += missed
            samples.append(dict(task=task, id=folder.name, takes_turn=turn, latency=latency,
                                audible_without_words=missed,
                                text=" ".join(chunk["text"] for chunk in chunks)))
        entry = dict(samples=len(folders), turn_over_rate=sum(turns) / len(turns),
                     turn_over_rate_interval_95=wilson(sum(turns), len(turns)),
                     audible_without_words=unheard)
        if latencies:
            mean = sum(latencies) / len(latencies)
            entry.update(latency_seconds=mean, latency_interval_95=bootstrap_mean(latencies),
                         latency_with_interval_seconds=mean + 0.08,
                         latency_samples=len(latencies))
        report[task] = entry
    (args.output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    # Per-clip results, for paired comparisons between models on the same clips.
    with (args.output / "scores-per-clip.jsonl").open("w") as stream:
        for row in samples:
            stream.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--data", type=Path, required=True, help="Folder with the v1.0 task folders")
    gen.add_argument("--bundle", type=Path, required=True)
    gen.add_argument("--model", choices=("finetuned", "base-d2"), default="finetuned")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS[:3]))
    gen.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    gen.add_argument("--placeholder-episode", type=Path, default=Path(
        "data/processed/step9000-release/prepared/instructs2s-probe-000000.pt"),
                     help="InstructS2S episode whose placeholder image is used as the video")
    gen.add_argument("--cuda-graphs", action="store_true")
    gen.add_argument("--graph-audio-startup", action="store_true")
    gen.add_argument("--audio-graphs", action="store_true")
    gen.add_argument("--cache-experts", action="store_true")
    gen.add_argument("--expert-cache-gib", type=float)
    gen.set_defaults(routed_experts=False)
    sco = commands.add_parser("score")
    sco.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args) if args.command == "generate" else score(args)


if __name__ == "__main__":
    main()

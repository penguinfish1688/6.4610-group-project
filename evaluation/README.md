# Evaluation workstream

## Completed development evaluation

All five conditions completed on the same 128 AVQA development cases (640
rollouts). See the [results and paired analysis](results/probe128-2026-11-07/README.md).

| Model / condition | Correct | Accuracy |
| --- | ---: | ---: |
| Original audio-only D2 | 99/128 | 77.34% |
| Fine-tuned, correct audiovisual input | 100/128 | 78.12% |
| Fine-tuned, visual padding | 87/128 | 67.97% |
| Fine-tuned, mismatched video | 70/128 | 54.69% |
| Fine-tuned, scene audio muted (spoken question retained) | 106/128 | 82.81% |

The visual ablations support reliance on video. The one-answer improvement over
original D2 does not establish better overall performance. The scene-muted gain
is exploratory and inconclusive. These are generated-text choice scores on
development data, not official test scores or speech-completion measurements.

## Runner and remaining evaluation

The [paired AVQA runner](RUNNER.md) now supports correct, padded, and mismatched
video using the released bundle or an external prepared manifest, with scoring,
per-case outputs, resumable runs, and an ORCD batch script. Start with the two
bundled AVQA cases to debug the procedure; these are not a benchmark.

The runner also accepts the released prepared AVQA probe tensors and original
D2 baseline; see [STEP9000.md](STEP9000.md) and the
[scene-audio ablation protocol](SCENE_AUDIO_ABLATION.md).

For additional experiments, record the exact dataset
variant/version, video-level split, prompt, answer normalization, metric, and
checkpoint revision. Do not train on test videos, including during Stage I.

Measure:

- **Audiovisual QA:** AVQA accuracy and modality ablations (audio-only,
  vision-only, audiovisual, mismatched/removed video).
- **Speech retention:** audio-only QA and existing D2 benchmark comparisons.
- **Full-duplex behavior:** turn-taking, interruptions, overlap, and silence.
- **Latency:** preprocessing/encoder compute, time to first text/audio, turn-end
  and interruption latency, real-time factor, memory, and p50/p95 distributions.
- **Optional video understanding:** Video-MME if time permits.

Use original Qwen3-Omni and MiniCPM-o 4.5 as proposed baselines when hardware,
modalities, prompts, and protocols are comparable. Keep an original D2 baseline
for audio retention. Record frame rate, resolution, visual tokens per second,
context length, warmup, hardware, and software versions with every latency result.

D2's existing benchmark documentation is under `model/backbone/benchmarks/`.
Initialize its pinned benchmark submodules from the repository root when needed.
Official-test evaluation, broader speech/full-duplex checks, and a live
end-to-end latency runner remain outstanding.

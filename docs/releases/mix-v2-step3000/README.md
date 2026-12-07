# Mix-v2 frozen-Talker training results

The run requested in [PR #2](https://github.com/penguinfish1688/6.4610-group-project/pull/2) completed all 3,000 optimizer updates on December 4, 2026. It started from the original 80-ms D2 checkpoint in `base_1030/base_d2`. The step-9,000 release supplied the base bundle and the InstructS2S data. [Step-3,000 checkpoint](https://huggingface.co/penguinfish1688/D2-Omni-mix-v2-step3000/tree/db57dabeab82893540dd7fda24051be58de9715a)

## Fixed development probes

At each probe, the trainer evaluated the first two 90-second chunks of each of the 12 held-out conversations. The aggregate losses pool the underlying loss numerators and denominators across sources.

| Development source | Train conversations | Dev conversations | Text loss, start → final | Codec loss, start → final |
|---|---:|---:|---:|---:|
| instructs2s_dynamic | 63 | 4 | 1.77809 → 0.34872 | 0.77983 → 0.78021 |
| avqa_shuffled | 117 | 4 | 1.93467 → 0.00715 | 0.08019 → 0.08015 |
| av_match | 108 | 4 | 1.81356 → 0.00015 | 0.06059 → 0.06059 |
| **All sources** | 288 | 12 | 1.82882 → 0.16406 | 0.30668 → 0.30679 |

## AVQA development accuracy

With original audio and video, mix-v2 answered **119/128** correctly. This is above the previous best of 106/128, above its muted-scene score, and above its no-video score.

| Condition | Mix-v2 correct | Mix-v2 accuracy | Step 9,000 correct |
| --- | ---: | ---: | ---: |
| Original audio and video | 119/128 | 92.97% | 100/128 |
| Muted scene audio | 114/128 | 89.06% | 106/128 |
| No video | 103/128 | 80.47% | 87/128 |
| Mismatched video | 95/128 | 74.22% | 70/128 |

All four conditions use the same 128 development clips. Accuracy scores the generated text choice against the reference. The muted-scene condition preserves the spoken question. [Per-clip predictions](avqa128-cases.csv) · [Step-9,000 evaluation](../../../evaluation/results/probe128-2026-11-07/README.md)

Streaming on one H100 took 4.19 hours for 5.64 hours of clip timelines (RTF 0.743). This excludes model loading, graph capture and report writing. The evaluator used D2’s four-token audiovisual CUDA graph, cached BF16 experts and graphed audio. For reproduction, apply the [runtime patch](h100-avqa-graphs.patch) to commit `a5c2984` with `git apply`, then add `--cache-experts --cuda-graphs --graph-audio-startup` to the evaluation command below. The step-9,000 scores above were recorded with the earlier evaluator. The input conditions and choice-scoring rule are shared across both runs.

## Run details

- One NVIDIA H100 80 GB on MIT ORCD, job `31622681`. Elapsed time was 7 h 42 min, including validation, checkpoint writes and export.
- Seed 1337, 90-second chunks with 90 seconds of detached memory. The source order was one InstructS2S cohort, two shuffled AVQA cohorts and two sound–video matching cohorts. The 225 new audiovisual training conversations came from the [pinned mix-v2 dataset](https://huggingface.co/datasets/azduncan/D2-Omni-mix-v2-training-data/tree/5ac54dd0eb1f966951e111316343500949d86bad). The 63 InstructS2S training conversations came from the [pinned step-9,000 dataset](https://huggingface.co/datasets/penguinfish1688/D2-Omni-step9000-training-data/tree/ff02ecd58bb2eea1e494832c8112dc0315ca20ae).
- The single-H100 adaptation accumulated four conversations per optimizer update. Updates 1–36 used microbatch one. Updates 37–3,000 used microbatch two and took a median of 8.90 seconds per update, excluding probes and saves.
- Text loss drove the updates. The trainer logged codec loss on the frozen speech path. The final verification checked all 464 Talker tensors against initialization and matched every exported tensor to the step-3,000 training checkpoint.

[Full training log in this repository](metrics-rank0.jsonl.gz) · [Uncompressed JSONL on Hugging Face](https://huggingface.co/penguinfish1688/D2-Omni-mix-v2-step3000/resolve/db57dabeab82893540dd7fda24051be58de9715a/metrics-rank0.jsonl)

## Use the released weights

From the repository root, assemble the bundle in a separate directory.

```bash
bundle=weight/mix-v2-step3000
hf download penguinfish1688/D2-Omni-base_1030-experimental \
  --revision 4b05d5d23bc53e070c6a1b0c15a5a8a7ceaffc08 \
  --include 'base_model/*' 'base_d2/*' 'vision_encoder/*' inference-config.json \
  --local-dir "$bundle"
hf download penguinfish1688/D2-Omni-mix-v2-step3000 \
  finetuned/model.safetensors finetuned/latest.json --revision db57dabeab82893540dd7fda24051be58de9715a \
  --local-dir "$bundle"
```

To run the 128-clip comparison using the project's GPU environment, download the original development probes and pass the new bundle to the evaluator.

```bash
python -m scripts.evaluation.download_data
python -m scripts.evaluation --bundle "$bundle" \
  --prepared-dataset data/processed/step9000-release \
  --conditions correct scene_audio_muted padding mismatched \
  --output runs/mix-v2-step3000-avqa128
```

| File | SHA-256 |
|---|---|
| `finetuned/model.safetensors` | `7f43bf3c193a117d042b75513f09f573d4c22fe403c2a1cf0c98727b7a224718` |
| `metrics-rank0.jsonl` (uncompressed) | `95011e6edc81f4634c59b5a8bb516311cceade6c92557d9ac3f82607f905f2bf` |

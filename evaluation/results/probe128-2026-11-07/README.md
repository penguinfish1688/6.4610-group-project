# AVQA development evaluation: 128 cases

All five runs completed on the same 128 cases (640 rollouts), with no invalid answers. Manifest/config/checkpoint-manifest hashes, split inventories, seed and runtime versions match. Scores were independently recomputed from saved generated text.

| Model | Inputs | Correct | Accuracy | Generation time | RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| Original D2 | Scene audio + spoken question; no video | 99/128 | 77.34% | 3.73 h | 2.65 |
| Fine-tuned D2-Omni | Correct video + scene audio + spoken question | 100/128 | 78.12% | 4.05 h | 2.88 |
| Fine-tuned D2-Omni | Scene audio + spoken question; visual padding | 87/128 | 67.97% | 4.09 h | 2.90 |
| Fine-tuned D2-Omni | Mismatched video + scene audio + spoken question | 70/128 | 54.69% | 4.20 h | 2.98 |
| Fine-tuned D2-Omni | Correct video + spoken question; scene mel muted | 106/128 | 82.81% | 4.10 h | 2.91 |

## Paired comparisons against correct audiovisual input

| Other condition | Correct-video-only wins | Other-only wins | Correct-video advantage | Exact paired p (unadjusted) |
| --- | ---: | ---: | ---: | ---: |
| probe128-base-d2-v1 | 13 | 12 | +0.78 pp | 1 |
| probe128-padding-v1 | 18 | 5 | +10.16 pp | 0.01062 |
| probe128-mismatched-v1 | 36 | 6 | +23.44 pp | 2.829e-06 |
| probe128-scene-muted-v1 | 3 | 9 | -4.69 pp | 0.146 |

## Interpretation

- Correct video improves fine-tuned accuracy by 10.16 percentage points over padding and 23.44 points over mismatched video. These paired ablations support reliance on visual input.
- Fine-tuned audiovisual accuracy is only 0.78 points above original D2 (one additional correct case; 13 wins versus 12 losses). This does not establish an improvement over the original model.
- Muting scene mel improves accuracy by 4.69 points (nine wins versus three losses relative to audiovisual input). This is exploratory; the exact paired p is about 0.146, so the apparent gain is inconclusive.

## Scope and limitations

- These are development examples held out from this fine-tuning run, not the official AVQA test set. Some were previously inspected as demos. Prior exposure during original Qwen/D2 training has not been established.
- Accuracy scores generated text choices, not ASR-transcribed speech. Active speech duration does not establish spoken-answer completion.
- Scene-muted keeps the spoken question and generated self-audio. It is not a separately trained video-only model. See the [cached normalization/boundary limitations](../../SCENE_AUDIO_ABLATION.md).
- Mismatched video uses a deterministic donor and intersects valid masks; unequal durations can reduce visual coverage. Padding is an input-distribution change.
- Scene-muted used the later ablation code revision; code-hash differences are retained in summary.json. Runtime package versions, inputs, model-bundle metadata and seeds match.
- Times sum rollout processing only; they exclude model loading, queue time and live vision encoding. Hardware identity is not recorded in the supplied reports.
- Paired p-values are exact two-sided McNemar/binomial calculations, assume independent cases, and are exploratory/unadjusted for multiple comparisons.

Files: [summary.csv](summary.csv) (table), [cases.csv](cases.csv) (paired predictions),
[summary.json](summary.json) (audit, discordant case IDs and statistics).

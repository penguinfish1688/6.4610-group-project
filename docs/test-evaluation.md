# Evaluation on the official AVQA test questions

The 128 development clips give accuracy to within about ±7 points. This evaluation uses
the official AVQA test questions instead: about 2,950 clips, or about ±1.5 points.

Short version of the results: [test-results-summary.md](test-results-summary.md). The test-set
builder and the scorer named below were added in
[PR #3](https://github.com/penguinfish1688/6.4610-group-project/pull/3).

## Test set

`scripts/av_dataset/plan_test.py` plans two kinds of episode from the official test file
(`val_qa.json`) and the clips in the `juyil/AVQA-videos` mirror:

- `avqa_test`: one episode per test question, with the four options in the official order,
  the clip's video and its own sound.
- `match_test`: one episode per clip. The clip plays with its own sound or with another
  test clip's sound, and the question asks whether sound and video belong together.

Source videos that the step-9,000 run or the mix-v2 run trained on are left out (4 videos).
All episodes have the split `test`, which the trainer refuses to load. Each episode is
built into its own file, so every episode starts like a new session.

Built on ORCD at `data/processed/avqa-test`: 2,947 `avqa_test` and 2,943 `match_test`
episodes (28 GB). Nine planned episodes were skipped because their clip could not be decoded.

```bash
python -m scripts.av_dataset.plan_test --annotations data/raw/avqa/annotations \
  --available data/raw/avqa/mirror.json --output data/raw/avqa-test \
  --trained-release data/processed/step9000-release \
  --trained-plans data/raw/av-v2/episodes.jsonl
python -m scripts.av_dataset.download fetch --listing data/raw/avqa/mirror.json \
  --clips data/raw/avqa-test/clips.txt --output data/raw/avqa-test
OUT=data/raw/avqa-test BUILT=data/processed/avqa-test MIX=none \
  bash scripts/av_dataset/orcd_build_cpu.sh
```

## Scoring

Free-running generation takes about two minutes per clip and condition on one L40S, which
is too slow for thousands of clips and several conditions. `scripts/evaluation/answer_token.py`
scores an episode with one forward pass instead (about 0.7 seconds):

- The model reads the clip and the spoken question up to the tick where the answer starts.
  The sequence ends there and the assistant's own audio lane is silent, so nothing about the
  answer is given to the model.
- **Letter accuracy:** the most likely choice letter at that tick is the reference letter.
- **Early response:** the model would start to respond more than 0.4 seconds before the
  reference tick, in practice about 2 seconds into the spoken question, before the options
  (the question starts when the clip ends and takes about 15 seconds). Free-running
  generation then gives an answer before it has heard the options.
- **End-to-end accuracy:** the letter is right and the model does not respond early.

Conditions: `correct`, `padding` (video hidden), `scene_audio_muted` (the clip's sound
silenced, the spoken question kept), `neither` (both) and `mismatched` (the previous
episode's video). Results carry 95% Wilson intervals and an exact McNemar test against the
correct inputs on the same episodes.

```bash
sbatch --array=0-3 scripts/evaluation/orcd_answer_token.sbatch \
  --bundle weight/mix-v2-step3000 --dataset data/processed/avqa-test \
  --sources avqa_test --conditions correct padding scene_audio_muted neither mismatched \
  --output runs/test-mixv2-avqa
python -m scripts.evaluation.answer_token --summarize --output runs/test-mixv2-avqa
```

### Agreement with free-running generation

Both methods were run on the 128 development clips. Counts are correct answers out of 128.

| Model | Inputs | Generation | End to end | Same verdict | Letter | Early responses |
|---|---|---:|---:|---:|---:|---:|
| mix-v2 step 3,000 | correct | 119 | 116 | 125 | 118 | 2 |
| mix-v2 step 3,000 | scene sound muted | 114 | 113 | 127 | 114 | 2 |
| mix-v2 step 3,000 | video hidden | 106 | 100 | 122 | 102 | 2 |
| step 9,000 | correct | 100 | 93 | 121 | 114 | 22 |
| step 9,000 | video hidden | 87 | 81 | 118 | 102 | 25 |

- The early responses the scorer finds are the same clips where generation responded early
  (22 of 22 for step 9,000, 2 of 2 for mix-v2, correct inputs).
- End-to-end accuracy is slightly lower than generation, because an early response in
  generation is sometimes right by chance. Letter accuracy is higher, because it ignores
  early responses. Generation lies between the two.
- Original D2 responds two ticks later than the reference, and its early responses agree
  less well with generation (same letter on 116 of 128 clips). Use its letter accuracy only.

## Results

### Development clips, free-running generation (128 clips)

| Inputs | Original D2 | Step 9,000 | mix-v2 step 3,000 |
|---|---:|---:|---:|
| Correct video and sound | – | 100 | 119 |
| Scene sound muted | – | 106 | 114 |
| Video hidden | 99 | 87 | 106 |
| Mismatched video | – | 70 | 95 |

Paired on the same clips (exact McNemar test): mix-v2 against step 9,000 with correct
inputs, 20 clips right only with mix-v2 and 1 only with step 9,000 (p < 0.001). For mix-v2,
hiding the video loses 15 clips and gains 2 (p = 0.002); muting the scene sound loses 5 and
gains none (p = 0.06).

### Official test questions, step 9,000 (2,947 questions)

| Inputs | Letter accuracy | Early responses | End-to-end accuracy |
|---|---:|---:|---:|
| Correct video and sound | 88.6% (87.4 to 89.7) | 27.3% | 64.2% (62.4 to 65.9) |
| Scene sound muted | 86.2% (84.9 to 87.4) | 24.6% | 64.8% (63.1 to 66.5) |
| Video hidden | 71.7% (70.1 to 73.3) | 27.6% | 52.2% (50.3 to 54.0) |
| Both removed | 40.7% (38.9 to 42.5) | 23.8% | 30.9% (29.3 to 32.6) |
| Mismatched video | 53.3% (51.5 to 55.1) | 27.5% | 39.4% (37.7 to 41.2) |

Step 9,000 was not trained on sound matching and is at chance on `match_test` (49.9% of
2,943 episodes, the same under every condition).

### Official test questions, mix-v2 step 3,000 (2,514 of 2,947 questions so far)

| Inputs | Letter accuracy | Early responses | End-to-end accuracy |
|---|---:|---:|---:|
| Correct video and sound | 91.2% (90.1 to 92.3) | 0.0% (1 question) | 91.2% (90.0 to 92.3) |
| Scene sound muted | 88.9% (87.6 to 90.1) | 0.0% | 88.9% (87.6 to 90.1) |
| Video hidden | 76.2% (74.5 to 77.9) | 0.0% | 76.2% (74.5 to 77.9) |
| Both removed | 44.4% (42.4 to 46.3) | 0.0% | 44.4% (42.4 to 46.3) |
| Mismatched video | 63.2% (61.3 to 65.1) | 0.0% | 63.2% (61.3 to 65.1) |

The scored questions are an even sample (13 of every 16); the rest are queued. Against
correct inputs on the same questions: hiding the video loses 443 answers and gains 66,
muting the scene sound loses 93 and gains 34, and mismatched video loses 769 and gains 66
(all p < 10⁻⁶). On `match_test` (2,004 of 2,943 episodes so far) mix-v2 scores 75.5%
(73.6 to 77.3) with both inputs, 51.3% with the scene sound muted, 50.1% with the video
hidden and 49.4% with both removed.

### Official test questions, original D2 (2,947 questions, no video input)

| Inputs | Letter accuracy | Early responses | End-to-end accuracy |
|---|---:|---:|---:|
| Scene sound | 76.9% (75.3 to 78.3) | 28.7% | 54.6% (52.8 to 56.4) |
| Scene sound removed | 47.0% (45.2 to 48.8) | 24.8% | 36.0% (34.3 to 37.7) |

Use the letter accuracy for original D2 (see the agreement notes above). On the same
questions, mix-v2 with the video hidden picks the right letter as often as original D2
(179 questions right only with mix-v2, 193 only with original D2, p = 0.50). Original D2 is
at chance on `match_test` (49.6%).

### mix-v2 on its own probe episodes (development, new format)

| Source | Correct | Scene sound muted | Video hidden | Both removed |
|---|---:|---:|---:|---:|
| `av_match` (200 episodes) | 76.5% | 49.5% | 49.0% | 47.5% |
| `avqa_shuffled` (128 episodes) | 90.6% | 87.5% | 75.0% | 42.2% |

Sound matching falls to chance when either input is removed, so the model uses both.
No early responses in these episodes.

### Still running

The last 15% of the mix-v2 test questions and the last third of its `match_test` episodes.

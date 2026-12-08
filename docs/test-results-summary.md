# Official AVQA test results: summary

Status on 2026-12-08. Step 3,000 (mix-v2) covers 2,514 of the 2,947 test questions (85%)
and 2,004 of the 2,943 matching episodes (68%); the rest are queued on ORCD and should
move the numbers by well under a point. Original D2 and step 9,000 are complete.
Details: [results-additions.md](results-additions.md) (text ready for RESULTS.md),
[test-evaluation.md](test-evaluation.md) (method).

## AVQA test questions

None of the clips come from videos either run trained on. Each cell gives two accuracies:

- **Letter:** the model picks the right choice letter; timing is ignored.
- **With timing:** the letter is right and the model waited for the question.

| Scene evidence | Step 9,000: letter | Step 9,000: with timing | Step 3,000: letter | Step 3,000: with timing |
|---|---:|---:|---:|---:|
| Scene audio and correct video | 88.6% | 64.2% | **91.2%** | **91.2%** |
| Correct video, scene audio muted | 86.2% | 64.8% | 88.9% | 88.9% |
| Scene audio, no video | 71.7% | 52.2% | 76.2% | 76.2% |
| Neither | 40.7% | 30.9% | 44.4% | 44.4% |
| Scene audio and another clip's video | 53.3% | 39.4% | 63.2% | 63.2% |

The two step 3,000 columns are equal because it responded before the question once in
2,514 questions. Step 9,000 did so on 24% to 28% of questions in every condition. The 95%
intervals are about ±1 point for the first three rows and ±2 points for the last two.

Original D2 has no video input, so it has two conditions:

| Scene evidence | Original D2: letter | Original D2: with timing |
|---|---:|---:|
| Scene audio | 76.9% | 54.6% |
| Neither | 47.0% | 36.0% |

It responded before the question on 28.7% of questions with scene audio.

For reference, the published Qwen3-Omni accuracy on this test set is 89.62%.

## Sound–video matching, test episodes

| Input | Original D2 | Step 9,000 | Step 3,000 (mix-v2) |
|---|---:|---:|---:|
| Sound and video | – | 49.9% | **75.5%** (73.6–77.3) |
| Scene audio muted | – | 50.0% | 51.3% |
| Video hidden | 49.6% | 49.9% | 50.1% |

Chance is 50%.

## What this shows

- **Step 3,000 is better than audio alone.** Full input beats no video on the same
  questions by 443 answers against 66 (p < 10⁻⁶⁰).
- **It is better than video alone.** Full input beats muted scene audio by 93 against 34
  (p < 10⁻⁶).
- **The gain over original D2 comes from the video.** Without video, step 3,000 picks the
  right letter as often as original D2 (76.2% against 76.8%, p = 0.50). With video it
  reaches 91.2%.
- **It compares sound and picture.** Matching is 75.5% with both inputs and at chance
  with either removed.
- **Step 3,000 waits for the question.** Step 9,000 and original D2 start to respond
  before the question on more than a quarter of the questions; step 3,000 did so once.

## Limits

- Scores come from one forward pass per question, not free-running generation. On the 128
  development clips the two agreed on 125 clips for step 3,000 and 121 for step 9,000.
- Comparisons with original D2 use the choice letter only: its score with timing (54.6%)
  understates its free-running accuracy.
- FDB, Daily-Omni and AVHBench have not been run on step 3,000; the numbers in RESULTS.md
  for those are step 9,000.

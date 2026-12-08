# Official AVQA test results: summary

Status on 2026-12-08. Step 3,000 (mix-v2) covers 2,514 of the 2,947 test questions (85%)
and 2,004 of the 2,943 matching episodes (68%); the rest are queued on ORCD and should
move the numbers by well under a point. Original D2 and step 9,000 are complete.
Details: [results-additions.md](results-additions.md) (text ready for RESULTS.md),
[test-evaluation.md](test-evaluation.md) (method).

## AVQA test questions

None of the clips come from videos either run trained on. The table gives two accuracies for each model:

- **Letter:** the model picks the right choice letter; timing is ignored.
- **With timing:** the letter is right and the model waited until the question and its
  options had been spoken.

| Scene evidence | Step 9,000: letter | Step 9,000: with timing | Step 3,000: letter | Step 3,000: with timing |
|---|---:|---:|---:|---:|
| Scene audio and correct video | 88.6% | 64.2% | **91.2%** | **91.2%** |
| Correct video, scene audio muted | 86.2% | 64.8% | 88.9% | 88.9% |
| Scene audio, no video | 71.7% | 52.2% | 76.2% | 76.2% |
| Neither | 40.7% | 30.9% | 44.4% | 44.4% |
| Scene audio and another clip's video | 53.3% | 39.4% | 63.2% | 63.2% |

The two step 3,000 columns are equal because it responded before the question ended once in
2,514 questions. Step 9,000 did so on 24% to 28% of questions in every condition. The 95%
intervals are between ±1 and ±2 points.

Original D2 has no video input, so it has two conditions:

| Scene evidence | Original D2: letter | Original D2: with timing |
|---|---:|---:|
| Scene audio | 76.9% | 54.6% |
| Neither | 47.0% | 36.0% |

It responded before the question ended on 28.7% of questions with scene audio. It never
trained on this layout (a 10-second clip, then a 15-second spoken question with four
options) and usually starts to talk about 2 seconds into the question. The score with
timing is too strict for it: on the 128 development clips the scorer marked 26 as early,
and free-running generation still answered 15 of those correctly. Its free-running
accuracy there was 77%, between the two scores (85% and 66%).

## Sound–video matching, test episodes

| Input | Original D2 | Step 9,000 | Step 3,000 (mix-v2) |
|---|---:|---:|---:|
| Sound and video | – | 49.9% | **75.5%** (73.6–77.3) |
| Scene audio muted | – | 50.0% | 51.3% |
| Video hidden | 49.6% | 49.9% | 50.1% |

Chance is 50%.

## Latency

Measured on the 128 development clips with free-running generation, the same runner for
all three models:

| Model | Reply delay after the question ends (median) | Processing time per 80 ms tick (median) | Real-time factor |
|---|---:|---:|---:|
| Original D2 (audio only) | 640 ms | 206 ms | 2.59 |
| Step 9,000 | 480 ms | 228 ms | 2.87 |
| Step 3,000 (mix-v2) | 480 ms | 232 ms | 2.94 |

- **Reply delay** is in stream time: from the end of the spoken question to the start of
  the model's response. It does not include computation. 480 ms is the six-tick delay the
  training data sets, and step 3,000 matched it on more than 90% of the clips.
- **Processing time** is from the unoptimized runner (L40S GPUs requested), so it shows the
  cost of video, about 12% more per tick than original D2, not deployed speed. With the
  optimized runner on one H100, step 9,000 took a median 54 ms per tick and step 3,000 ran
  the 128 clips at a real-time factor of 0.74 (RESULTS.md).
- **Not measured for step 3,000:** reply delay on Full-Duplex-Bench (step 9,000: 342 ms
  after an ordinary turn, 273 ms after an interruption), per-tick times on the optimized
  runner, and the delay a live user would see.

## Comparison with other models

- **Full-duplex models** (Moshi, Freeze-Omni, PersonaPlex, GPT-Realtime, MiniCPM-o 4.5,
  AdaptDuplex): only on Full-Duplex-Bench, in RESULTS.md, and only for step 9,000 so far.
  None of them has published AVQA or sound–video matching results, and most take no video
  input.
- **Offline audiovisual models**, published AVQA accuracy: Qwen3-Omni 89.62%, Qwen3-Omni
  Thinking 90.79%, Gemini 3 Flash 89.34%, Qwen2.5-Omni-7B 88.07%, VideoLLaMA2.1-7B-AV
  85.69%, video-SALMONN-2+ 80.69%
  ([source, Table 1](https://arxiv.org/html/2605.09906v1)). Step 3,000 scores 91.2% here,
  but these models see the whole clip and question at once and the source does not state
  its question count, so this is context, not a ranking.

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
- **Step 3,000 waits for the whole question.** Step 9,000 and original D2 start to respond
  about 2 seconds into the spoken question, before the options, on more than a quarter of
  the questions; step 3,000 did so once.
- **Step 9,000 inherited the early response from original D2.** Of the questions where
  step 9,000 responds early, 95% are questions where original D2 also does, almost always
  at the same moment (701 of 770 within 0.25 seconds). Step 9,000's training did not remove
  the habit; step 3,000's did.
- **"Neither" is above 25% because the question and options are still spoken.** The
  correct letters are evenly spread (24% to 26% each), so this is not a letter habit: some
  questions can be guessed from their wording. With neither input, all three models pick
  the same option on 40% of questions (6% if they guessed independently). "Neither" is
  the baseline to compare against, not 25%.

## Limits

- Scores come from one forward pass per question, not free-running generation. On the 128
  development clips the two agreed on 125 clips for step 3,000 and 121 for step 9,000.
- Comparisons with original D2 use the choice letter only: its score with timing (54.6%)
  understates its free-running accuracy.
- The test questions are spoken with the same synthetic voice as step 3,000's training data.
  Step 9,000 trained on the same episode layout with a different voice. On the 128
  development clips, which use its own voice, it responded early on 17% of clips (27% here)
  and step 3,000 still won, 119 correct against 100.
- FDB, Daily-Omni and AVHBench have not been run on step 3,000; the numbers in RESULTS.md
  for those are step 9,000.

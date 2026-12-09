# Official AVQA test results: summary

Status on 2026-12-09: complete. All three models are scored on all 2,947 test questions
and 2,943 matching episodes. Step 9,000 is v1; step 3,000 (mix-v2) is v2.
LaTeX for the main table: [report/avqa-test-table.tex](report/avqa-test-table.tex).
Details: [results-additions.md](results-additions.md) (text ready for RESULTS.md),
[test-evaluation.md](test-evaluation.md) (method).

## AVQA test questions

None of the clips come from videos either run trained on. The table gives two accuracies for each model:

- **Letter:** the model picks the right choice letter; timing is ignored.
- **With timing:** the letter is right and the model waited until the question and its
  options had been spoken.

| Scene evidence | Step 9,000: letter | Step 9,000: with timing | Step 3,000: letter | Step 3,000: with timing |
|---|---:|---:|---:|---:|
| Scene audio and correct video | 88.6% | 64.2% | **91.0%** | **91.0%** |
| Correct video, scene audio muted | 86.2% | 64.8% | 88.6% | 88.6% |
| Scene audio, no video | 71.7% | 52.2% | 76.2% | 76.2% |
| Neither | 40.7% | 30.9% | 44.5% | 44.5% |
| Scene audio and another clip's video | 53.3% | 39.4% | 63.6% | 63.6% |

The two step 3,000 columns are equal because it responded before the question ended on at
most 0.1% of questions in any condition. Step 9,000 did so on 24% to 28% of questions in
every condition. The 95% intervals are between ±1 and ±2 points. On the choice letter,
step 3,000 beats step 9,000 in every condition (p < 0.001 in each, exact McNemar test on
the same questions).

Original D2 has no video input, so it has two conditions:

| Scene evidence | Original D2: letter | Original D2: with timing |
|---|---:|---:|
| Scene audio | 76.9% | 54.6% |
| Neither | 47.0% | 36.0% |

It responded before the question ended on 28.7% of questions with scene audio. The score
with timing is too strict for it: on the 128 development clips the scorer marked 26 as
early, and free-running generation still answered 15 of those correctly. Its free-running
accuracy there was 77%, between the two scores (85% and 66%).

**What triggers the early response.** In a sample of 328 test questions, 71 have a pause
of about 1.1 seconds after the first sentence of the spoken prompt ("Listen to the
preceding audio."); in the others that pause is about 0.4 seconds. Original D2 responded
early on all 71 long-pause questions, about 0.6 seconds into the pause, and on 5% of the
others. It treats a long silence as the end of the user's turn, which is normal for a
conversational model. Step 9,000 responds early on the same questions. Step 3,000 waits
through the pause.

## Sound–video matching, test episodes

| Input | Original D2 | Step 9,000 | Step 3,000 (mix-v2) |
|---|---:|---:|---:|
| Sound and video | – | 49.9% | **75.8%** (74.2–77.3) |
| Scene audio muted | – | 50.0% | 50.9% |
| Video hidden | 49.6% | 49.9% | 50.2% |

Chance is 50%.

## Full-Duplex-Bench v1

All three models through one pipeline (`scripts/evaluation/fdb.py`, official ASR and
scoring rules), on the public synthetic subsets. 95% intervals; paired tests on the same
clips.

| Measure | Original D2 | Step 9,000 | Step 3,000 (mix-v2) |
|---|---:|---:|---:|
| Replies after an interruption (200 clips) | 98.5% (95.7–99.5) | 99.5% (97.2–99.9) | 98.5% (95.7–99.5) |
| Time from interruption to reply | 311 ms (289–333) | 275 ms (258–292) | 284 ms (268–299) |
| Same, with the 80 ms step added as in the D2 paper | 391 ms | 355 ms | 364 ms |
| Talks during the user's pause (137 clips, lower is better) | 44.7% (36.5–53.2)* | 35.0% (27.6–43.3) | **21.9%** (15.8–29.5) |
| Backchannels per second (55 clips) | – | 0.038† | 0.064 |
| Backchannel timing distance, JSD (lower is better) | – | 0.847† | 0.772 |

\* 132 of 137 clips; the last 5 are still generating. † CK's run (D2-Omni-FDB-results.md);
our pipeline did not run backchannel for step 9,000 or D2.

- **Step 3,000 keeps the turn-taking.** It replies to interruptions as often as original D2
  (3 clips against 3, p = 1) and 26 ms sooner (8 to 45 ms sooner, 194 clips).
- **It talks over the user's pauses half as often as original D2:** 21.2% against 44.7% on
  the same 132 clips (7 against 38, p = 3×10⁻⁶), and less than step 9,000 (21.9% against
  35.0%, 6 against 24, p = 0.0014). This matches the AVQA result that step 3,000 waits for
  the whole question.
- **The pipeline reproduces the D2 paper.** Original D2's interruption latency is 391 ms
  with the 80 ms step; the D2 paper reports 403 ms.
- Our step 9,000 pause number (35.0%) differs from CK's run (29.9%); generation samples,
  so runs differ. Compare models within one pipeline.
- No output had audible speech without transcribed words, except one step 9,000
  interruption clip.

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
- **Step 9,000's per-tick time stands for step 3,000.** The two have the same architecture,
  size and inputs per tick; only the weights differ, which does not change the computation
  per tick. On the same runner they took 228 and 232 ms per tick. A matched H100 run of
  original D2 and step 3,000 is queued to measure the cost of video at deployed speed.
- **Reply delay does not carry over.** It depends on when the model decides to reply, which
  the new training data changed. Measured for step 3,000 on Full-Duplex-Bench: 284 ms after
  an interruption, against 311 ms for original D2 (above). Not measured: the delay a live
  user would see.

## Comparison with other models

- **Full-duplex models on Full-Duplex-Bench** (Moshi, Freeze-Omni, PersonaPlex,
  GPT-Realtime, MiniCPM-o 4.5, AdaptDuplex): in RESULTS.md, with step 9,000's numbers from
  CK's run. Step 3,000's are in the Full-Duplex-Bench section above.
- **Full-duplex or streaming models on AVQA:** we found none that report it. The closest
  published result is DuplexOmni on Daily-Omni in streaming mode, 53.8%
  ([Table 1](https://arxiv.org/html/2606.09186)).
- **Published AVQA accuracy from other approaches** (all take the whole clip and a text
  question at once):

| Model | Kind | AVQA accuracy | Trained on AVQA |
|---|---|---:|---|
| **D2-Omni step 3,000 (ours)** | Full-duplex, spoken question | **91.0%** | Yes |
| Original D2 (ours, audio only, choice letter) | Full-duplex, spoken question | 76.9% | No |
| SFFL on Qwen3-Omni | Audiovisual LLM | 92.31% | In-domain data |
| Qwen3-Omni Thinking | Audiovisual LLM | 90.79% | Not stated |
| PSTP-Net | Task-specific model | 90.2% | Yes |
| SaSR-Net | Task-specific model | 89.9% | Yes |
| Qwen3-Omni-30B-A3B-Instruct | Audiovisual LLM | 89.62% | No (zero-shot) |
| Gemini 3 Flash | Audiovisual LLM | 89.34% | Not stated |
| HCRN + HAVF (best in the AVQA paper) | Task-specific model | 89.0% | Yes |
| Qwen2.5-Omni-7B | Audiovisual LLM | 88.07% | No (zero-shot) |
| VideoLLaMA2.1-7B-AV | Audiovisual LLM | 85.69% | Yes |
| video-SALMONN-2+ (7B) | Audiovisual LLM | 80.69% | Not stated |

  Sources: audiovisual LLMs from [SFFL, Table 1](https://arxiv.org/html/2605.09906v1);
  PSTP-Net and the HAVF baseline from
  [PSTP-Net, Table 4](https://ar5iv.labs.arxiv.org/html/2308.05421); SaSR-Net from
  [its Table 5](https://aclanthology.org/2024.findings-emnlp.933.pdf). The HAVF number is
  as reprinted by those two papers. VideoLLaMA2 lists AVQA in its training data.
- **How far the comparison goes:** our number covers the 2,947 official test questions
  whose clips we could obtain, not the full test file, and the other papers do not state
  their question counts. Read the table as "in the same range as offline models", not as
  a ranking.

## What this shows

- **Step 3,000 is better than audio alone.** Full input beats no video on the same
  questions by 517 answers against 79 (p < 10⁻⁷⁰).
- **It is better than video alone.** Full input beats muted scene audio by 114 against 42
  (p < 10⁻⁸).
- **The gain over original D2 comes from the video.** Without video, step 3,000 picks the
  right letter as often as original D2 (76.2% against 76.9%, 211 against 231 questions,
  p = 0.37). With video it reaches 91.0%.
- **It compares sound and picture.** Matching is 75.8% with both inputs and at chance
  with either removed.
- **Step 3,000 waits for the whole question.** Step 9,000 and original D2 start to respond
  during a long pause about 2 seconds into the spoken question, before the options, on
  more than a quarter of the questions; step 3,000 did so on at most 0.1%.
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
- The scores with timing for step 9,000 and original D2 depend on how many spoken
  questions contain a long pause (about 28% here). Step 3,000 does not wait too long after
  a user stops: it still replies to 98.5% of interruptions, 26 ms sooner than original D2.
- Full-Duplex-Bench ordinary turn-taking and natural pauses (the Candor subsets) are
  licensed and were not run; the pause result is on synthetic pauses.
- AVHBench has not been run on step 3,000; the number in RESULTS.md is step 9,000.

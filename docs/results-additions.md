# Additions to RESULTS.md from the official-test evaluation

Text ready to paste into RESULTS.md. Method and commands: [test-evaluation.md](test-evaluation.md).
The mix-v2 test columns are partial (stated under each table); the remaining shards are queued on ORCD.

## 1. New section after "AVQA accuracy on the same 128 clips"

Replaces the sentence "Official-test accuracy and the accuracy of the spoken answers remain
unmeasured."

### AVQA official test questions

The test set has **2,947 official AVQA test questions** from clips whose source videos
neither D2-Omni run trained on. Each question is a new session: the clip plays, then the
question and its four options are spoken in the official order. Scoring uses one forward
pass per question up to the tick where the answer starts, and reads the model's choice
letter there. Nothing from the answer is given to the model. An answer counts only when
the model also waits for the question: a response that starts before the question ends is
wrong. On the 128 development clips this score matched free-running generation on 125
clips for mix-v2 (116 against 119 correct) and on 121 for step 9,000 (93 against 100).
Intervals are 95% Wilson intervals.
[Test set and scorer](docs/test-evaluation.md)

| Scene evidence available to the model | Original D2 (no video input) | D2-Omni step 9,000 | D2-Omni mix-v2 step 3,000 |
|---|---:|---:|---:|
| Scene audio and correct video | – | 64.2% (62.4–65.9) | **91.2%** (90.0–92.3) |
| Correct video, scene audio muted | – | 64.8% (63.1–66.5) | 88.9% (87.6–90.1) |
| Scene audio, no video | 54.6% (52.8–56.4) | 52.2% (50.3–54.0) | 76.2% (74.5–77.9) |
| Neither scene audio nor video | 36.0% (34.3–37.7) | 30.9% (29.3–32.6) | 44.4% (42.4–46.3) |
| Scene audio and another clip's video | – | 39.4% (37.7–41.2) | 63.2% (61.3–65.1) |
| Responds before the question ends (full input) | 28.7% | 27.3% | 0.0% (1 question) |
| Choice letter with timing ignored, full input | 76.9% | 88.6% | 91.2% |

Original D2 and step 9,000 are scored on all 2,947 questions. The mix-v2 column covers
2,514 of them (85%), an even sample (13 of every 16 questions); the rest are queued on
ORCD. For original D2, "full input" means scene audio only.

**mix-v2 uses both streams.** On the same questions (exact McNemar tests):

| Comparison | Right only with the first | Right only with the second | p |
|---|---:|---:|---:|
| mix-v2 full input against mix-v2 without video | 443 | 66 | < 10⁻⁶⁰ |
| mix-v2 full input against mix-v2 with scene audio muted | 93 | 34 | < 10⁻⁶ |
| mix-v2 full input against mix-v2 with another clip's video | 769 | 66 | < 10⁻¹⁰⁰ |
| mix-v2 full input against original D2 (choice letter) | 445 | 82 | < 10⁻⁶⁰ |
| mix-v2 without video against original D2 (choice letter) | 179 | 193 | 0.50 |
| mix-v2 full input against step 9,000 (choice letter) | 147 | 73 | < 10⁻⁶ |

Without video, mix-v2 picks the same share of right letters as original D2 (76.2% against
76.8%), so the gain over the audio-only model comes from the video, and training on video
did not cost audio-only accuracy. The comparisons with original D2 use the choice letter
because original D2 responds before the question ends on 28.7% of questions; on the 128
development clips its free-running accuracy (77%) lies between its choice-letter score
(85%) and its score with timing (66%), so neither score alone stands in for it.

**Step 9,000 often answers before the question ends.** It started to respond about 2
seconds into the spoken question, before the options (the question takes about 15
seconds), on **27.3%** of test questions (22 of 128 development
clips; mix-v2 did so on 2 of 128). Scored on the choice letter alone, with timing
ignored, it was right on 88.6% of questions with correct inputs, 71.7% without video and
40.7% with neither scene input. The early responses are consistent with the turn-timing
failures in the transfer experiments below. Step 9,000 inherited them from
original D2: of the questions where step 9,000 responds early without video, 95% are
questions where original D2 also does, at the same moment in 701 of 770 cases (within
0.25 seconds).

**What triggers the early response.** In a sample of 328 test questions, 71 have a pause
of about 1.1 seconds after the first sentence of the spoken prompt ("Listen to the
preceding audio."); in the others that pause is about 0.4 seconds. Original D2 responded
early on all 71 long-pause questions, about 0.6 seconds into the pause, and on 5% of the
others. It treats a long silence as the end of the user's turn, which is normal for a
conversational model. Step 9,000 responds early on the same questions. Step 3,000 waits
through the pause.

**Video matters on the test set too.** For step 9,000, removing the video lost 597 answers
and gained 100 on the same questions (exact McNemar test, p < 10⁻⁸⁰, choice letters).
Muting the scene audio lost 118 and gained 47 (p < 10⁻⁷).

## 2. Sound–video matching (add to "Audiovisual transfer beyond AVQA")

mix-v2 trained on sound–video matching: a clip plays with its own sound or another clip's,
and the model says whether they belong together. On 200 held-out development episodes
(half swapped):

| mix-v2 step 3,000 | Accuracy |
|---|---:|
| Sound and video | **76.5%** (70.2–81.8) |
| Video hidden | 49.0% |
| Scene audio muted | 49.5% |
| Neither | 47.5% |

Accuracy falls to chance when either input is removed, so the model compares the two
streams. The held-out test version (2,943 episodes from the official test clips) agrees:

| Sound–video matching, test episodes | Original D2 | Step 9,000 | mix-v2 step 3,000 |
|---|---:|---:|---:|
| Sound and video | – | 49.9% | **75.5%** (73.6–77.3) |
| Scene audio muted | – | 50.0% | 51.3% |
| Video hidden | 49.6% | 49.9% | 50.1% |
| Neither | 49.4% | 49.9% | 49.4% |

These are choice-letter scores. Original D2 and step 9,000 cover all 2,943 episodes;
mix-v2 covers 2,004 (68%, an even sample), with the rest queued. Step 9,000, which never
trained on the task, is at chance, in line with the AVHBench pilot.

## 3. Independent rerun of the 128-clip mix-v2 evaluation

A second run of free-running generation on the same 128 clips, on L40S GPUs with the
original runner (`scripts/evaluation/run.py`), gave **119, 114, 106 and 95** correct for
full input, scene audio muted, no video and mismatched video. The H100 run in the table
gave 119, 114, 103 and 95. Only the no-video condition differs, by three answers.

Paired comparisons from this rerun (exact McNemar test):

| Comparison on the same 128 clips | Right only with the first | Right only with the second | p |
|---|---:|---:|---:|
| mix-v2 against step 9,000, full input | 20 | 1 | < 0.001 |
| mix-v2 full input against no video | 15 | 2 | 0.002 |
| mix-v2 full input against scene audio muted | 5 | 0 | 0.06 |
| mix-v2 full input against mismatched video | 28 | 4 | < 0.001 |
| mix-v2 no video against original D2 | 12 | 5 | 0.14 |

## 4. Latency on the 128 development clips (add to "Throughput and user-visible latency")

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

## 5. Comparison with other models

- **Full-duplex models on Full-Duplex-Bench** (Moshi, Freeze-Omni, PersonaPlex,
  GPT-Realtime, MiniCPM-o 4.5, AdaptDuplex): in RESULTS.md, and only for step 9,000 so far.
- **Full-duplex or streaming models on AVQA:** we found none that report it. The closest
  published result is DuplexOmni on Daily-Omni in streaming mode, 53.8%
  ([Table 1](https://arxiv.org/html/2606.09186)).
- **Published AVQA accuracy from other approaches** (all take the whole clip and a text
  question at once):

| Model | Kind | AVQA accuracy | Trained on AVQA |
|---|---|---:|---|
| **D2-Omni step 3,000 (ours)** | Full-duplex, spoken question | **91.2%** | Yes |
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

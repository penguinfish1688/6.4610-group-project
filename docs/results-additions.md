# Additions to RESULTS.md from the official-test evaluation

Text ready to paste into RESULTS.md. Method and commands: [test-evaluation.md](test-evaluation.md).
All test-set numbers are complete (2026-12-09).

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
| Scene audio and correct video | – | 64.2% (62.4–65.9) | **91.0%** (89.9–92.0) |
| Correct video, scene audio muted | – | 64.8% (63.1–66.5) | 88.6% (87.4–89.7) |
| Scene audio, no video | 54.6% (52.8–56.4) | 52.2% (50.3–54.0) | 76.2% (74.6–77.7) |
| Neither scene audio nor video | 36.0% (34.3–37.7) | 30.9% (29.3–32.6) | 44.5% (42.7–46.3) |
| Scene audio and another clip's video | – | 39.4% (37.7–41.2) | 63.6% (61.9–65.4) |
| Responds before the question ends (full input) | 28.7% | 27.3% | 0.0% |
| Choice letter with timing ignored, full input | 76.9% | 88.6% | 91.0% |

All three models are scored on all 2,947 questions (another clip's video: 2,943 for step
9,000 and 2,937 for mix-v2). For original D2, "full input" means scene audio only.

**mix-v2 uses both streams.** On the same questions (exact McNemar tests):

| Comparison | Right only with the first | Right only with the second | p |
|---|---:|---:|---:|
| mix-v2 full input against mix-v2 without video | 517 | 79 | < 10⁻⁷⁰ |
| mix-v2 full input against mix-v2 with scene audio muted | 114 | 42 | < 10⁻⁸ |
| mix-v2 full input against mix-v2 with another clip's video | 883 | 78 | < 10⁻¹⁰⁰ |
| mix-v2 full input against original D2 (choice letter) | 515 | 97 | < 10⁻⁶⁰ |
| mix-v2 without video against original D2 (choice letter) | 211 | 231 | 0.37 |
| mix-v2 full input against step 9,000 (choice letter) | 160 | 88 | < 10⁻⁵ |

On the choice letter, mix-v2 beats step 9,000 in every condition: by 2.4 points with full
input and with scene audio muted, 4.5 without video, 3.8 with neither and 10.3 with another
clip's video (p < 0.001 in each).

Without video, mix-v2 picks the same share of right letters as original D2 (76.2% against
76.9%), so the gain over the audio-only model comes from the video, and training on video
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
| Sound and video | – | 49.9% | **75.8%** (74.2–77.3) |
| Scene audio muted | – | 50.0% | 50.9% |
| Video hidden | 49.6% | 49.9% | 50.2% |
| Neither | 49.4% | 49.9% | 49.1% |

These are choice-letter scores on all 2,943 episodes. Step 9,000, which never trained on
the task, is at chance, in line with the AVHBench pilot.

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

### Spoken answers

The free-running outputs above were transcribed with Parakeet TDT 0.6B v2, the ASR model
Full-Duplex-Bench uses (each output cut to its speech, `scripts/evaluation/spoken_answers.py`).
The spoken choice letter is read from the first sound of the reply.

| Run (128 clips) | Text answer right | Spoken answer right | Spoken and text letter agree |
|---|---:|---:|---:|
| mix-v2, full input | 119 | 118 | 127 |
| mix-v2, scene audio muted | 114 | 113 | 126 |
| mix-v2, no video | 106 | 106 | 126 |
| mix-v2, another clip's video | 95 | 95 | 128 |
| step 9,000, full input | 100 | 97 | 125 |
| original D2, audio only | 99 | 99 | 126 |

The spoken answer says the same letter as the text on 98% or more of clips for every model.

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
- **Step 9,000's per-tick time stands for step 3,000.** The two have the same architecture,
  size and inputs per tick; only the weights differ, which does not change the computation
  per tick. On the same runner they took 228 and 232 ms per tick.
- **Reply delay does not carry over.** It depends on when the model decides to reply, which
  the new training data changed. Measured for step 3,000 on Full-Duplex-Bench: 284 ms after
  an interruption, against 311 ms for original D2 (section 6). Not measured: the delay a
  live user would see.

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

## 6. Full-Duplex-Bench on step 3,000 (add to the Full-Duplex-Bench section; the step 9,000 rows there are CK's run)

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

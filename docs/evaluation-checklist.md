# Evaluation checklist for the report

What each claim rests on, what a reviewer is likely to ask, and the status on 2026-12-09.
v1 is step 9,000; v2 is mix-v2 step 3,000; D2 is original audio-only D2.

## Claims and evidence

| Claim | Evidence | Status |
|---|---|---|
| v2 answers held-out audiovisual questions well | AVQA official test, 2,947 questions, D2 / v1 / v2, Wilson intervals | Done ([summary](test-results-summary.md)) |
| v2 uses both sound and video | Same questions with the video hidden, the scene audio muted, both, and another clip's video; exact McNemar tests | Done |
| v2 compares sound and picture, not only each alone | Sound–video matching, 2,943 held-out episodes; chance when either input is removed | Done |
| The gain over D2 comes from video | v2 without video equals D2 (76.2% vs 76.9%, p = 0.37) | Done |
| The results transfer beyond AVQA | Daily-Omni, 1,197 questions in the same streaming spoken format, D2 / v1 / v2 with the same ablations, by question type | Built (1,195 of 1,197: two spoken answers were longer than their audio); scoring queued |
| v2 waits for the whole question | Early responses: 27% (v1), 29% (D2), about 0% (v2); cause found (a 1.1 s pause in the spoken prompt) | Done |
| The fast scorer matches real generation | Free-running generation on 128 clips: same verdict on 125 (v2) and 121 (v1) | Done |
| The spoken answer says what the text says | Parakeet ASR on all 128-clip free-running outputs: spoken and text letters agree on 127 of 128 (v2, full input); spoken answer right on 118, text on 119 | Done |
| v2 leans on the picture | When sound alone and picture alone disagree (749 questions), the full-input answer follows the picture 80% of the time and the sound 18% | Done ([figure](figures/picture_over_sound.png)) |
| Full-duplex behaviour is kept | Full-Duplex-Bench v1: interruption (200), synthetic pause (137), backchannel (55); D2 / v1 / v2 through one pipeline; per-clip results for paired tests | Done: v2 replies to interruptions as often as D2 (98.5%, p = 1), 26 ms sooner, and talks over half as many pauses (21.2% vs 44.7%, p = 3×10⁻⁶). D2 pause: 132 of 137 clips, last 5 queued |
| Latency is close to D2 | FDB interruption latency (official, and +80 ms as in the D2 paper); per-tick time and real-time factor on one H100 for D2 and v2 | Queued (GPU) |
| No test leakage | Test videos exclude every training source video (4 AVQA videos removed; 1 Daily-Omni video, 1 question, removed) | Done |

## Questions a reviewer may ask, and the answer

- **"Neither" is far above 25%.** The question and options are spoken; some can be answered
  from wording. Letters are balanced (24–26%). All three models pick the same option on 40%
  of questions with no scene input (6% if independent). D2, never trained on AVQA, gets 47%.
  Compare against "Neither", not 25%.
- **v2's gain over v1 with full input (2.4 points) is smaller than with no scene input
  (3.8).** Say so: part of v2's gain comes from the question wording. v2's clear scene-related
  gains are with another clip's video (+10.3) and waiting for the question.
- **Same synthetic voice in v2's training and the test questions.** The 128 development
  clips use v1's own voice; v2 still wins there (119 vs 100 of 128).
- **Offline benchmarks report higher numbers.** Our setting is streaming with a spoken
  question; offline models get the whole clip and a text question. Label the comparison
  table as context, not a ranking (DuplexOmni, streaming Daily-Omni: 53.8%).
- **Which training change made the difference?** v1 and v2 differ in several things at
  once (data mix, shuffled options, input removal, matching task, frozen Talker, starting
  point). We cannot separate them without retraining: state this as a limitation.

## Limitations to state

- One training run per version; no seed variance.
- No VoiceBench or other spoken-knowledge test for v1 or v2, so loss of general spoken QA
  ability is not measured. FDB covers turn-taking, not answer content.
- FDB Candor subsets (ordinary turn-taking, natural pauses) are licensed and were not run
  for v2; the interruption relevance rating needs a paid GPT judge and was skipped.
- Accuracy comes from one forward pass per question, not free-running generation (agreement
  above).

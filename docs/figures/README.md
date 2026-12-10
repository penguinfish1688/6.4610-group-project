# Figures for the report and poster

Each figure is a PDF (vector, for LaTeX) and a PNG (300 dpi, for the poster). Sizes fit an
ACL paper: one column is 3.03 in wide, the full page 6.3 in. Make them all again with
`python scripts/figures/make_figures.py` (needs matplotlib, numpy, scipy and Pillow); the
data they use is in `data/`.

| File | Width | What it shows |
|---|---|---|
| `architecture` | page | (a) What D2-Omni does: microphone and camera in, a decision every 80 ms, speech out, its own speech fed back. Blue parts are new in D2-Omni. (b) How user audio, own speech, video and the last word share each 80 ms step; 12 video tokens per image, one empty slot every 2 s. Uses a real test clip and a real spoken answer by v2. |
| `conditions` | page | One test episode on a timeline (frames, scene sound, spoken question, answer) and what each input condition keeps, removes or replaces (accuracy is in Table 1, so not repeated here). |
| `avqa_results` | column | Accuracy on the 2,947 held-out AVQA test questions by input condition for original D2, v1 and v2, with 95% intervals. Choice letter, timing ignored. |
| `early_responses` | column | When each model starts to answer, from the start of the spoken question. D2 and v1 answer during the pause after the first sentence on 27–29% of questions; v2 waits. |
| `picture_over_sound` | column | When sound alone and picture alone give different answers, the full-input answer follows the picture 80% of the time (v2). |
| `training_loss` | column | v2's text loss on training batches and on held-out episodes, by data source. |
| `examples` | page | The two examples below stacked as (a) and (b), sharing frame times, time axis and legend; for the report. |
| `example_success` | page | Lionesses: v2 is right only with both inputs (tiger from either input alone, lion from both). |
| `example_failure` | page | A dim lion behind bars: the sound alone gives lion, adding the picture changes v2's answer to tiger. |
| `dailyomni_results` | column | Not made yet (needs `data/dailyomni_answers.csv.gz`). Same chart as `avqa_results` for the Daily-Omni questions; no wrong-video row. |
| `fdb_results` | page | Full-Duplex-Bench: share of interruptions answered, milliseconds to reply, and share of the user's pauses the model talks over, for D2, v1 and v2 with 95% intervals. D2's pause panel uses 132 of 137 clips. |
| `matching_results` | column | Sound–video matching on 2,943 held-out episodes by input condition, chance at 50%: v2 75.8% with both inputs, about 50% when either is removed; v1 and D2 at chance. From `data/matching_test.json` (rounded percentages). |
| `fdb_comparison` | column | Full-Duplex-Bench v1 against other full-duplex systems: share of synthetic pauses the model talks over against reply delay after an interruption. Other systems are published numbers (`data/fdb_published.json`, with sources); D2 and v2 are our runs. The arrow shows D2 to v2. Latencies are not hardware-matched. |
| `train_vs_heldout` | column | AVQA accuracy on training episodes (open circles) against held-out test questions (filled), with both inputs and with audio only. v1 is 17 points better on its training clips with audio only: it learned their sounds. |

Notes for captions:

- Frames in the example figures are shown at 128×96 pixels, the size the model receives.
- `training_loss`: the loss averages over every text position, most of them silence, so it
  is small even where answer accuracy is not perfect. Held-out AVQA loss is lowest near
  update 1,000 and rises slightly after; held-out conversation loss stays flat while the
  training loss keeps falling (63 training conversations).
- How typical the examples are (v2, 2,947 test questions): v2 is wrong on 264. On 164
  questions the sound alone is right and the picture alone wrong; with both inputs v2 is
  right on 96 and takes the picture's wrong answer on 63, the `example_failure` pattern
  (24% of all its errors). When the picture alone is right and the sound alone wrong, both
  inputs are right on 499 of 530. Both single inputs wrong but both together right, the
  `example_success` pattern, happens on 18 of 172.
- Colours follow the model in every chart: v2 blue, v1 orange, original D2 green.

Data files: `data/avqa_test_answers.csv.gz` (one row per model, question and condition,
with the four letter scores), `data/avqa_test_questions.jsonl.gz` (question, options,
answer, type, clip, question length), `data/examples/` (frames, scene sound and spoken
question for the two examples, and one spoken answer by v2). `scripts/figures/collect_avqa.py`
rebuilds the two data files from the ORCD runs (`--benchmark dailyomni` for Daily-Omni).
`data/fdb/` holds each model's Full-Duplex-Bench `scores.json` and per-clip results
(`scripts/evaluation/fdb.py score`), and v2's backchannel output.
`data/train_avqa_counts.json` holds right and total answers on training episodes
(`runs/train-*-avqa/summary.json` on ORCD).

`poster/` holds the poster's copies of the figures as 600 dpi PNGs
(`python scripts/figures/poster_figures.py`); the Google Slides poster loads them from this
repository's public raw URLs on main.

`PYTHONPATH=. python scripts/figures/benchmark_stats.py avqa_test` (or `dailyomni`) prints
the numbers behind the charts as Markdown: accuracy with 95% Wilson intervals, exact
McNemar tests between conditions and models, accuracy by question type, and the share of
questions answered before the question ends.

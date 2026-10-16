# Progress updates

Use `YYYY-MM-DD — name`, followed by what changed, evidence/artifacts, and the
next step. Distinguish implemented behavior from planned experiments.

## 2026-10-09 — CK (from the initial project notes)

- Proposed extending D2 with streaming vision.
- Suggested running D2 on ORCD first, using a GPU with more than 70 GB VRAM.
- Invited teammates to clarify the writing and claim project tasks.

## 2026-10-16 — Codex, repository setup requested by CK

- Created the D2-Omni repository layout and imported D2 source at the revision
  recorded in `model/backbone/UPSTREAM.json`.
- Added editable native Qwen3-Omni vision code, a local checkpoint export utility,
  and small CPU tests against the pinned upstream implementation.
- Added draft timestamped data examples, research settings, task ownership,
  and evaluation/demo plans.
- Validation: tiny CPU models matched upstream outputs and parameter gradients
  with eager and SDPA attention. Vision-only checkpoint export/reload passed for
  single-file and sharded snapshots. All 117 imported D2 files matched upstream.
- Next: profile the native vision path and define the first Stage II sample.

## 2026-10-16 — Codex, official vision specification and streaming plan

- Verified the editable vision classes/helpers against the downloaded official
  Transformers v5.13.0 source, accounting for the documented extraction changes;
  the source SHA-256 matches `model/vision_encoder/UPSTREAM.json`.
- Added the official Instruct checkpoint's standalone vision config and source
  checksum. Confirmed output width 2048 and 538,631,408 parameters, including
  the final merger and all three DeepStack mergers.
- Added a PNG architecture diagram with a reproducible Matplotlib script,
  a root README specification/walkthrough, and a concrete D2 adaptation plan.
- Incorporated Arthur's supplied contact and the Overleaf proposal link.
- Validation: all three CPU unit tests pass with PyTorch 2.11.0 and Transformers
  5.13.0, including upstream output/gradient parity (eager/SDPA), checkpoint
  export/reload, and the released architecture on the meta device. Ruff passes.
- Next: extract pretrained vision weights and profile native incremental frames
  on an allocated GPU, then implement the one-example D2 visual integration.
  No pretrained vision accuracy or GPU latency result is claimed here.

## Template

```text
YYYY-MM-DD — name
Completed:
Evidence / artifacts:
Open issues:
Next:
```

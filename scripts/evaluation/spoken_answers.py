"""Check that the spoken answer says what the text answer says.

Free-running generation writes the model's text (`generated_text` in result.json) and its
speech (output.wav). This transcribes the speech with the ASR model that Full-Duplex-Bench
uses (NVIDIA Parakeet TDT 0.6B v2) and compares the spoken choice letter and words with the
text and with the reference answer. Run it with the Full-Duplex-Bench ASR environment:

    asr/bin/python scripts/evaluation/spoken_answers.py runs/mix-v2-probe128-correct-v1 ...

Each output is cut to the model's speech, from 1 s before the first to 1 s after the last
20-ms frame above -45 dBFS. Parakeet returns an empty transcript for a 40-s file that holds
under a second of speech, and transcribes the same speech once cut.

Writes spoken.jsonl into each run folder and prints one summary line per run.
"""

import argparse
import json
from pathlib import Path
import re
import statistics
import tempfile

import numpy as np
import soundfile as sf

FRAME_SECONDS = 0.02
ACTIVE_DBFS = -45
MARGIN_SECONDS = 1.0

# Every answer starts with its choice letter. The ASR model often merges the letter with the
# next word ("Seahale" for "C. hail", "Be Lesser" for "B. Lesser"), so the letter is read
# from the first sound of the transcript: a, b, c or s (as in "see"), d.
FIRST_SOUND = {"a": "A", "b": "B", "c": "C", "s": "C", "d": "D"}
SPELLED = {"A": "a", "B": "bee", "C": "see", "D": "dee"}


def words(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def text_letter(text):
    match = re.match(r"\W*([A-D])\b", text)
    return match.group(1) if match else None


def spoken_letter(transcript):
    letters = re.sub(r"[^a-z]", "", transcript.lower())
    return FIRST_SOUND.get(letters[:1]) if letters else None


def similarity(text, transcript):
    """Character similarity of the text answer, letter spelled out, and the transcript."""
    from difflib import SequenceMatcher

    letter = text_letter(text)
    if letter:
        text = SPELLED[letter] + " " + re.sub(r"^\W*[A-D]\W*", "", text)
    return SequenceMatcher(None, re.sub(r"[^a-z]", "", text.lower()),
                           re.sub(r"[^a-z]", "", transcript.lower())).ratio()


def speech_span(wave, rate):
    """Start and end sample of the speech plus margins, or None when the output is silent."""
    size = int(rate * FRAME_SECONDS)
    frames = wave[: len(wave) // size * size].reshape(-1, size)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    active = np.nonzero(level > ACTIVE_DBFS)[0]
    if not len(active):
        return None
    margin = int(rate * MARGIN_SECONDS)
    return max(0, active[0] * size - margin), min(len(wave), (active[-1] + 1) * size + margin)


def word_error_rate(reference, hypothesis):
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return float(bool(hyp))
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1] / len(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    import torch
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")
    if torch.cuda.is_available():
        model = model.cuda()
    for run in args.runs:
        folders = sorted(path.parent for path in run.glob("*/result.json")
                         if (path.parent / "output.wav").is_file())
        transcripts = {}
        with tempfile.TemporaryDirectory() as scratch:
            cut = {}
            for index, folder in enumerate(folders):
                wave, rate = sf.read(folder / "output.wav")
                span = speech_span(wave, rate)
                if span is None:
                    transcripts[folder] = ""
                    continue
                cut[folder] = Path(scratch) / f"{index}.wav"
                sf.write(cut[folder], wave[span[0]:span[1]], rate)
            pending = list(cut)
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                results = model.transcribe([str(cut[folder]) for folder in batch], verbose=False)
                for folder, result in zip(batch, results):
                    transcripts[folder] = getattr(result, "text", result)
        transcripts = [transcripts[folder] for folder in folders]
        rows = []
        for folder, transcript in zip(folders, transcripts):
            result = json.loads((folder / "result.json").read_text())
            text = result["generated_text"]
            reference = text_letter(result["reference_text"])
            rows.append(dict(
                name=result["name"], reference=reference, text=text, transcript=transcript,
                text_letter=text_letter(text), spoken_letter=spoken_letter(transcript),
                word_error_rate=word_error_rate(text, transcript),
                similarity=similarity(text, transcript),
            ))
        with (run / "spoken.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        count = len(rows)
        summary = dict(
            run=str(run), episodes=count,
            text_correct=sum(r["text_letter"] == r["reference"] for r in rows),
            spoken_correct=sum(r["spoken_letter"] == r["reference"] for r in rows),
            letters_agree=sum(r["spoken_letter"] == r["text_letter"] for r in rows),
            no_spoken_letter=sum(r["spoken_letter"] is None for r in rows),
            median_word_error_rate=statistics.median(r["word_error_rate"] for r in rows)
            if rows else None,
            median_similarity=statistics.median(r["similarity"] for r in rows) if rows else None,
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

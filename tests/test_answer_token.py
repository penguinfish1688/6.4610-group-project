"""Check the inputs and statistics of answer-token scoring (no model needed)."""

import pytest
import torch

from d2_qwen.model.constants import CODEC_SILENCE_FRAME
from scripts.evaluation.answer_token import (
    RESPONSE, SILENT_MEL, answer_case, apply_condition, episode_spans, mcnemar, summarize, wilson,
)

PAD, LETTER = 151700, 32


def conversation(episodes=2, ticks=60, clip_ticks=25):
    """Two episodes in one file: a 2-second clip, then a question answered at tick 50."""
    total = episodes * ticks
    text = torch.full((1, total), PAD)
    segments, spans = [], []
    for index in range(episodes):
        start = index * ticks
        text[0, start + 49] = RESPONSE
        text[0, start + 50] = LETTER + index
        features = torch.full((2, 12, 4), float(index + 1))
        segments.append(dict(start_tick=start, end_tick=start + ticks, features=features,
                             deepstack=[features.clone()], end_ms=clip_ticks * 80.0))
        spans.append(dict(id=f"episode-{index}", clip=f"videos/clip{index}.mp4",
                          start_tick=start, end_tick=start + ticks, scene_ms=clip_ticks * 80.0,
                          video=True, scene_audio=f"videos/clip{index}.mp4"))
    tensors = dict(
        env_mel=torch.arange(total * 8, dtype=torch.float32).repeat(1, 128, 1),
        self_mel=torch.ones(1, 128, total * 8),
        text_target=text,
        codec_target=torch.tensor(CODEC_SILENCE_FRAME).repeat(1, total, 1),
        frame_mask=torch.ones(1, total, dtype=torch.bool),
        assistant_mask=torch.zeros(1, total, dtype=torch.bool),
        interrupt_end_weight_class=torch.zeros(1, total, dtype=torch.long),
        system_prompt_input_ids=torch.tensor([[1, 2, 3]]),
    )
    return dict(tensors=tensors, ticks=total, vision_segments=segments, episodes=spans,
                source_members=["clip0", "clip1"])


def test_an_episode_ends_at_its_answer_and_hides_the_assistant_audio():
    payload = conversation()
    second = episode_spans(payload)[1]
    batch, reference = answer_case(payload, second, PAD)
    assert reference == LETTER + 1
    assert batch["text_target"].shape == (1, 51)  # Through the answer's first tick, no further.
    assert int(batch["text_target"][0, -2]) == RESPONSE
    assert batch["env_mel"].shape[-1] == 51 * 8
    assert float(batch["env_mel"][0, 0, 0]) == 60 * 8  # The second episode's own audio.
    assert bool((batch["self_mel"] == SILENT_MEL).all())
    assert batch["system_prompt_input_ids"].tolist() == [[1, 2, 3]]
    # The second clip's images, on its own clock: an image at tick 0, none after the clip.
    assert float(batch["vision_features"][0, 0, 0]) == 2.0
    assert not bool(batch["vision_mask"][0, 25:].any())


def test_released_files_without_an_episode_list_use_their_video_segments():
    payload = conversation()
    del payload["episodes"]
    spans = episode_spans(payload)
    assert [span["id"] for span in spans] == ["clip0", "clip1"]
    assert spans[1]["start_tick"] == 60 and spans[1]["scene_ms"] == 2000.0


def test_conditions_remove_only_the_named_input():
    payload = conversation()
    first, second = (answer_case(payload, span, PAD)[0] for span in episode_spans(payload))
    hidden = apply_condition(first, "padding", 2000.0)
    assert not bool(hidden["vision_mask"].any()) and float(hidden["vision_features"].abs().sum()) == 0
    assert torch.equal(hidden["env_mel"], first["env_mel"])
    muted = apply_condition(first, "scene_audio_muted", 2000.0)
    assert bool((muted["env_mel"][..., :202] == SILENT_MEL).all())
    assert torch.equal(muted["env_mel"][..., 202:], first["env_mel"][..., 202:])  # The question stays.
    assert torch.equal(muted["vision_features"], first["vision_features"])
    neither = apply_condition(first, "neither", 2000.0)
    assert not bool(neither["vision_mask"].any()) and float(neither["env_mel"][0, 0, 0]) == SILENT_MEL
    swapped = apply_condition(first, "mismatched", 2000.0, donor=second)
    assert torch.equal(swapped["vision_mask"], first["vision_mask"])
    assert float(swapped["vision_features"][0, 0, 0]) == 2.0  # The other clip's image.
    assert float(first["vision_features"][0, 0, 0]) == 1.0  # The original batch is unchanged.
    with pytest.raises(ValueError, match="another episode"):
        apply_condition(first, "mismatched", 2000.0)


def test_summary_counts_and_paired_test():
    def row(identity, condition, choice, reference="A", early=None):
        return dict(id=identity, source="avqa_test", condition=condition, choice=choice,
                    reference=reference, top_token_is_reference=choice == reference,
                    response_predicted=True, responds_early_at=early, ticks=300)

    # Two episodes respond before the question ends, so their right letter does not count.
    # A third responds one tick before the reference RESPONSE (tick 298), which is harmless.
    rows = [row(f"e{i}", "correct", "A", early=[100, 100, 297][i] if i < 3 else None)
            for i in range(10)]
    rows += [row(f"e{i}", "padding", "A" if i < 4 else "B") for i in range(10)]
    summary = summarize(rows)["avqa_test"]
    assert summary["correct"]["accuracy"] == 1.0 and summary["padding"]["correct"] == 4
    assert summary["correct"]["correct_end_to_end"] == 8
    assert summary["correct"]["responds_early"] == pytest.approx(0.2)
    paired = summary["padding"]["against_correct_inputs"]
    assert paired["right_only_with_correct_inputs"] == 6
    assert paired["right_only_with_this_condition"] == 0
    assert paired["accuracy_difference"] == pytest.approx(-0.6)
    assert paired["p_value"] == pytest.approx(2 / 2**6)
    assert mcnemar(0, 0) == 1.0 and mcnemar(5, 5) == 1.0
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)

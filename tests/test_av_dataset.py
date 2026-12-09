"""Check audiovisual episode planning, the tensor layout, and dataset merging."""

from collections import Counter
import hashlib
import json
import math
from types import SimpleNamespace

import av
import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor

from scripts.av_dataset.build import (
    TAIL_TICKS,
    assemble_episode,
    check_episodes,
    checked_episodes,
    make_payload,
    pack_episodes,
    read_clip_audio,
    read_episodes,
    read_progress,
)
from scripts.av_dataset.download import ANNOTATIONS, fetch, fetch_annotations, open_url
from scripts.av_dataset.merge import merge
from scripts.av_dataset.plan import plan, release_sources, source_video, write_plan
from scripts.av_dataset.synthesize import synthesize
from scripts.prepare_audio_dataset import BOS, EOS, INTERRUPT, RESPONSE
from scripts.prepare_avqa import sample_images
from scripts.prepared_dataset import load_prepared_manifest
from scripts.xl_data import chunk_tensors

PAD = 151700


def annotations(count=80):
    rows = []
    for index in range(count):
        rows.append(dict(
            id=index, video_name=f"video{index:03d}_{index % 7 * 10:06d}", video_id=index,
            question_text=f"What is sounding in clip {index}?",
            multi_choice=[f"right {index}", f"wrong a {index}", f"wrong b {index}.", "wrong c"],
            answer=0, question_relation="Both", question_type="Which",
        ))
    # Rows 70-79 are the official test set; row 0 is another moment of a test video.
    test = rows[70:] + [dict(rows[0], id=999, video_name="video000_000090")]
    return rows[:70], test


def make_plan(**changes):
    train, test = annotations()
    settings = dict(avqa=dict(train=40, probe=8), match=dict(train=40, probe=8), seed=3)
    settings.update(changes)
    return plan(train, test, **settings)


def test_plan_keeps_test_and_splits_apart():
    episodes = make_plan()
    groups = {split: {group for row in episodes if row["split"] == split for group in row["groups"]}
              for split in ("train", "probe")}
    assert not groups["train"] & groups["probe"]
    test_sources = {f"video{index:03d}" for index in range(70, 80)} | {"video000"}
    assert not (groups["train"] | groups["probe"]) & test_sources
    assert Counter((row["split"], row["source"]) for row in episodes) == {
        ("train", "avqa_shuffled"): 40, ("train", "av_match"): 40,
        ("probe", "avqa_shuffled"): 8, ("probe", "av_match"): 8,
    }
    assert make_plan() == episodes  # Same seed, same plan.
    assert make_plan(seed=4) != episodes


def test_shuffled_options_keep_the_right_answer():
    letters = Counter()
    for row in make_plan():
        if row["source"] != "avqa_shuffled":
            continue
        label = row["label"]
        letter, wording = row["assistant_text"].split(". ", 1)
        assert "ABCD".index(letter) == label["answer"]
        assert wording.startswith("right ") and wording == label["choices"][label["answer"]]
        assert f"Choices: A. {label['choices'][0]} B. {label['choices'][1]} C. " in row["user_text"]
        assert row["user_text"].startswith("Listen to the preceding audio. What is sounding")
        assert row["user_text"].endswith("Do not say anything else.")
        assert sorted(label["option_order"]) == [0, 1, 2, 3]
        letters[letter] += 1
    assert len(letters) == 4  # The correct option is not tied to one letter.


def test_dropout_only_in_training_and_never_both_inputs():
    episodes = make_plan(video_dropout=0.3, scene_mute=0.3)
    avqa = [row for row in episodes if row["source"] == "avqa_shuffled"]
    assert all(row["video"] or row["scene_audio"] for row in avqa)
    assert all(row["video"] and row["scene_audio"] for row in avqa if row["split"] == "probe")
    training = [row for row in avqa if row["split"] == "train"]
    assert any(not row["video"] for row in training)
    assert any(row["scene_audio"] is None for row in training)
    with pytest.raises(ValueError, match="less than one"):
        make_plan(video_dropout=0.6, scene_mute=0.5)


def test_sound_matching_labels_and_donors():
    matching = [row for row in make_plan() if row["source"] == "av_match"]
    by_split = {split: {row["clip"] for row in matching if row["split"] == split}
                for split in ("train", "probe")}
    for row in matching:
        label = row["label"]
        matched = row["scene_audio"] == row["clip"]
        assert label["matched"] == matched and row["video"]
        assert row["assistant_text"].endswith("Yes" if matched else "No")
        assert row["assistant_text"][0] == "AB"[label["answer"]]
        if not matched:  # Swapped sound comes from another video in the same split.
            assert row["scene_audio"] in by_split[row["split"]]
            assert len(row["groups"]) == 2
    assert sum(row["label"]["matched"] for row in matching) == len(matching) // 2


def test_plan_respects_an_earlier_release(tmp_path):
    train, test = annotations()
    (tmp_path / "train.jsonl").write_text(
        json.dumps(dict(source="avqa", source_members=["video001_000010", "video002_000020"])))
    (tmp_path / "probe.jsonl").write_text(
        json.dumps(dict(source="avqa", source_members=["video003_000030"])) + "\n"
        + json.dumps(dict(source="instructs2s_dynamic")) + "\n")
    earlier = release_sources(tmp_path)
    assert earlier == {"train": {"video001", "video002"}, "probe": {"video003"}}
    episodes = plan(train, test, avqa=dict(train=50, probe=8), match=dict(train=0, probe=8),
                    earlier=earlier)
    used = {split: {source_video(row["clip"].removeprefix("videos/")) for row in episodes
                    if row["split"] == split} for split in ("train", "probe")}
    assert "video003" not in used["train"] | used["probe"]  # Earlier probe stays unseen.
    assert not {"video001", "video002"} & used["probe"]  # New probe clips are new to both.
    with pytest.raises(ValueError, match="training clips"):
        plan(train, test, avqa=dict(train=500, probe=8), match=dict(train=0, probe=0))


def test_written_plan_lists_every_sentence_and_clip(tmp_path):
    episodes = make_plan()
    summary = write_plan(episodes, tmp_path / "plan", dict(seed=3))
    speech = [json.loads(line) for line in (tmp_path / "plan/speech.jsonl").read_text().splitlines()]
    assert {row["path"] for row in speech} == {
        row[key] for row in episodes for key in ("user_audio", "assistant_audio")}
    assert summary["sentences_to_synthesize"] == len(speech)
    clips = set((tmp_path / "plan/clips.txt").read_text().split())
    assert clips == {name for row in episodes for name in (row["clip"], row["scene_audio"]) if name}
    with pytest.raises(FileExistsError):
        write_plan(episodes, tmp_path / "plan", {})


class Tokenizer:
    all_special_ids = [RESPONSE, INTERRUPT]

    def encode(self, text, **kwargs):
        return list(range(100, 100 + len(text.split())))


class Codec:
    def encode(self, waveform):
        return torch.ones(len(waveform) // 1920, 16, dtype=torch.long)


def write_clip(path, seconds, level):
    """A small MP4 with a moving gray image and a tone whose loudness identifies the clip."""
    with av.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=5)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        audio = container.add_stream("aac", rate=48000, layout="mono")
        for index in range(int(seconds * 5)):
            image = np.full((48, 64, 3), 40 + index, dtype=np.uint8)
            for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        time = np.arange(int(seconds * 48000)) / 48000
        tone = (level * np.sin(2 * np.pi * 330 * time)).astype(np.float32)
        for start in range(0, len(tone), 1024):
            block = np.zeros(1024, dtype=np.float32)
            block[: len(tone[start : start + 1024])] = tone[start : start + 1024]
            frame = av.AudioFrame.from_ndarray(block[None], format="fltp", layout="mono")
            frame.sample_rate, frame.pts = 48000, start
            for packet in audio.encode(frame):
                container.mux(packet)
        for stream in (video, audio):
            for packet in stream.encode(None):
                container.mux(packet)


@pytest.fixture
def media(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "speech").mkdir()
    write_clip(tmp_path / "videos/loud_000000.mp4", 3.2, 0.5)
    write_clip(tmp_path / "videos/quiet_000000.mp4", 2.4, 0.05)
    time = np.arange(24000) / 24000
    tone = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    sf.write(tmp_path / "speech/question.wav", np.pad(tone, (2400, 2400)), 24000)
    sf.write(tmp_path / "speech/answer.wav", tone, 24000)
    return tmp_path


def episode_row(**changes):
    row = dict(
        id="one", source="avqa_shuffled", split="train", groups=["loud"],
        clip="videos/loud_000000.mp4", video=True, scene_audio="videos/loud_000000.mp4",
        user_text="Which one? A. cat. B. dog.", user_voice=0, user_audio="speech/question.wav",
        assistant_text="B. dog", assistant_audio="speech/answer.wav", label={},
    )
    row.update(changes)
    return row


def rms(values):
    return float(values.float().pow(2).mean().sqrt())


def test_clip_sound_keeps_its_full_length(media):
    sound = read_clip_audio(media / "videos/loud_000000.mp4")
    assert abs(len(sound) / 24000 - 3.2) < 0.1
    assert 0.25 < rms(sound) < 0.45  # A 0.5-amplitude tone.


def test_episode_layout_matches_the_released_avqa_tensors(media):
    episode = assemble_episode(episode_row(), media, Tokenizer())
    clip_samples = round(episode["scene_ms"] * 24)
    question = math.ceil(clip_samples / 1920)
    event = episode["event"]
    assert event["interrupt"] == question + 6
    assert event["response"] == question + 13 - 1 + 6  # One second of speech is 13 ticks.
    assert event["speech_start"] == event["response"] + 1
    assert event["speech_end"] == event["speech_start"] + 13
    assert episode["ticks"] == event["speech_end"] + TAIL_TICKS
    assert episode["images"] == math.ceil(clip_samples / 24000) == 4
    environment = episode["environment"]
    assert rms(environment[:clip_samples]) > 0.25  # Scene sound first.
    spoken = environment[question * 1920 : (question + 13) * 1920]
    assert 0.1 < rms(spoken) < 0.2  # Then the question, straight after the clip.
    assert rms(environment[(question + 13) * 1920 :]) == 0
    assert rms(episode["assistant"][: event["speech_start"] * 1920]) == 0


def test_muted_and_swapped_scene_sound(media):
    normal = assemble_episode(episode_row(), media, Tokenizer())
    samples = round(normal["scene_ms"] * 24)
    muted = assemble_episode(episode_row(scene_audio=None), media, Tokenizer())
    assert rms(muted["environment"][:samples]) == 0
    assert muted["ticks"] == normal["ticks"] and muted["images"] == 4  # Timing is unchanged.
    swapped = assemble_episode(
        episode_row(scene_audio="videos/quiet_000000.mp4"), media, Tokenizer())
    assert 0.01 < rms(swapped["environment"][: 2 * 24000]) < 0.06  # The quiet clip's sound.
    assert rms(swapped["environment"][int(2.6 * 24000) : samples]) == 0  # Padded, not looped.
    assert swapped["event"] == normal["event"]
    hidden = assemble_episode(episode_row(video=False), media, Tokenizer())
    assert hidden["images"] == 0 and rms(hidden["environment"][:samples]) > 0.25


def test_payload_trains_through_the_chunk_loader(media):
    rows = [episode_row(), episode_row(id="two", video=False), episode_row(id="three")]
    episodes = [assemble_episode(row, media, Tokenizer()) for row in rows]
    processor = SimpleNamespace(
        tokenizer=Tokenizer(),
        feature_extractor=WhisperFeatureExtractor(
            feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400),
    )
    encoded = []

    def encode_frames(episode):
        images, _ = sample_images(media / episode["clip"], episode["images"])
        encoded.append(len(images))
        return torch.ones(len(images), 12, 4), [torch.ones(len(images), 12, 4)] * 3

    blank = (torch.ones(1, 12, 4), [torch.ones(1, 12, 4)] * 3)
    payload = make_payload(episodes, processor, Codec(), encode_frames, PAD, blank)
    assert encoded == [4, 4]  # The episode without video is never encoded.
    batch, ticks = payload["tensors"], episodes[0]["ticks"]
    text, codec0 = batch["text_target"][0], batch["codec_target"][0, :, 0]
    assert int((text == RESPONSE).sum()) == int((codec0 == BOS).sum()) == 3
    assert int((codec0 == EOS).sum()) == 3
    # Every INTERRUPT target carries class 1 and nothing else does, as the model requires.
    assert torch.equal(batch["interrupt_end_weight_class"][0] > 0, text == INTERRUPT)
    assert [span["id"] for span in payload["episodes"]] == ["one", "two", "three"]
    assert payload["task"] == "avqa" and len(payload["vision_segments"]) == 2
    chunk = chunk_tensors(payload, 0, 1125, PAD)
    assert int(chunk["frame_mask"].sum()) == payload["ticks"] == 3 * ticks
    visible = chunk["vision_mask"][0]
    scene_ticks = math.ceil(episodes[0]["scene_ms"] / 80)
    assert visible[:12].all() and not visible[scene_ticks:ticks].any()  # Only during the clip.
    assert not visible[ticks : 2 * ticks].any()  # Hidden video: padding for the whole episode.
    assert visible[2 * ticks : 2 * ticks + 12].all()
    # A conversation whose every episode hides its video still loads, with padding only.
    hidden = make_payload(episodes[1:2], processor, Codec(), encode_frames, PAD, blank)
    assert encoded == [4, 4]
    chunk = chunk_tensors(hidden, 0, 1125, PAD)
    assert not chunk["vision_mask"].any() and not chunk["vision_features"].any()
    assert int(chunk["frame_mask"].sum()) == ticks


def test_episode_list_checks(media):
    path = media / "episodes.jsonl"

    def write(*rows):
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    write(episode_row())
    assert len(read_episodes(path, media)) == 1
    write(episode_row(), episode_row(id="two", split="probe"))
    with pytest.raises(ValueError, match="both splits"):
        read_episodes(path, media)
    write(episode_row(video=False, scene_audio=None))
    with pytest.raises(ValueError, match="its video, its scene sound"):
        read_episodes(path, media)
    write(episode_row(user_audio="speech/missing.wav"))
    with pytest.raises(FileNotFoundError):
        read_episodes(path, media)


def test_packing_by_split_and_source():
    def rows(count, split, source, ticks=1000):
        return [dict(id=f"{split}-{source}-{index}", split=split, source=source, ticks=ticks)
                for index in range(count)]

    episodes = (rows(21, "train", "avqa_shuffled") + rows(10, "train", "av_match")
                + rows(41, "probe", "avqa_shuffled"))
    groups = pack_episodes(episodes, 9000)
    shape = [(group[0]["split"], group[0]["source"], len(group)) for group in groups]
    assert shape == [
        ("train", "av_match", 10), ("train", "avqa_shuffled", 9), ("train", "avqa_shuffled", 12),
        ("probe", "avqa_shuffled", 10), ("probe", "avqa_shuffled", 10),
        ("probe", "avqa_shuffled", 10), ("probe", "avqa_shuffled", 11),
    ]
    assert sorted(row["id"] for group in groups for row in group) == sorted(
        row["id"] for row in episodes)  # Nothing repeated or dropped.
    with pytest.raises(ValueError, match="too few episodes"):
        pack_episodes(rows(20, "probe", "av_match"), 9000)


def prepared_dataset(folder, sources):
    (folder / "prepared").mkdir(parents=True)
    rows = []
    for split, source, count in sources:
        for index in range(count):
            path = folder / "prepared" / f"{source}-{split}-{index}.pt"
            path.write_bytes(f"{folder.name}-{source}-{split}-{index}".encode())
            rows.append(dict(path=f"prepared/{path.name}", source=source, split=split, ticks=9000,
                             bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest = dict(format="d2_omni.dataset.v1", rows=rows, source_pattern=["any"],
                    official_test_used_for_training=False)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def test_merged_manifest_is_accepted_by_the_trainer_loader(tmp_path):
    old = prepared_dataset(tmp_path / "old", [
        ("train", "instructs2s_dynamic", 5), ("probe", "instructs2s_dynamic", 4),
        ("train", "avqa", 4), ("probe", "avqa", 4)])
    new = prepared_dataset(tmp_path / "new", [
        ("train", "avqa_shuffled", 6), ("probe", "avqa_shuffled", 4),
        ("train", "av_match", 4), ("probe", "av_match", 4)])
    pattern = ["instructs2s_dynamic", "avqa_shuffled", "avqa_shuffled", "av_match"]
    manifest = merge([old, new], pattern, tmp_path / "mix.json")
    (tmp_path / "mix.json").write_text(json.dumps(manifest))
    rows = load_prepared_manifest(tmp_path / "mix.json", pattern)
    assert Counter((row["split"], row["source"]) for row in rows) == {
        ("train", "instructs2s_dynamic"): 5, ("train", "avqa_shuffled"): 6, ("train", "av_match"): 4,
        ("probe", "instructs2s_dynamic"): 4, ("probe", "avqa_shuffled"): 4, ("probe", "av_match"): 4,
    }  # The earlier "avqa" rows are left out because the pattern does not name them.
    probes = [row["source"] for row in rows if row["split"] == "probe"]
    assert all(len(set(probes[start : start + 4])) == 1 for start in range(0, len(probes), 4))
    with pytest.raises(ValueError, match="at least four training"):
        merge([old, new], ["instructs2s_dynamic", "missing"], tmp_path / "mix2.json")
    with pytest.raises(ValueError, match="folder that contains"):
        merge([old, new], pattern, tmp_path / "new" / "mix.json")


def test_unusable_clips_are_skipped_not_fatal(media):
    with av.open(str(media / "videos/silent_000000.mp4"), "w") as container:  # No sound track.
        video = container.add_stream("libx264", rate=5)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        for index in range(10):
            image = np.full((48, 64, 3), index, dtype=np.uint8)
            for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
    (media / "videos/broken_000000.mp4").write_bytes(b"not a video")
    rows = [
        episode_row(),
        episode_row(id="silent", clip="videos/silent_000000.mp4",
                    scene_audio="videos/silent_000000.mp4"),
        episode_row(id="broken-donor", scene_audio="videos/broken_000000.mp4"),
    ]
    usable, skipped = check_episodes(rows, media, Tokenizer(), sample_images)
    assert [row["id"] for row in usable] == ["one"]
    assert "environment" not in usable[0]  # Audio is not kept while planning conversations.
    assert [row["id"] for row in skipped] == ["silent", "broken-donor"]
    assert "no sound track" in skipped[0]["error"]


def test_download_waits_when_the_server_limits_requests(monkeypatch):
    import email.message
    import urllib.error

    headers = email.message.Message()
    headers["RateLimit"] = '"resolvers";r=0;t=42'
    replies = [urllib.error.HTTPError("u", 429, "Too Many Requests", headers, None),
               urllib.error.HTTPError("u", 503, "Busy", email.message.Message(), None),
               "opened"]

    def urlopen(request, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    waits = []
    assert open_url("https://example.invalid/file", wait=waits.append) == "opened"
    assert waits == [43, 31]  # The reported reset time, then a growing default.
    replies[:] = [urllib.error.HTTPError("u", 404, "Not Found", headers, None)]
    with pytest.raises(urllib.error.HTTPError):
        open_url("https://example.invalid/file", wait=waits.append)


def test_download_checks_size_and_checksum_and_resumes(tmp_path):
    content = b"clip bytes"
    listing = dict(repository="owner/name", revision="abc", files=[
        dict(path="videos/a_000001.mp4", size=len(content),
             sha256=hashlib.sha256(content).hexdigest()),
        dict(path="videos/b_000002.mp4", size=len(content), sha256="0" * 64),
    ])
    urls = []

    def read(url):
        urls.append(url)
        yield content

    result = fetch(listing, ["videos/a_000001.mp4"], tmp_path, read=read)
    assert result == dict(downloaded=1, reused=0, failed=[])
    assert urls == ["https://huggingface.co/datasets/owner/name/resolve/abc/videos/a_000001.mp4"]
    assert (tmp_path / "videos/a_000001.mp4").read_bytes() == content
    assert fetch(listing, ["videos/a_000001.mp4"], tmp_path, read=read)["reused"] == 1
    failed = fetch(listing, ["videos/b_000002.mp4"], tmp_path, read=read)["failed"]
    assert len(failed) == 1 and "checksum" in failed[0]["error"]
    assert not list((tmp_path / "videos").glob("b_*"))  # No partial or wrong file is left.
    with pytest.raises(ValueError, match="not in the mirror"):
        fetch(listing, ["videos/missing.mp4"], tmp_path, read=read)


def test_speech_uses_the_planned_voices_and_resumes(tmp_path):
    rows = [
        dict(path="speech/user/q.wav", role="user", voice=1, text="Which one? A. cat. B. dog."),
        dict(path="speech/assistant/a.wav", role="assistant", voice=0, text="B. dog"),
    ]
    spoken = []

    def speak(text, voice):
        spoken.append((text, voice))
        return np.full(12000, 0.1, dtype=np.float32)

    result = synthesize(rows, tmp_path, speak, "answer-voice", ["first", "second"])
    assert spoken == [(rows[0]["text"], "second"), (rows[1]["text"], "answer-voice")]
    assert result["written"] == 2 and result["seconds"] == 1.0
    samples, rate = sf.read(tmp_path / "speech/user/q.wav")
    assert rate == 24000 and len(samples) == 12000
    assert synthesize(rows, tmp_path, speak, "answer-voice", ["first", "second"])["reused"] == 2
    with pytest.raises(ValueError, match="at least 2"):
        synthesize(rows, tmp_path / "other", speak, "answer-voice", ["only-one"])
    with pytest.raises(ValueError, match="Unusable speech"):
        synthesize(rows[1:], tmp_path / "empty", lambda text, voice: np.zeros(0), "v", [])


def test_annotations_must_match_the_official_files(tmp_path):
    with pytest.raises(ValueError, match="differs from the official"):
        fetch_annotations(tmp_path, read=lambda url: iter([b"something else"]))
    assert not list(tmp_path.iterdir()) and set(ANNOTATIONS) == {"train_qa.json", "val_qa.json"}


def test_an_interrupted_build_continues_only_with_the_same_plan(tmp_path):
    assert read_progress(tmp_path, "plan-a") == {}
    record = dict(path="prepared/av_match-train-000000.pt", ticks=9000)
    with (tmp_path / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(members=["match-a", "match-b"], record=record)) + "\n")
    # A parallel shard writes its own file and sees what the others finished.
    finished = read_progress(tmp_path, "plan-a", "progress-001-of-004.jsonl")
    assert finished[record["path"]] == dict(members=["match-a", "match-b"], record=record)
    assert (tmp_path / "progress-001-of-004.jsonl").exists()
    with pytest.raises(ValueError, match="episode list changed"):
        read_progress(tmp_path, "plan-b")


def test_the_media_check_is_saved_and_reused(tmp_path):
    calls = []

    def check():
        calls.append(1)
        return [dict(id="a", ticks=10)], [dict(id="b", error="no sound")]

    path = tmp_path / "checked.json"
    first = checked_episodes(path, "plan-a", check)
    assert checked_episodes(path, "plan-a", check) == first and len(calls) == 1
    with pytest.raises(ValueError, match="episode list changed"):
        checked_episodes(path, "plan-b", check)


def test_official_test_plan_keeps_the_official_order_and_leaves_out_trained_videos():
    from scripts.av_dataset.plan_test import plan_test

    _, test = annotations()
    available = {row["video_name"]: f"{row['video_name']}.mp4" for row in test}
    episodes = plan_test(test, available=available, excluded={"video075"}, seed=3)
    questions = [row for row in episodes if row["source"] == "avqa_test"]
    matches = [row for row in episodes if row["source"] == "match_test"]
    assert {row["split"] for row in episodes} == {"test"}
    assert len(questions) == 10 and len(matches) == 10  # 11 test rows, one left out.
    assert not any("video075" in row["groups"] for row in episodes)
    for row in questions:
        assert row["label"]["option_order"] == [0, 1, 2, 3]
        assert row["assistant_text"].startswith("A. right ")
        assert row["video"] and row["scene_audio"] == row["clip"]
    assert sum(row["label"]["matched"] for row in matches) == 5
    for row in matches:
        swapped = row["scene_audio"] != row["clip"]
        assert swapped == (not row["label"]["matched"])
        assert len(row["groups"]) == (2 if swapped else 1)  # A donor is another source video.
    assert len({row["id"] for row in episodes}) == len(episodes)


def test_each_test_episode_is_packed_alone():
    episodes = [dict(id=f"t{index}", split="test", source="avqa_test", ticks=400)
                for index in range(3)]
    episodes += [dict(id=f"p{index}", split="train", source="av_match", ticks=5000)
                 for index in range(2)]
    groups = pack_episodes(episodes, 9000)
    assert [[row["id"] for row in group] for group in groups] == [
        ["t0"], ["t1"], ["t2"], ["p0", "p1"]]


def test_daily_omni_plan_keeps_the_official_options_and_answer(tmp_path):
    from scripts.av_dataset.plan_dailyomni import plan_dailyomni, speakable

    rows = [
        dict(Question="What happens after the bell rings?",
             Choice=["A. A dog barks → A door opens", "B. Rain", "C. Music", "D. Silence"],
             Answer="A", video_id="vid1", Type="Event Sequence", video_duration="30s"),
        dict(Question="Where is it?", Choice=["A. x", "B. y", "C. z", "D. w"],
             Answer="D", video_id="missing", Type="Inference", video_duration="60s"),
    ]
    episodes = plan_dailyomni(rows, available={"vid1": "videos/vid1.mp4"})
    assert len(episodes) == 1
    row = episodes[0]
    assert row["source"] == "dailyomni" and row["split"] == "test" and row["video"]
    assert row["clip"] == row["scene_audio"] == "videos/vid1.mp4"
    assert row["assistant_text"] == "A. A dog barks then A door opens"
    assert "A. A dog barks then A door opens B. Rain C. Music D. Silence" in row["user_text"]
    assert row["label"]["answer"] == 0 and row["label"]["question_type"] == "Event Sequence"
    assert speakable("C) left->right") == "left then right"
    write_plan(episodes, tmp_path / "plan", {}, exist_ok=False)
    with pytest.raises(FileExistsError):
        write_plan(episodes, tmp_path / "plan", {}, exist_ok=True)

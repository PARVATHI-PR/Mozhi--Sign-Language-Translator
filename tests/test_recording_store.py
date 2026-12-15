import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recording_store import RecordingStore, clip_quality, load_vocabulary, safe_name  # noqa: E402


def clip(frames=20, hand_frames=20):
    x = np.zeros((frames, 258), dtype=np.float32)
    x[:, 126:] = 0.5
    x[:hand_frames, :63] = 0.4
    return x


def test_safe_name():
    assert safe_name("Comb your hair!") == "comb-your-hair"
    with pytest.raises(ValueError):
        safe_name("!!!")


def test_load_vocabulary_text_and_json(tmp_path):
    t = tmp_path / "v.txt"
    t.write_text("# phrases\nhello\n\nthank you\n", encoding="utf-8")
    assert load_vocabulary(t) == ["hello", "thank you"]
    j = tmp_path / "v.json"
    j.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    assert load_vocabulary(j) == ["a", "b"]
    t.write_text("a\na\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_vocabulary(t)


def test_clip_quality():
    assert clip_quality(clip())[0]
    assert not clip_quality(clip(frames=3, hand_frames=3))[0]
    assert not clip_quality(clip(hand_frames=2))[0]
    assert not clip_quality(np.zeros((20, 100)))[0]


def test_save_count_and_delete(tmp_path):
    store = RecordingStore(tmp_path, "Signer A")
    r1 = store.save("comb your hair", clip(), 12.0)
    r2 = store.save("comb your hair", clip(), 12.0)
    assert r1["id"] == "signer-a_comb-your-hair_001" and r2["id"].endswith("_002")
    assert r1["signer_id"] == "signer-a" and np.load(r1["features"]).shape == (20, 258)
    assert store.counts()["comb your hair"] == 2
    assert store.delete(r1["id"]) and not Path(r1["features"]).exists()
    assert [r["id"] for r in store.rows()] == [r2["id"]]
    # a deleted id becomes free again; the remaining clip keeps its id
    assert store.next_clip_id("comb your hair").endswith("_001")


def test_manifest_counts_per_signer(tmp_path):
    a, b = RecordingStore(tmp_path, "a"), RecordingStore(tmp_path, "b")
    a.save("hello", clip(), 12.0)
    b.save("hello", clip(), 12.0)
    assert a.counts()["hello"] == 1
    assert a.counts(signer_only=False)["hello"] == 2


def test_rejects_bad_clip(tmp_path):
    with pytest.raises(ValueError):
        RecordingStore(tmp_path, "a").save("hello", clip(hand_frames=1), 12.0)

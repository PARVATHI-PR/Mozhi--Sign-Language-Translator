import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text_to_sign import build_index, normalize, text_to_sign  # noqa: E402


def make_corpus(tmp: Path) -> Path:
    corpus = tmp / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
    for phrase in ("How are you", "do not worry"):
        d = corpus / "Videos_Sentence_Level" / phrase
        d.mkdir(parents=True)
        (d / "a.mp4").write_bytes(b"")
    for word in ("HELLO", "FRIEND"):
        d = corpus / "Frames_Word_Level" / word
        d.mkdir(parents=True)
        (d / "1.jpg").write_bytes(b"")
    return tmp


def test_normalize():
    assert normalize("  How ARE you?! ") == "how are you"


def test_exact_and_fuzzy_phrase(tmp_path):
    index = build_index(make_corpus(tmp_path))
    exact = text_to_sign("How are you?", index)
    assert exact.mode == "phrase" and exact.matched_phrase == "How are you" and exact.similarity == 1.0
    fuzzy = text_to_sign("do not wory", index)
    assert fuzzy.mode == "phrase" and fuzzy.matched_phrase == "do not worry"


def test_word_fallback_reports_missing(tmp_path):
    index = build_index(make_corpus(tmp_path))
    plan = text_to_sign("hello my friends", index)
    assert plan.mode == "words"
    assert [i["token"] for i in plan.items] == ["hello", "friends"]
    assert plan.missing == ["my"]


def test_nothing_found(tmp_path):
    index = build_index(make_corpus(tmp_path))
    assert text_to_sign("zzz", index).mode == "none"

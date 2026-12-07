import pipeline
from ingest import Chunk, split_text
from store import Hit
from verify import find_quote, normalize


class FakeStore:
    def __init__(self, score):
        self.score = score

    def search(self, query, k):
        chunk = Chunk("doc.txt", 0, "Students receive Rs. 1000 per month under the scheme.")
        return [Hit(chunk, self.score)]


def stub_llm(output):
    return lambda question, hits: output


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(200))
    pieces = split_text(text, 100, 20)
    assert all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces).count("word0") >= 1
    assert pieces[-1].endswith("word199")


def test_split_text_short_input_is_one_chunk():
    assert split_text("one short line", 500, 100) == ["one short line"]


def test_normalize_ignores_case_punctuation_and_spacing():
    assert normalize("Rs.  1000, PER month!") == normalize("rs 1000 per month")


def test_find_quote_accepts_exact_and_rejects_invented_text():
    hits = FakeStore(0.9).search("q", 1)
    assert find_quote("Rs. 1000 per month", hits) == 0
    assert find_quote("Rs. 5000 per month", hits) is None
    assert find_quote("short", hits) is None


def test_pipeline_blocks_below_threshold_without_calling_llm(monkeypatch):
    def boom(question, hits):
        raise AssertionError("llm must not be called")

    monkeypatch.setattr(pipeline, "generate", boom)
    result = pipeline.ask("q", FakeStore(0.5), threshold=0.7)
    assert result.status == "below_threshold"


def test_pipeline_verified(monkeypatch):
    out = {"found": True, "answer": "1000", "source": 1, "quote": "Rs. 1000 per month"}
    monkeypatch.setattr(pipeline, "generate", stub_llm(out))
    result = pipeline.ask("q", FakeStore(0.9), threshold=0.7)
    assert result.status == "verified" and result.quote_hit == 0


def test_pipeline_flags_invented_quote(monkeypatch):
    out = {"found": True, "answer": "5000", "source": 1, "quote": "students receive Rs. 5000 per month"}
    monkeypatch.setattr(pipeline, "generate", stub_llm(out))
    result = pipeline.ask("q", FakeStore(0.9), threshold=0.7)
    assert result.status == "unverified"


def test_pipeline_model_declines(monkeypatch):
    out = {"found": False, "answer": "", "source": None, "quote": ""}
    monkeypatch.setattr(pipeline, "generate", stub_llm(out))
    result = pipeline.ask("q", FakeStore(0.9), threshold=0.7)
    assert result.status == "declined_by_model"

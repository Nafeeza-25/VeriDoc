from dataclasses import dataclass, field

import config
from llm import generate
from verify import find_quote


@dataclass
class Result:
    question: str
    answer: str
    status: str
    top_score: float
    hits: list = field(default_factory=list)
    quote: str = ""
    quote_hit: int = -1


def ask(question, store, threshold=config.THRESHOLD, k=config.TOP_K):
    hits = store.search(question, k)
    top = hits[0].score
    if top < threshold:
        return Result(question, config.REFUSAL, "below_threshold", top, hits)
    out = generate(question, hits)
    if not out["found"]:
        return Result(question, config.REFUSAL, "declined_by_model", top, hits)
    cited = out["source"] - 1 if isinstance(out["source"], int) else None
    located = find_quote(out["quote"], hits, cited)
    status = "verified" if located is not None else "unverified"
    return Result(question, out["answer"], status, top, hits, out["quote"], -1 if located is None else located)

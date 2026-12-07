import sys

from pipeline import ask
from store import Store

LABELS = {
    "verified": "VERIFIED: the quote was found in the retrieved text",
    "unverified": "UNVERIFIED: the quote was not found in the retrieved text",
    "below_threshold": "blocked: retrieval score below threshold, LLM not called",
    "declined_by_model": "the LLM found no answer in the retrieved text",
}


def show(result):
    print(f"\n{result.answer}")
    print(f"[{LABELS[result.status]}; top score {result.top_score:.3f}]")
    for i, hit in enumerate(result.hits):
        mark = " <- quote found here" if i == result.quote_hit else ""
        print(f"\n  #{i + 1} {hit.chunk.source} chunk {hit.chunk.index} score {hit.score:.3f}{mark}")
        print("  " + hit.chunk.text.replace("\n", " "))
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    store = Store.build()
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    if questions:
        show(ask(questions[0], store))
        return
    while True:
        question = input("question (blank to quit)> ").strip()
        if not question:
            break
        show(ask(question, store))


if __name__ == "__main__":
    main()

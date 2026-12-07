import argparse
import json
import sys

import config
from store import Store
from verify import normalize

QUESTIONS = config.ROOT / "eval" / "questions.json"
RESULTS = config.ROOT / "eval" / "results"
CONFIGS = ((300, 60), (500, 100), (500, 250), (800, 160))


def load_questions():
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


def contains_evidence(question, hit):
    text = normalize(hit.chunk.text)
    return any(normalize(e) in text for e in question["evidence"])


def retrieval_run(size, overlap):
    store = Store.build(size, overlap)
    rows = []
    for q in load_questions():
        hits = store.search(q["question"], config.TOP_K)
        ranks = [i for i, h in enumerate(hits) if contains_evidence(q, h)]
        rows.append({
            "id": q["id"],
            "lang": q["lang"],
            "answerable": q["answerable"],
            "top_score": hits[0].score,
            "first_hit_rank": ranks[0] + 1 if ranks else None,
        })
    return store, rows


def hit_rates(rows):
    answerable = [r for r in rows if r["answerable"]]
    at1 = sum(r["first_hit_rank"] == 1 for r in answerable)
    at3 = sum(r["first_hit_rank"] is not None for r in answerable)
    return len(answerable), at1, at3


def safe_threshold(rows):
    pos = [r["top_score"] for r in rows if r["answerable"]]
    neg = [r["top_score"] for r in rows if not r["answerable"]]
    floor = min(pos)
    below = [s for s in neg if s < floor]
    threshold = (max(below) + floor) / 2 if below else floor - 0.005
    blocked = sum(s < threshold for s in neg)
    return threshold, blocked, len(neg)


def plot_scores(rows, threshold, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, flag, color, label in ((1, True, "#1b7f4c", "answerable"), (0, False, "#c0392b", "not in documents")):
        group = [r for r in rows if r["answerable"] is flag]
        xs = [r["top_score"] for r in group]
        ys = [y + (i % 5 - 2) * 0.06 for i in range(len(group))]
        ax.scatter(xs, ys, s=70, color=color, alpha=0.85, label=label, edgecolor="white")
        for r, x, yy in zip(group, xs, ys):
            ax.annotate(r["id"], (x, yy), fontsize=6, xytext=(0, 7), textcoords="offset points", ha="center")
    ax.axvline(threshold, color="#34495e", linestyle="--")
    ax.text(threshold, 1.42, f" threshold {threshold:.3f}", fontsize=9, color="#34495e", va="top")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["not in documents", "answerable"])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("top-1 cosine similarity")
    ax.set_title("Same-topic unanswerable questions score as high as answerable ones")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def command_retrieval(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("| chunk size | overlap | chunks | Hit@1 | Hit@3 |")
    print("|---|---|---|---|---|")
    chosen = None
    for size, overlap in CONFIGS:
        store, rows = retrieval_run(size, overlap)
        n, at1, at3 = hit_rates(rows)
        print(f"| {size} | {overlap} | {len(store.chunks)} | {at1}/{n} | {at3}/{n} |")
        (RESULTS / f"retrieval_{size}_ov{overlap}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if (size, overlap) == (config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            chosen = rows
    t, blocked, total = safe_threshold(chosen)
    pos = [r["top_score"] for r in chosen if r["answerable"]]
    neg = [r["top_score"] for r in chosen if not r["answerable"]]
    print(f"answerable top-1 range {min(pos):.3f}-{max(pos):.3f}; unanswerable range {min(neg):.3f}-{max(neg):.3f}")
    print(f"highest threshold that keeps every answerable question: {t:.3f}, blocking {blocked}/{total} unanswerable questions")
    plot_scores(chosen, t, config.ROOT / "docs" / "threshold.png")
    misses = [r["id"] for r in chosen if r["answerable"] and r["first_hit_rank"] is None]
    print("retrieval misses at configured size:", misses)


def command_answers(args):
    from pipeline import ask

    RESULTS.mkdir(parents=True, exist_ok=True)
    store = Store.build(args.size, args.overlap)
    out = []
    for q in load_questions():
        result = ask(q["question"], store, args.threshold)
        out.append({
            "id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "expected": q["expected"],
            "answer": result.answer,
            "status": result.status,
            "top_score": round(result.top_score, 4),
            "quote": result.quote,
            "source": result.hits[result.quote_hit].chunk.source if result.quote_hit >= 0 else None,
        })
        print(q["id"], result.status, "|", result.answer[:90])
    (RESULTS / f"answers_{args.size}_ov{args.overlap}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def cell(text):
    return text.replace("|", "/").replace("\n", " ")


def command_report(args):
    judgments = json.loads((config.ROOT / "eval" / "judgments.json").read_text(encoding="utf-8"))
    rows = json.loads((RESULTS / f"answers_{args.size}_ov{args.overlap}.json").read_text(encoding="utf-8"))
    lines = ["| id | question | answer | status | score | judged |", "|---|---|---|---|---|---|"]
    for r in rows:
        refused = r["status"] in ("below_threshold", "declined_by_model")
        verdict = ("correct (refused)" if refused else "wrong (answered)") if not r["answerable"] else judgments[r["id"]]
        lines.append(f"| {r['id']} | {cell(r['question'])} | {cell(r['answer'])} | {r['status']} | {r['top_score']} | {verdict} |")
    print("\n".join(lines))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("retrieval").set_defaults(func=command_retrieval)
    answers = sub.add_parser("answers")
    answers.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    answers.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    answers.add_argument("--threshold", type=float, default=config.THRESHOLD)
    answers.set_defaults(func=command_answers)
    report = sub.add_parser("report")
    report.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    report.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    report.set_defaults(func=command_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

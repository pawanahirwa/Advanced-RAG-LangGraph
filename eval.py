"""
Evaluate the RAG pipeline in rag.py.

  python eval.py mydoc.pdf golden.jsonl                      # retrieval + gate only (fast)
  python eval.py mydoc.pdf golden.jsonl --judge qwen2.5:7b   # also generation quality

Close the Gradio app first: embedded Qdrant allows only one process at a time.
Note: indexing here replaces whatever PDF the app had indexed.
"""
import argparse, csv, json

import rag   # needs the __main__ guard around demo.launch()


def first_hit_rank(docs, gold_pages):
    for i, d in enumerate(docs, 1):
        if d["page"] in gold_pages:
            return i
    return None


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def judge(model, instruction):
    """Ask a local LLM for a yes/no verdict."""
    resp = rag.ollama.generate(
        model=model,
        prompt=instruction + '\n\nReply only as JSON: {"verdict": "yes"} or {"verdict": "no"}',
        format="json",
        options={"temperature": 0, "num_ctx": 4096},
    )
    try:
        v = str(json.loads(resp["response"])["verdict"]).strip().lower()
    except (ValueError, KeyError, TypeError):
        return None          # unreadable verdict: left out of the average
    return {"yes": 1, "no": 0}.get(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("golden")
    ap.add_argument("--judge", help="Ollama model used to grade answers")
    ap.add_argument("--out", default="eval_results.csv")
    args = ap.parse_args()

    with open(args.golden, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    for c in cases:
        if c["answerable"] and not c.get("gold_pages"):
            raise SystemExit(f"Answerable question without gold_pages: {c['question']}")

    print(f"Indexed {rag.index_pdf(args.pdf)} chunks. Running {len(cases)} questions…")

    rows = []
    for c in cases:
        state = {"question": c["question"], "page_filter": None,
                 "retrieved": [], "reranked": [], "answer": ""}
        state = rag.retrieve_node(state)
        before = list(state["retrieved"])                 # vector-search order
        state = rag.rerank_node(state)
        after = sorted(before, key=lambda d: d["rerank_score"], reverse=True)

        row = {"question": c["question"], "answerable": c["answerable"],
               "top_score": after[0]["rerank_score"] if after else float("-inf")}
        if c["answerable"]:
            gold = set(c["gold_pages"])
            row["rank_vector"] = first_hit_rank(before, gold)
            row["rank_rerank"] = first_hit_rank(after, gold)

        if args.judge:
            route = rag.grade_edge(state)
            node = rag.generate_node if route == "ok" else rag.not_found_node
            state = node(state)
            ans, q = state["answer"], c["question"]
            row["gate"], row["answer"] = route, ans
            row["refused"] = 1 if route == "weak" else judge(
                args.judge,
                f"Question: {q}\nResponse: {ans}\n\nDoes the response say that the "
                "information is not available, instead of answering?")
            if c["answerable"]:
                row["correct"] = judge(
                    args.judge,
                    f"Question: {q}\nReference answer: {c['reference']}\n"
                    f"Response: {ans}\n\nDoes the response agree with the reference "
                    "answer on the key facts?")
                if route == "ok":
                    context = "\n\n".join(d["text"] for d in state["reranked"])
                    row["faithful"] = judge(
                        args.judge,
                        f"Context:\n{context}\n\nResponse: {ans}\n\nIs every claim in "
                        "the response supported by the context?")
        rows.append(row)

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]

    print(f"\n=== Retrieval ({len(yes)} answerable questions) ===")
    print(f"{'':12}{'vector only':>12}{'+ reranker':>12}")
    for name, k in [("Hit@1", 1), (f"Hit@{rag.TOP_K}", rag.TOP_K),
                    (f"Hit@{rag.FETCH_K}", rag.FETCH_K)]:
        a, b = (mean(bool(r[key] and r[key] <= k) for r in yes)
                for key in ("rank_vector", "rank_rerank"))
        print(f"{name:12}{a:12.2f}{b:12.2f}")
    a, b = (mean(1 / r[key] if r[key] else 0 for r in yes)
            for key in ("rank_vector", "rank_rerank"))
    print(f"{'MRR':12}{a:12.2f}{b:12.2f}")

    if yes and no:
        def rates(t):
            return (mean(r["top_score"] >= t for r in yes),    # answerable let through
                    mean(r["top_score"] < t for r in no))      # unanswerable blocked
        s = sorted({r["top_score"] for r in rows if r["top_score"] != float("-inf")})
        # halfway between neighbouring scores, so the floor is not on a boundary
        floors = [rag.SCORE_FLOOR] + [(x + y) / 2 for x, y in zip(s, s[1:])]
        best = max(floors, key=lambda t: sum(rates(t)))
        print(f"\n=== Weak-context gate ({len(no)} unanswerable questions) ===")
        for label, t in [("current", rag.SCORE_FLOOR), ("best on this set", best)]:
            passed, blocked = rates(t)
            print(f"{label:17} SCORE_FLOOR={t:.4f}  answerable passed={passed:.2f}  "
                  f"unanswerable blocked={blocked:.2f}")

    if args.judge:
        def report(label, group, key):
            vals = [r[key] for r in group if r.get(key) is not None]
            print(f"{label:34}{mean(vals):.2f}  (n={len(vals)})")
        print("\n=== Generation ===")
        report("Correctness", yes, "correct")
        report("Faithfulness", yes, "faithful")
        report("Refused when unanswerable", no, "refused")
        report("Wrongly refused when answerable", yes, "refused")

    fields = ["question", "answerable", "top_score", "rank_vector", "rank_rerank",
              "gate", "answer", "refused", "correct", "faithful"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-question details: {args.out}")


if __name__ == "__main__":
    main()

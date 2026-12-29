"""
Evaluate the RAG pipeline in rag.py.

  python eval.py mydoc.pdf golden.jsonl                      # retrieval + gate only (fast)
  python eval.py mydoc.pdf golden.jsonl --judge qwen2.5:7b   # also generation quality

Compare setups by overriding settings from rag.py, for example:
  python eval.py mydoc.pdf golden.jsonl --chunk-size 1000 --top-k 5 --out run2.csv

Close the Gradio app first: embedded Qdrant allows only one process at a time.
Evaluation uses its own collection, so the app's index is left alone.
"""
import argparse, csv, json


def first_hit_rank(docs, gold_pages):
    for i, d in enumerate(docs, 1):
        if d["page"] in gold_pages:
            return i
    return None


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def csv_safe(v):
    """Stop spreadsheets from running a cell as a formula."""
    if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + v
    return v


def judge(client, model, instruction):
    """Ask a local LLM for a yes/no verdict."""
    try:
        resp = client.generate(
            model=model,
            prompt=instruction + '\n\nReply only as JSON: {"verdict": "yes"} or {"verdict": "no"}',
            format="json",
            options={"temperature": 0, "num_ctx": 4096},
        )
        v = str(json.loads(resp["response"])["verdict"]).strip().lower()
    except Exception as err:     # timeout, server error or unreadable verdict
        print(f"  judge gave no verdict ({type(err).__name__}); left out of the average")
        return None
    return {"yes": 1, "no": 0}.get(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("golden")
    ap.add_argument("--judge", help="Ollama model used to grade answers")
    ap.add_argument("--out", default="eval_results.csv")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--chunk-overlap", type=int)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--fetch-k", type=int)
    ap.add_argument("--floor", type=float, help="weak-context score floor")
    ap.add_argument("--llm", help="Ollama model that writes the answers")
    args = ap.parse_args()

    with open(args.golden, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    for c in cases:
        if c["answerable"] and not c.get("gold_pages"):
            raise SystemExit(f"Answerable question without gold_pages: {c['question']}")
        if c["answerable"] and args.judge and not c.get("reference"):
            raise SystemExit(f"--judge needs a reference answer for: {c['question']}")

    # imported late: loading rag loads the models and opens the database
    import rag
    rag.COLLECTION = "eval_docs"          # leave the app's collection alone
    for name, value in [("CHUNK_SIZE", args.chunk_size),
                        ("CHUNK_OVERLAP", args.chunk_overlap),
                        ("TOP_K", args.top_k), ("FETCH_K", args.fetch_k),
                        ("SCORE_FLOOR", args.floor), ("LLM_MODEL", args.llm)]:
        if value is not None:
            setattr(rag, name, value)
    if not 0 <= rag.CHUNK_OVERLAP < rag.CHUNK_SIZE:
        raise SystemExit("Chunk overlap must be at least 0 and smaller than chunk size.")
    client = rag.ollama.Client(timeout=300) if args.judge else None

    n_chunks = rag.index_pdf(args.pdf)
    if n_chunks == 0:
        raise SystemExit("No extractable text in this PDF (is it a scan?). Nothing to evaluate.")
    print(f"Settings: chunk={rag.CHUNK_SIZE}/{rag.CHUNK_OVERLAP} fetch_k={rag.FETCH_K} "
          f"top_k={rag.TOP_K} floor={rag.SCORE_FLOOR} llm={rag.LLM_MODEL}")
    print(f"Indexed {n_chunks} chunks. Running {len(cases)} questions…")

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
                client, args.judge,
                f"Question: {q}\nResponse: {ans}\n\nDoes the response say that the "
                "information is not available, instead of answering?")
            if c["answerable"]:
                row["correct"] = judge(
                    client, args.judge,
                    f"Question: {q}\nReference answer: {c['reference']}\n"
                    f"Response: {ans}\n\nDoes the response agree with the reference "
                    "answer on the key facts?")
            if route == "ok":
                context = "\n\n".join(d["text"] for d in state["reranked"])
                row["faithful"] = judge(
                    client, args.judge,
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
        if s:                                  # also: pass everything, block everything
            floors += [s[0], s[-1] + 1e-6]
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
        report("Faithfulness (all answers)", rows, "faithful")
        report("Refused when unanswerable", no, "refused")
        report("Wrongly refused when answerable", yes, "refused")

    fields = ["question", "answerable", "top_score", "rank_vector", "rank_rerank",
              "gate", "answer", "refused", "correct", "faithful"]
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: csv_safe(v) for k, v in r.items()} for r in rows)
    print(f"\nPer-question details: {args.out}")


if __name__ == "__main__":
    main()

"""
retrieval_eval.py — API-FREE retrieval quality evaluation.

No LLM, no rate limits. Measures whether retrieval pulls chunks from the
correct source paper(s) for each question.

A retrieved chunk is "relevant" if its source paper is in the question's
relevant_papers list. Chunk IDs look like "2004.04906_3", so we match on the
paper prefix.

Metrics (standard IR metrics):
  precision@k : fraction of retrieved chunks that are relevant
  recall@k    : fraction of relevant papers that got at least one chunk retrieved
  mrr         : mean reciprocal rank of the first relevant chunk
  hit@k       : did we retrieve ANY relevant chunk (1/0), averaged

"""

import argparse
import json
from pathlib import Path

from rag import RAGEngine

ROOT     = Path(__file__).parent.parent
EVAL_DIR = ROOT / "data" / "eval"
RESULTS  = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def paper_of(chunk_id: str) -> str:
    """'2004.04906_3' -> '2004.04906'  (paper ids contain one dot, then _idx)."""
    return chunk_id.rsplit("_", 1)[0]


def evaluate_retrieval(mode, k, chunk_size, overlap):
    testset = json.load(open(EVAL_DIR / "testset.json"))
    engine  = RAGEngine(chunk_size=chunk_size, overlap=overlap)

    precisions, recalls, rrs, hits = [], [], [], []

    for item in testset:
        relevant = set(item["relevant_papers"])
        hits_ids = engine.retrieve(item["question"], k=k, mode=mode)
        retrieved_papers = [paper_of(cid) for _, cid in hits_ids]

        # precision@k : relevant retrieved / k
        rel_flags = [1 if p in relevant else 0 for p in retrieved_papers]
        precisions.append(sum(rel_flags) / len(rel_flags) if rel_flags else 0)

        # recall@k : how many of the relevant papers were hit at least once
        found = relevant.intersection(retrieved_papers)
        recalls.append(len(found) / len(relevant) if relevant else 0)

        # MRR : 1 / rank of first relevant chunk
        rr = 0.0
        for rank, flag in enumerate(rel_flags, start=1):
            if flag:
                rr = 1.0 / rank
                break
        rrs.append(rr)

        # hit@k
        hits.append(1 if found else 0)

    scores = {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k":    sum(recalls) / len(recalls),
        "mrr":            sum(rrs) / len(rrs),
        "hit_at_k":       sum(hits) / len(hits),
        "config": {"mode": mode, "k": k, "chunk_size": chunk_size, "overlap": overlap},
    }

    out_file = RESULTS / f"retrieval_{mode}_k{k}_cs{chunk_size}.json"
    json.dump(scores, open(out_file, "w"), indent=2)

    print(f"\n=== Retrieval ({mode}, k={k}, cs={chunk_size}) ===")
    for key, val in scores.items():
        if isinstance(val, float):
            print(f"  {key:<16}: {val:.4f}")
    print(f"Saved -> {out_file.name}")
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid", "rerank"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    args = ap.parse_args()
    evaluate_retrieval(args.mode, args.k, args.chunk_size, args.overlap)

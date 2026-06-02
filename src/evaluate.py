"""
evaluate.py — RAGAS evaluation harness (Groq-powered judge).

Measures 4 metrics split into retrieval vs generation:
  RETRIEVAL : context_precision, context_recall
  GENERATION: faithfulness, answer_correctness

Test set: data/eval/testset.json
"""

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from rag import RAGEngine

ROOT     = Path(__file__).parent.parent
EVAL_DIR = ROOT / "data" / "eval"
RESULTS  = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def get_ragas_llm_and_embeddings():
    """Point RAGAS at Gemini (LLM) + local HF embeddings, not OpenAI."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.0,
                                 google_api_key=os.environ["GEMINI_API_KEY"])
    emb = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(emb)


def run_eval(mode, k, chunk_size, overlap):
    testset = json.load(open(EVAL_DIR / "testset.json"))
    engine  = RAGEngine(chunk_size=chunk_size, overlap=overlap)

    questions, answers, contexts, gts, latencies = [], [], [], [], []

    print(f"Running RAG on {len(testset)} questions (mode={mode}, k={k}) ...")
    for item in testset:
        t0  = time.time()
        out = engine.answer(item["question"], k=k, mode=mode)
        latencies.append(time.time() - t0)
        time.sleep(7)  # stay under 10 req/min for generation
        questions.append(item["question"])
        answers.append(out["answer"])
        contexts.append(out["contexts"])
        gts.append(item["ground_truth"])

    # ── RAGAS ─────────────────────────────────────────────────────────────────
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (context_precision, context_recall,
                                faithfulness, answer_correctness)

    ragas_llm, ragas_emb = get_ragas_llm_and_embeddings()

    ds = Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": gts,
    })

    from ragas.run_config import RunConfig
    # Throttle hard for free-tier rate limits: 1 worker, slow, lots of retries
    run_config = RunConfig(max_workers=1, max_retries=10, max_wait=120, timeout=180)

    result = evaluate(
        ds,
        metrics=[context_precision, context_recall, faithfulness, answer_correctness],
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=run_config,
    )

    df     = result.to_pandas()
    scores = {
        "context_precision":  float(df["context_precision"].mean()),
        "context_recall":     float(df["context_recall"].mean()),
        "faithfulness":       float(df["faithfulness"].mean()),
        "answer_correctness": float(df["answer_correctness"].mean()),
        "avg_latency_s":      sum(latencies) / len(latencies),
    }
    scores["config"] = {"mode": mode, "k": k, "chunk_size": chunk_size, "overlap": overlap}

    out_file = RESULTS / f"eval_{mode}_k{k}_cs{chunk_size}.json"
    json.dump(scores, open(out_file, "w"), indent=2)

    print(f"\n=== Results ({mode}, k={k}, cs={chunk_size}) ===")
    for key, val in scores.items():
        if isinstance(val, float):
            print(f"  {key:<22}: {val:.4f}")
    print(f"\nSaved -> {out_file.name}")
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid", "rerank"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    args = ap.parse_args()
    run_eval(args.mode, args.k, args.chunk_size, args.overlap)
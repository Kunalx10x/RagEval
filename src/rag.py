"""
rag.py — The core RAG engine.

Supports three retrieval modes (toggled for the ablation study):
  - dense  : embedding similarity only
  - hybrid : dense + BM25 (sparse), scores combined
  - rerank : hybrid retrieve top-N, then cross-encoder rerank to top-k

"""

import os
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from rank_bm25 import BM25Okapi

from dotenv import load_dotenv
load_dotenv()

ROOT       = Path(__file__).parent.parent
CHUNKS_DIR = ROOT / "data" / "chunks"


class RAGEngine:
    def __init__(self, chunk_size=512, overlap=64,
                 embed_model="BAAI/bge-base-en-v1.5",
                 rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.coll_name = f"rag_cs{chunk_size}_ov{overlap}"
        self.embedder  = SentenceTransformer(embed_model)

        client    = chromadb.PersistentClient(path=str(CHUNKS_DIR / "chroma"))
        self.coll = client.get_collection(self.coll_name)

        # load chunk texts for BM25
        chunks_file = CHUNKS_DIR / f"chunks_cs{chunk_size}_ov{overlap}.json"
        self.chunks = json.load(open(chunks_file))
        self.texts  = [c["text"] for c in self.chunks]
        self.ids    = [c["id"] for c in self.chunks]
        self.bm25   = BM25Okapi([t.lower().split() for t in self.texts])

        # lazy reranker
        self._rerank_model_name = rerank_model
        self._reranker = None

    # ── retrieval methods ────────────────────────────────────────────────────
    def _dense(self, query, k):
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        res   = self.coll.query(query_embeddings=[q_emb.tolist()], n_results=k)
        return list(zip(res["documents"][0], res["ids"][0]))

    def _bm25(self, query, k):
        scores = self.bm25.get_scores(query.lower().split())
        top    = np.argsort(scores)[::-1][:k]
        return [(self.texts[i], self.ids[i]) for i in top]

    def _hybrid(self, query, k, pool=20):
        # gather candidates from both, dedupe, score by combined rank
        dense = self._dense(query, pool)
        bm25  = self._bm25(query, pool)
        rank  = {}
        for r, (_, cid) in enumerate(dense):
            rank[cid] = rank.get(cid, 0) + 1.0 / (r + 60)   # reciprocal rank fusion
        for r, (_, cid) in enumerate(bm25):
            rank[cid] = rank.get(cid, 0) + 1.0 / (r + 60)
        id2text = {cid: t for t, cid in dense + bm25}
        top     = sorted(rank, key=rank.get, reverse=True)[:k]
        return [(id2text[c], c) for c in top]

    def _rerank(self, query, k, pool=40):
        if self._reranker is None:
            self._reranker = CrossEncoder(self._rerank_model_name)
        cand   = self._hybrid(query, pool)
        pairs  = [[query, t] for t, _ in cand]
        scores = self._reranker.predict(pairs)
        order  = np.argsort(scores)[::-1][:k]
        return [cand[i] for i in order]

    def retrieve(self, query, k=5, mode="dense"):
        if mode == "dense":  return self._dense(query, k)
        if mode == "hybrid": return self._hybrid(query, k)
        if mode == "rerank": return self._rerank(query, k)
        raise ValueError(mode)

    # ── generation ────────────────────────────────────────────────────────────
    def generate(self, query, contexts):
        ctx = "\n\n".join(f"[{i+1}] {t}" for i, (t, _) in enumerate(contexts))
        prompt = (
            "Answer the question using ONLY the context below. "
            "If the context doesn't contain the answer, say so.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {query}\n\nAnswer:"
        )
        return self._call_llm(prompt)

    def _call_llm(self, prompt, max_retries=6):
        import time
        import google.generativeai as genai
        from google.api_core.exceptions import ResourceExhausted
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        model = genai.GenerativeModel("gemini-2.0-flash")
        for attempt in range(max_retries):
            try:
                resp = model.generate_content(
                    prompt,
                    generation_config={"temperature": 0.0, "max_output_tokens": 512},
                )
                return resp.text
            except ResourceExhausted:
                wait = 15 * (attempt + 1)  # 15s, 30s, 45s ...
                print(f"    [rate limit] waiting {wait}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
        raise RuntimeError("Rate limit retries exhausted")

    def answer(self, query, k=5, mode="dense"):
        contexts = self.retrieve(query, k=k, mode=mode)
        answer   = self.generate(query, contexts)
        return {"answer": answer, "contexts": [t for t, _ in contexts],
                "context_ids": [cid for _, cid in contexts]}
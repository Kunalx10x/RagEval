# 🔍 RagEval — RAG over RAG Papers, with Real Evaluation

A retrieval-augmented generation system built over 15 foundational RAG/LLM papers —
with a full **retrieval evaluation harness** and **ablation study**, not just a demo.

Most RAG projects stop at "it answers questions." This one **measures retrieval
quality systematically** and tests what improves it, reproducing the methodology of
*Enhancing RAG: A Study of Best Practices* (arXiv:2501.07391) on a custom corpus.

![Ablation Summary](results/plots/ablation_summary.png)

---

## What Makes This Different

| Typical student RAG project | RagEval |
|---|---|
| Wire up LangChain, demo a chatbot | Retrieve→generate pipeline built from components |
| "It works!" | Quantified: precision@k, recall@k, MRR, hit@k |
| One fixed config | Ablation across retrieval mode, chunk size, top-k |
| No numbers | 30-question test set, full results table + plots |

---

## Architecture

```
Ingestion:  arXiv PDFs → extract → chunk → embed (bge) → ChromaDB
Retrieval:  dense (embeddings) | hybrid (dense + BM25 via RRF) | rerank (cross-encoder)
Generation: Gemini, grounded prompt (answer ONLY from retrieved context)
Evaluation: API-free retrieval metrics over a 30-question, paper-tagged test set
```

**Corpus:** 15 foundational papers — original RAG, RAGAS, DPR, REALM, FiD, HyDE,
Self-RAG, RAPTOR, query rewriting, the RAG survey, the best-practices study, plus
BERT / T5 / GPT-3 as backbone references.

---

## Evaluation Methodology

Retrieval quality is measured **without an LLM judge** — fast, free, and fully
reproducible. Each of the 30 test questions is tagged with the paper(s) that
actually contain its answer. A retrieved chunk counts as relevant if it comes from
a tagged paper (chunk IDs encode their source paper).

**Metrics:**
- **precision@k** — fraction of retrieved chunks that are relevant
- **recall@k** — fraction of relevant papers retrieved at least once
- **MRR** — mean reciprocal rank of the first relevant chunk (ranking quality)
- **hit@k** — did we retrieve any relevant chunk (coverage)

This cleanly separates *did we find the right source* (retrieval) from *did we write
a good answer* (generation), and lets the ablation sweep run instantly.

---

## Key Findings

### A. Retrieval Mode — reranking wins across the board

| Mode | precision@k | recall@k | MRR | hit@k |
|---|---|---|---|---|
| dense | 0.573 | 0.872 | 0.726 | 0.900 |
| hybrid | 0.587 | 0.794 | 0.742 | 0.833 |
| **rerank** | **0.673** | **0.878** | **0.794** | **0.933** |

Cross-encoder reranking (retrieve a pool of 40, re-score, keep top-k) was best on
**every** metric. The reranker jointly encodes query and passage, so it judges
relevance far better than embedding similarity alone. Cost: an extra scoring pass
per query (latency tradeoff documented in the literature, e.g. LiveRAG reports
~1.7s → ~80s at scale).

### B. Chunk Size — smaller chunks rank better

| Chunk | precision@k | recall@k | MRR | hit@k |
|---|---|---|---|---|
| **256** | 0.607 | 0.922 | **0.858** | 0.967 |
| 512 | 0.587 | 0.794 | 0.742 | 0.833 |
| 1024 | 0.580 | 0.928 | 0.732 | 0.967 |

256-token chunks gave the **highest MRR (0.86)** — they rank the correct passage
highest, because each chunk is tightly focused. 1024 matched on recall but ranked
worse (more off-topic text per chunk dilutes relevance). This matches the
best-practices paper: chunk size trades contextual richness against retrieval precision.

### C. Top-k — the classic precision/recall tradeoff

| k | precision@k | recall@k | MRR | hit@k |
|---|---|---|---|---|
| 3 | **0.633** | 0.711 | 0.717 | 0.733 |
| 5 | 0.587 | 0.794 | 0.742 | 0.833 |
| 10 | 0.517 | **0.989** | 0.765 | **1.000** |

A clean monotonic tradeoff. At k=10 the system almost never misses the relevant
paper (hit@k = 1.00) but nearly half the retrieved chunks are noise (precision 0.52).
At k=3 retrieval is cleaner but coverage drops. k=5 is the practical balance.

---

## Takeaways

1. **Reranking is worth it** — best retrieval on every metric, at a latency cost.
2. **Smaller chunks (256) rank better** — higher MRR, which matters most since only
   the top chunks reach the LLM.
3. **Top-k is a precision/recall dial** — tune to the use case (k=3 for precision,
   k=10 for coverage).

Honest note: the corpus is small (15 closely-related papers) and the relevance
definition is strict (exact source paper), which caps absolute precision. The value
here is the controlled methodology and the *relative* findings, which reproduce
published RAG research.

---

## Setup

```bash
conda create -n rageval python=3.10 -y
conda activate rageval
pip install -r requirements.txt
# create .env with:  GEMINI_API_KEY=your_key   (only needed for generation/demo)
```

## Run Order

```bash
# 1. Build knowledge bases (downloads papers, chunks, embeds)
python src/ingest.py --chunk_size 512 --overlap 64 --embed_model BAAI/bge-base-en-v1.5
python src/ingest.py --chunk_size 256 --overlap 64 --embed_model BAAI/bge-base-en-v1.5
python src/ingest.py --chunk_size 1024 --overlap 64 --embed_model BAAI/bge-base-en-v1.5

# 2. Full ablation (API-free, instant)
python src/ablation.py

# 3. Plots
python src/plot_results.py

# 4. (Optional) generation metrics on best config — needs GEMINI_API_KEY
python src/evaluate.py --mode rerank --k 5 --chunk_size 256

# 5. Interactive demo
streamlit run app.py
```

---

## Project Structure

```
RagEval/
├── src/
│   ├── ingest.py          # download + chunk + embed + store
│   ├── rag.py             # dense / hybrid / rerank retrieval + generation
│   ├── retrieval_eval.py  # API-free retrieval metrics
│   ├── ablation.py        # full ablation sweep
│   ├── evaluate.py        # RAGAS generation metrics (optional)
│   └── plot_results.py    # charts
├── data/eval/testset.json # 30 questions, paper-tagged
├── results/               # ablation_results.csv + plots/
├── app.py                 # Streamlit demo
└── requirements.txt
```

## Known Setup Gotcha

RAGAS and recent LangChain versions conflict aggressively. Pinned working set:
`ragas==0.1.21`, `langchain-core==0.2.40`, `langchain-google-genai==1.0.10`.
The retrieval ablation needs none of these — only the optional generation step does.

## License
MIT

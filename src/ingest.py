"""
ingest.py — Build the knowledge base.

Pipeline:
  1. Download a curated list of RAG/LLM papers from arXiv (PDF)
  2. Extract text from each PDF
  3. Split into chunks (configurable size — this is an ablation variable)
  4. Embed chunks with a sentence-transformer
  5. Store in ChromaDB

"""

import argparse
import json
import re
import time
from pathlib import Path

import requests
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import chromadb

ROOT       = Path(__file__).parent.parent
PAPERS_DIR = ROOT / "data" / "papers"
CHUNKS_DIR = ROOT / "data" / "chunks"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# ── Curated arXiv paper IDs — RAG / retrieval / LLM evaluation ────────────────
# These are real, foundational papers in the RAG space.
ARXIV_IDS = [
    "2005.11401",  # RAG: Retrieval-Augmented Generation for Knowledge-Intensive NLP (original)
    "2309.15217",  # RAGAS: Automated Evaluation of RAG
    "2312.10997",  # Retrieval-Augmented Generation for LLMs: A Survey
    "2501.07391",  # Enhancing RAG: A Study of Best Practices
    "2004.04906",  # Dense Passage Retrieval (DPR)
    "2007.01282",  # Leveraging Passage Retrieval with Generative Models (FiD)
    "2002.08909",  # REALM: Retrieval-Augmented Language Model Pre-training
    "2212.10496",  # Precise Zero-Shot Dense Retrieval (HyDE)
    "2310.11511",  # Self-RAG
    "2401.18059",  # RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval
    "2305.14283",  # Query Rewriting for RAG
    "2104.07567",  # Reranking with BERT cross-encoders context
    "1910.10683",  # T5 (foundational seq2seq)
    "1810.04805",  # BERT
    "2005.14165",  # GPT-3 (few-shot learning)
]


def download_arxiv(arxiv_id: str) -> Path:
    """Download a paper PDF from arXiv. Returns local path."""
    out = PAPERS_DIR / f"{arxiv_id}.pdf"
    if out.exists():
        return out
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    print(f"  downloading {arxiv_id} ...")
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    out.write_bytes(r.content)
    time.sleep(2)  # be polite to arXiv
    return out


def extract_text(pdf_path: Path) -> str:
    """Extract raw text from a PDF."""
    doc  = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    # collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    chunk_size and overlap are in WORDS (simple + predictable for ablation).
    """
    words  = text.split()
    chunks = []
    step   = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.split()) >= 20:  # drop tiny trailing chunks
            chunks.append(chunk)
    return chunks


def build(chunk_size: int, overlap: int, embed_model: str):
    print(f"\n=== Ingestion: chunk_size={chunk_size}, overlap={overlap}, model={embed_model} ===\n")

    # 1+2. Download + extract
    all_chunks, metadatas = [], []
    for aid in ARXIV_IDS:
        try:
            pdf  = download_arxiv(aid)
            text = extract_text(pdf)
            chs  = chunk_text(text, chunk_size, overlap)
            for j, c in enumerate(chs):
                all_chunks.append(c)
                metadatas.append({"paper": aid, "chunk_idx": j})
            print(f"  {aid}: {len(chs)} chunks")
        except Exception as e:
            print(f"  [SKIP] {aid}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # 3. Embed
    print(f"Embedding with {embed_model} ...")
    model      = SentenceTransformer(embed_model)
    embeddings = model.encode(all_chunks, show_progress_bar=True,
                              batch_size=32, normalize_embeddings=True)

    # 4. Store in ChromaDB (collection name encodes the config)
    coll_name = f"rag_cs{chunk_size}_ov{overlap}"
    client    = chromadb.PersistentClient(path=str(CHUNKS_DIR / "chroma"))
    # reset if exists
    try:
        client.delete_collection(coll_name)
    except Exception:
        pass
    coll = client.create_collection(coll_name, metadata={"hnsw:space": "cosine"})

    ids = [f"{m['paper']}_{m['chunk_idx']}" for m in metadatas]
    # add in batches
    B = 256
    for i in range(0, len(all_chunks), B):
        coll.add(
            documents=all_chunks[i : i + B],
            embeddings=[e.tolist() for e in embeddings[i : i + B]],
            metadatas=metadatas[i : i + B],
            ids=ids[i : i + B],
        )

    print(f"\nStored collection '{coll_name}' with {coll.count()} chunks.")

    # save chunk texts for BM25 (hybrid search later)
    out = CHUNKS_DIR / f"chunks_cs{chunk_size}_ov{overlap}.json"
    json.dump(
        [{"id": i, "text": t, "meta": m} for i, t, m in zip(ids, all_chunks, metadatas)],
        open(out, "w"),
    )
    print(f"Saved chunk texts -> {out.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--overlap",    type=int, default=64)
    ap.add_argument("--embed_model", type=str, default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()
    build(args.chunk_size, args.overlap, args.embed_model)

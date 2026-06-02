"""
app.py — RagEval Streamlit demo.
Run:  streamlit run app.py
Needs GROQ_API_KEY in environment.
"""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

st.set_page_config(page_title="RagEval", page_icon="🔍", layout="wide")

st.title("🔍 RagEval — RAG over RAG papers")
st.caption("Ask questions about retrieval-augmented generation. Answers grounded in 15 foundational papers.")


@st.cache_resource(show_spinner="Loading RAG engine...")
def load_engine(chunk_size, overlap):
    from rag import RAGEngine
    return RAGEngine(chunk_size=chunk_size, overlap=overlap)


col1, col2, col3 = st.columns(3)
with col1:
    mode = st.selectbox("Retrieval mode", ["dense", "hybrid", "rerank"], index=1)
with col2:
    k = st.slider("Top-k chunks", 1, 10, 5)
with col3:
    chunk_size = st.selectbox("Chunk size", [256, 512, 1024], index=1)

query = st.text_input("Your question:", "Why is reranking used in RAG pipelines?")

if st.button("Ask", type="primary"):
    try:
        engine = load_engine(chunk_size, 64)
    except Exception as e:
        st.error(f"Could not load engine for chunk_size={chunk_size}. "
                 f"Did you ingest it? Run: python src/ingest.py --chunk_size {chunk_size}")
        st.stop()

    with st.spinner(f"Retrieving ({mode}) + generating..."):
        out = engine.answer(query, k=k, mode=mode)

    st.markdown("### Answer")
    st.write(out["answer"])

    st.markdown("### Retrieved Context")
    for i, (text, cid) in enumerate(zip(out["contexts"], out["context_ids"])):
        with st.expander(f"Chunk {i+1} — {cid}"):
            st.write(text[:800] + ("..." if len(text) > 800 else ""))

st.divider()
st.caption("RagEval · dense/hybrid/rerank retrieval · RAGAS-evaluated · ablation study in results/")

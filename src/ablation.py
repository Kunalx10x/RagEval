"""
ablation.py — Full ablation study using API-free retrieval metrics.

Experiments:
  A) Retrieval mode : dense vs hybrid vs rerank   (k=5, cs=512)
  B) Chunk size     : 256 vs 512 vs 1024          (mode=hybrid, k=5)
  C) Top-k          : 3 vs 5 vs 10                (mode=hybrid, cs=512)

"""

import json
from pathlib import Path
import pandas as pd

from retrieval_eval import evaluate_retrieval

ROOT    = Path(__file__).parent.parent
RESULTS = ROOT / "results"


def flat(s):
    return {k: round(v, 4) for k, v in s.items() if isinstance(v, float)}


def main():
    rows = []

    print("\n########## EXPERIMENT A: Retrieval Mode ##########")
    for mode in ["dense", "hybrid", "rerank"]:
        s = evaluate_retrieval(mode=mode, k=5, chunk_size=512, overlap=64)
        rows.append({"experiment": "retrieval_mode", "variant": mode, **flat(s)})

    print("\n########## EXPERIMENT B: Chunk Size ##########")
    for cs in [256, 512, 1024]:
        try:
            s = evaluate_retrieval(mode="hybrid", k=5, chunk_size=cs, overlap=64)
            rows.append({"experiment": "chunk_size", "variant": str(cs), **flat(s)})
        except Exception as e:
            print(f"  [SKIP] chunk_size={cs}: ingest it first ({e})")

    print("\n########## EXPERIMENT C: Top-k ##########")
    for k in [3, 5, 10]:
        s = evaluate_retrieval(mode="hybrid", k=k, chunk_size=512, overlap=64)
        rows.append({"experiment": "top_k", "variant": str(k), **flat(s)})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ablation_results.csv", index=False)
    print("\n\n================ FINAL ABLATION TABLE ================\n")
    print(df.to_string(index=False))
    print(f"\nSaved -> results/ablation_results.csv")


if __name__ == "__main__":
    main()

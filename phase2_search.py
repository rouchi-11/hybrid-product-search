"""
Hybrid Product Search - Phase 2: Online Search Pipeline
========================================================
Two-stage search:
  Stage 1 – Hybrid Retrieval  (TF-IDF + FAISS → score fusion → Top 200)
  Stage 2 – Cross-Encoder Re-Ranking  (ms-marco → Top 20)

Usage:
    python phase2_search.py --index_dir ./index --query "gaming laptop"
    
    # Or import and use programmatically:
    from phase2_search import HybridSearchEngine
    engine = HybridSearchEngine("./index")
    results = engine.search("gaming laptop", top_k=20)
"""

import argparse
import logging
import os
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import faiss
import joblib
import nltk
import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sentence_transformers import CrossEncoder, SentenceTransformer

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ── NLTK resources ────────────────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

TFIDF_WEIGHT: float = 0.3      # lexical anchoring weight
BERT_WEIGHT:  float = 0.7      # semantic weight  (must sum to 1.0)

RETRIEVAL_CANDIDATES: int = 200   # Stage 1 shortlist size
RERANK_TOP_N: int = 50            # how many go into Stage 2 cross-encoder
FINAL_TOP_K: int = 20             # number of results returned to caller

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BIENCODER_MODEL     = "all-MiniLM-L6-v2"

CROSS_ENCODER_BATCH = 4           # as specified: batch_size=4 for re-ranking

assert abs(TFIDF_WEIGHT + BERT_WEIGHT - 1.0) < 1e-6, "Weights must sum to 1.0"


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    rank: int
    product_id: str
    title: str
    product_type_id: str
    tfidf_score: float = 0.0
    bert_score: float  = 0.0
    fusion_score: float = 0.0
    cross_encoder_score: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# TEXT PREPROCESSING  (mirrors Phase 1 for consistency)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_for_tfidf(text: str) -> str:
    """Lexical path: lowercase → strip punct → remove stopwords → stem."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [STEMMER.stem(t) for t in text.split()
              if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class HybridSearchEngine:
    """
    Loads pre-built indices from `index_dir` and exposes a `.search()` method.
    
    The engine is designed for repeated queries — all heavy assets are loaded
    once at construction time and reused across calls.
    """

    def __init__(self, index_dir: str = "./index"):
        self.index_dir = Path(index_dir)
        self._load_assets()

    # ── Asset loading ─────────────────────────────────────────────────────────

    def _load_assets(self):
        log.info("Loading index assets from: %s", self.index_dir)
        t0 = time.time()

        # 1. TF-IDF
        self.vectorizer: TfidfVectorizer = joblib.load(
            str(self.index_dir / "tfidf_vectorizer.pkl")
        )
        self.tfidf_matrix: sp.csr_matrix = sp.load_npz(
            str(self.index_dir / "tfidf_matrix.npz")
        )
        log.info("TF-IDF matrix: %s", self.tfidf_matrix.shape)

        # 2. FAISS + BERT
        self.faiss_index: faiss.Index = faiss.read_index(
            str(self.index_dir / "faiss_ivf.index")
        )
        self.bi_encoder = SentenceTransformer(BIENCODER_MODEL)
        log.info("FAISS index: %d vectors", self.faiss_index.ntotal)

        # 3. Cross-encoder
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        log.info("Cross-encoder loaded: %s", CROSS_ENCODER_MODEL)

        # 4. Metadata (aligned with matrix rows)
        self.product_ids: np.ndarray = np.load(
            str(self.index_dir / "product_ids.npy"), allow_pickle=True
        )
        self.metadata: pd.DataFrame = pd.read_parquet(
            str(self.index_dir / "product_meta.parquet")
        ).set_index("PRODUCT_ID")

        log.info("Assets ready in %.1fs", time.time() - t0)

    # ── Stage 1a: TF-IDF cosine retrieval ────────────────────────────────────

    def _tfidf_scores(self, query: str, top_n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (indices, scores) for top-n products by TF-IDF cosine similarity.
        
        The TF-IDF matrix rows are L2-normalised implicitly by use_idf=True,
        so cosine similarity = dot product of normalised query vector and matrix rows.
        """
        processed = preprocess_for_tfidf(query)
        query_vec = self.vectorizer.transform([processed])  # (1, V) sparse

        # Efficient sparse dot: shape (1, N)
        cosine_scores = (self.tfidf_matrix @ query_vec.T).toarray().flatten()

        top_idx = np.argpartition(cosine_scores, -top_n)[-top_n:]
        top_idx = top_idx[np.argsort(cosine_scores[top_idx])[::-1]]
        return top_idx, cosine_scores[top_idx]

    # ── Stage 1b: BERT + FAISS semantic retrieval ────────────────────────────

    def _bert_scores(self, query: str, top_n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (indices, scores) for top-n products by BERT cosine similarity.
        
        Embeddings are L2-normalised at index time, so FAISS METRIC_INNER_PRODUCT
        returns cosine similarity scores directly.
        """
        query_emb = self.bi_encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        scores, indices = self.faiss_index.search(query_emb, top_n)
        # FAISS returns (1, k) arrays
        return indices[0], scores[0]

    # ── Stage 1c: Score fusion (weighted sum) ─────────────────────────────────

    def _fuse_and_shortlist(
        self,
        query: str,
        top_n: int = RETRIEVAL_CANDIDATES,
    ) -> List[dict]:
        """
        Combine TF-IDF and BERT candidates with weighted score fusion.
        
        Strategy:
          1. Gather top_n candidates from each path independently.
          2. Merge into a unified candidate pool (union).
          3. Assign 0 to missing scores in each path.
          4. Fuse: fusion_score = TFIDF_WEIGHT * tfidf + BERT_WEIGHT * bert
          5. Return top_n candidates sorted by fusion score.
        """
        # Retrieve from both paths (slightly over-sample to ensure quality union)
        n_per_path = top_n  # both return `top_n` → union can be up to 2×top_n

        tfidf_idx, tfidf_scores = self._tfidf_scores(query, n_per_path)
        bert_idx,  bert_scores  = self._bert_scores(query, n_per_path)

        # Build candidate pool indexed by row position
        candidates: dict[int, dict] = {}

        for rank, (idx, score) in enumerate(zip(tfidf_idx, tfidf_scores)):
            candidates[int(idx)] = {"tfidf_score": float(score), "bert_score": 0.0}

        for rank, (idx, score) in enumerate(zip(bert_idx, bert_scores)):
            idx = int(idx)
            if idx in candidates:
                candidates[idx]["bert_score"] = float(score)
            else:
                candidates[idx] = {"tfidf_score": 0.0, "bert_score": float(score)}

        # Compute fusion scores and sort
        results = []
        for row_idx, scores in candidates.items():
            fusion = TFIDF_WEIGHT * scores["tfidf_score"] + BERT_WEIGHT * scores["bert_score"]
            results.append({
                "row_idx": row_idx,
                "product_id": str(self.product_ids[row_idx]),
                **scores,
                "fusion_score": fusion,
            })

        results.sort(key=lambda x: x["fusion_score"], reverse=True)
        return results[:top_n]

    # ── Stage 2: Cross-encoder re-ranking ────────────────────────────────────

    def _rerank(self, query: str, candidates: List[dict]) -> List[dict]:
        """
        Score each (query, title) pair with the cross-encoder and re-sort.
        
        Only the top RERANK_TOP_N candidates from Stage 1 enter this stage.
        Processing in batch_size=4 as specified.
        """
        top_candidates = candidates[:RERANK_TOP_N]

        # Fetch titles for cross-encoder input
        pairs = []
        for c in top_candidates:
            pid = c["product_id"]
            try:
                title = str(self.metadata.loc[pid, "TITLE"])
            except KeyError:
                title = pid  # fallback if metadata missing
            c["title"] = title
            pairs.append([query, title])

        ce_scores = self.cross_encoder.predict(
            pairs,
            batch_size=CROSS_ENCODER_BATCH,
            show_progress_bar=False,
        )

        for c, score in zip(top_candidates, ce_scores):
            c["cross_encoder_score"] = float(score)

        top_candidates.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
        return top_candidates

    # ── Public API ────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
        verbose: bool = False,
    ) -> List[SearchResult]:
        """
        Run the full two-stage hybrid search pipeline.
        
        Args:
            query:  Natural-language product query (e.g. "gaming laptop").
            top_k:  Number of final results to return (default 20).
            verbose: Log timing breakdowns.
        
        Returns:
            List of SearchResult objects, ranked by cross-encoder score.
        """
        t0 = time.time()
        query = query.strip()

        # ── Stage 1: Hybrid retrieval ──────────────────────────────────────
        t1 = time.time()
        candidates = self._fuse_and_shortlist(query, top_n=RETRIEVAL_CANDIDATES)
        if verbose:
            log.info("Stage 1 (hybrid retrieval): %.2fs → %d candidates",
                     time.time() - t1, len(candidates))

        # ── Stage 2: Cross-encoder re-ranking ─────────────────────────────
        t2 = time.time()
        reranked = self._rerank(query, candidates)
        if verbose:
            log.info("Stage 2 (cross-encoder): %.2fs → re-ranked %d candidates",
                     time.time() - t2, len(reranked))

        # ── Assemble final results ─────────────────────────────────────────
        results: List[SearchResult] = []
        for rank, c in enumerate(reranked[:top_k], start=1):
            pid = c["product_id"]
            try:
                product_type = str(self.metadata.loc[pid, "PRODUCT_TYPE_ID"])
            except KeyError:
                product_type = ""
            results.append(SearchResult(
                rank=rank,
                product_id=pid,
                title=c.get("title", ""),
                product_type_id=product_type,
                tfidf_score=c["tfidf_score"],
                bert_score=c["bert_score"],
                fusion_score=c["fusion_score"],
                cross_encoder_score=c["cross_encoder_score"],
            ))

        if verbose:
            log.info("Total search time: %.2fs", time.time() - t0)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _print_results(results: List[SearchResult], query: str):
    print(f"\n{'─'*70}")
    print(f"  Query: '{query}'  →  Top {len(results)} results")
    print(f"{'─'*70}")
    header = f"{'#':>3}  {'TITLE':<42}  {'Fusion':>7}  {'CE':>7}"
    print(header)
    print("─" * 70)
    for r in results:
        title_short = r.title[:40] + ("…" if len(r.title) > 40 else "")
        print(f"{r.rank:>3}  {title_short:<42}  {r.fusion_score:>7.4f}  {r.cross_encoder_score:>7.4f}")
    print(f"{'─'*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Online hybrid product search")
    parser.add_argument("--index_dir", default="./index", help="Path to index directory")
    parser.add_argument("--query", required=True, help='Product search query, e.g. "gaming laptop"')
    parser.add_argument("--top_k", type=int, default=FINAL_TOP_K)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    engine = HybridSearchEngine(index_dir=args.index_dir)
    results = engine.search(args.query, top_k=args.top_k, verbose=args.verbose)
    _print_results(results, args.query)


if __name__ == "__main__":
    main()

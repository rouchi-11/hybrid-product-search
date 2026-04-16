"""
Hybrid Product Search - Phase 1: Offline Indexing Pipeline
===========================================================
Processes train.csv (~1.66 GB, 2.25M Amazon products) and builds:
  - TF-IDF sparse matrix  (20k features x ~2.25M products)
  - BERT dense embeddings  (all-MiniLM-L6-v2, 384-dim)
  - FAISS IVF index        (for sub-linear ANN search)

Usage:
    python phase1_indexing.py --csv train.csv --out_dir ./index
"""

import argparse
import logging
import os
import re
import string
import time
from pathlib import Path
from typing import Iterator

import faiss
import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ── Download NLTK resources once ─────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def build_raw_text(row: pd.Series) -> str:
    """
    Concatenate product fields for semantic (BERT) path.
    Natural structure is preserved — punctuation and stop words included.
    """
    parts = [
        str(row.get("TITLE", "") or ""),
        str(row.get("BULLET_POINTS", "") or ""),
        str(row.get("DESCRIPTION", "") or ""),
    ]
    return " ".join(p for p in parts if p.strip())


def preprocess_for_tfidf(text: str) -> str:
    """
    Lexical path preprocessing:
    1. Lowercase
    2. Remove punctuation
    3. Remove stopwords
    4. Apply Porter stemming
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNKED CSV READER  (memory-safe for 1.66 GB files)
# ─────────────────────────────────────────────────────────────────────────────

REQUIRED_COLS = ["PRODUCT_ID", "TITLE", "BULLET_POINTS", "DESCRIPTION", "PRODUCT_TYPE_ID"]
CHUNK_SIZE = 50_000  # rows per chunk — tune for available RAM


def iter_chunks(csv_path: str) -> Iterator[pd.DataFrame]:
    """Stream the CSV in CHUNK_SIZE-row windows, yielding cleaned DataFrames."""
    reader = pd.read_csv(
        csv_path,
        usecols=REQUIRED_COLS,
        chunksize=CHUNK_SIZE,
        dtype=str,
        on_bad_lines="skip",  # skip malformed rows gracefully
    )
    for chunk in reader:
        chunk.fillna("", inplace=True)
        yield chunk


# ─────────────────────────────────────────────────────────────────────────────
# 3. BUILD TF-IDF MATRIX  (two-pass: fit on sample, transform all)
# ─────────────────────────────────────────────────────────────────────────────

def build_tfidf_index(csv_path: str, out_dir: Path, max_features: int = 20_000):
    """
    Two-pass TF-IDF:
      Pass 1 – fit vectorizer on the first MAX_FIT_ROWS rows (vocabulary).
      Pass 2 – transform all rows in chunks, stack into a scipy sparse matrix.
    Saves:
      index/tfidf_vectorizer.pkl   – fitted TfidfVectorizer
      index/tfidf_matrix.npz       – sparse matrix  (CSR)
      index/product_ids.npy        – PRODUCT_ID array aligned with matrix rows
    """
    MAX_FIT_ROWS = 500_000  # rows used to build vocabulary

    log.info("TF-IDF | Pass 1: fitting vocabulary on first %d rows …", MAX_FIT_ROWS)
    fit_texts = []
    fit_ids = []
    rows_seen = 0

    for chunk in iter_chunks(csv_path):
        need = MAX_FIT_ROWS - rows_seen
        sub = chunk.head(need)
        fit_texts.extend(sub.apply(lambda r: preprocess_for_tfidf(build_raw_text(r)), axis=1).tolist())
        fit_ids.extend(sub["PRODUCT_ID"].tolist())
        rows_seen += len(sub)
        if rows_seen >= MAX_FIT_ROWS:
            break

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,       # log(1 + tf) — dampens very high-freq terms
        min_df=3,                # ignore terms appearing in < 3 docs
        max_df=0.95,             # ignore terms in > 95% of docs (too common)
        ngram_range=(1, 2),      # unigrams + bigrams for better coverage
        dtype=np.float32,
    )
    vectorizer.fit(fit_texts)
    log.info("TF-IDF | Vocabulary size: %d", len(vectorizer.vocabulary_))

    log.info("TF-IDF | Pass 2: transforming full dataset …")
    import scipy.sparse as sp
    matrix_parts = []
    all_ids = []

    for chunk in tqdm(iter_chunks(csv_path), desc="TF-IDF transform", unit="chunk"):
        texts = chunk.apply(lambda r: preprocess_for_tfidf(build_raw_text(r)), axis=1).tolist()
        mat = vectorizer.transform(texts)
        matrix_parts.append(mat)
        all_ids.extend(chunk["PRODUCT_ID"].tolist())

    log.info("TF-IDF | Stacking %d chunks …", len(matrix_parts))
    full_matrix = sp.vstack(matrix_parts, format="csr")
    log.info("TF-IDF | Final shape: %s  (%.1f MB)", full_matrix.shape,
             full_matrix.data.nbytes / 1e6)

    sp.save_npz(str(out_dir / "tfidf_matrix.npz"), full_matrix)
    joblib.dump(vectorizer, str(out_dir / "tfidf_vectorizer.pkl"))
    np.save(str(out_dir / "product_ids.npy"), np.array(all_ids, dtype=object))
    log.info("TF-IDF | Saved to %s", out_dir)
    return full_matrix, all_ids


# ─────────────────────────────────────────────────────────────────────────────
# 4. BUILD BERT EMBEDDINGS  (batched GPU/CPU inference)
# ─────────────────────────────────────────────────────────────────────────────

BERT_MODEL = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality
EMBEDDING_DIM = 384
BERT_BATCH = 256                   # reduce if OOM on GPU; increase on A100


def build_bert_embeddings(csv_path: str, out_dir: Path) -> np.ndarray:
    """
    Encode every product with Sentence-BERT.
    Saves:
      index/bert_embeddings.npy  – float32 array (N, 384)
    """
    log.info("BERT | Loading model: %s", BERT_MODEL)
    model = SentenceTransformer(BERT_MODEL)

    log.info("BERT | Encoding products …")
    all_embeddings = []

    for chunk in tqdm(iter_chunks(csv_path), desc="BERT encode", unit="chunk"):
        # Semantic path: raw text (no stemming, keep punctuation)
        texts = chunk.apply(build_raw_text, axis=1).tolist()
        embs = model.encode(
            texts,
            batch_size=BERT_BATCH,
            show_progress_bar=False,
            normalize_embeddings=True,   # L2-norm → cosine sim = dot product
            convert_to_numpy=True,
        )
        all_embeddings.append(embs.astype(np.float32))

    embeddings = np.vstack(all_embeddings)
    log.info("BERT | Embeddings shape: %s  (%.1f MB)", embeddings.shape,
             embeddings.nbytes / 1e6)

    np.save(str(out_dir / "bert_embeddings.npy"), embeddings)
    log.info("BERT | Saved bert_embeddings.npy")
    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# 5. BUILD FAISS IVF INDEX
# ─────────────────────────────────────────────────────────────────────────────
#
# IVF (Inverted File Index) partitions embedding space into nlist Voronoi cells.
# At query time we probe nprobe cells → sub-linear search.
#
# nlist = 4 × sqrt(N) is a common rule of thumb.
# nprobe controls speed/recall trade-off (higher → slower but better recall).


def build_faiss_index(embeddings: np.ndarray, out_dir: Path, nprobe: int = 64):
    """
    Index L2-normalised embeddings with IVF + flat quantiser.
    Because embeddings are L2-normalised, inner product == cosine similarity.
    Saves:
      index/faiss_ivf.index
    """
    n, d = embeddings.shape
    nlist = max(256, 4 * int(np.sqrt(n)))   # number of Voronoi cells
    log.info("FAISS | n=%d  d=%d  nlist=%d  nprobe=%d", n, d, nlist, nprobe)

    # Use GPU quantiser if available, else CPU
    quantiser = faiss.IndexFlatIP(d)   # inner product (= cosine on normalised vecs)
    index = faiss.IndexIVFFlat(quantiser, d, nlist, faiss.METRIC_INNER_PRODUCT)

    log.info("FAISS | Training index on %d vectors …", n)
    index.train(embeddings)

    log.info("FAISS | Adding vectors …")
    index.add(embeddings)

    index.nprobe = nprobe   # stored so Phase 2 can read it back
    faiss_path = str(out_dir / "faiss_ivf.index")
    faiss.write_index(index, faiss_path)
    log.info("FAISS | Index saved (%d total vectors)", index.ntotal)
    return index


# ─────────────────────────────────────────────────────────────────────────────
# 6. ALSO SAVE PRODUCT METADATA  (needed for re-ranking stage)
# ─────────────────────────────────────────────────────────────────────────────

def save_metadata(csv_path: str, out_dir: Path):
    """
    Persist lightweight product metadata (ID, TITLE, PRODUCT_TYPE_ID)
    as a Parquet file for fast lookup during online search.
    """
    log.info("META | Reading metadata from CSV …")
    frames = []
    for chunk in iter_chunks(csv_path):
        frames.append(chunk[["PRODUCT_ID", "TITLE", "PRODUCT_TYPE_ID"]])
    meta = pd.concat(frames, ignore_index=True)
    meta_path = out_dir / "product_meta.parquet"
    meta.to_parquet(str(meta_path), index=False)
    log.info("META | Saved %d products → %s", len(meta), meta_path)


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Offline indexing pipeline")
    parser.add_argument("--csv",     required=True, help="Path to train.csv")
    parser.add_argument("--out_dir", default="./index", help="Output directory")
    parser.add_argument("--max_features", type=int, default=20_000)
    parser.add_argument("--skip_tfidf", action="store_true")
    parser.add_argument("--skip_bert",  action="store_true")
    parser.add_argument("--skip_faiss", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Step 1: TF-IDF
    if not args.skip_tfidf:
        build_tfidf_index(args.csv, out_dir, args.max_features)

    # Step 2: BERT embeddings
    if not args.skip_bert:
        embeddings = build_bert_embeddings(args.csv, out_dir)
    else:
        emb_path = out_dir / "bert_embeddings.npy"
        log.info("BERT | Loading existing embeddings from %s", emb_path)
        embeddings = np.load(str(emb_path))

    # Step 3: FAISS index
    if not args.skip_faiss:
        build_faiss_index(embeddings, out_dir)

    # Step 4: Metadata
    save_metadata(args.csv, out_dir)

    log.info("Pipeline complete in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()

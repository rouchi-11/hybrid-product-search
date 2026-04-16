# 🔍 Hybrid Product Search Engine

A production-grade search engine combining **TF-IDF**, **Sentence-BERT**, and **Cross-Encoder Re-Ranking** to search 2.25 million Amazon products with high accuracy and sub-100ms latency.

```
"laptop for playing video games"  →  ASUS ROG Gaming Laptop ✓
"wireles blueetooth headphnes"    →  Sony WH-1000XM5        ✓  (typos handled)
"RTX 4090 32GB laptop"            →  exact spec match        ✓
```

---

## How It Works

Most search engines use either keyword matching (fast but misses meaning) or semantic search (understands meaning but misses exact terms). This project combines both in a two-stage pipeline:

**Stage 1 — Retrieval:** TF-IDF cosine similarity + FAISS semantic search run in parallel. Scores are fused (`0.3 × TF-IDF + 0.7 × BERT`) to produce a top-200 candidate list.

**Stage 2 — Re-ranking:** A Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) precisely re-scores the top 50 candidates and returns the best 20 results.

---

## Project Structure

```
hybrid-product-search/
├── phase1_indexing.py    # Offline: build TF-IDF + BERT + FAISS index
├── phase2_search.py      # Online: HybridSearchEngine class
├── flask_app.py          # Flask web UI
├── app.py                # Streamlit UI (alternative)
├── demo.py               # Side-by-side comparison demos
├── test_cases.py         # 25 curated test cases across 7 categories
├── evaluate.py           # NDCG / MRR / Precision / Latency benchmarks
└── requirements.txt
```

> `index/` and `train.csv` are not included due to size (~7.5 GB). See setup below.

---

## Quick Start

### 1. Clone & set up environment
```bash
git clone https://github.com/YOUR_USERNAME/hybrid-product-search.git
cd hybrid-product-search
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

### 2. Download the dataset
Get `train.csv` from [Kaggle](https://www.kaggle.com/datasets/piyushjain16/amazon-product-data2) and place it in the project root.

### 3. Build the index (run once)
```bash
python phase1_indexing.py --csv train.csv --out_dir ./index
```

| Hardware | Estimated Time |
|---|---|
| CPU (8-core) | ~8 hours |
| GPU (RTX 3080) | ~1 hour |
| Kaggle free T4 GPU | ~80 minutes |

> **Tip:** Use [Kaggle Notebooks](https://kaggle.com) for free GPU. See the Kaggle section below.

### 4. Launch the web app
```bash
python flask_app.py --index_dir ./index
# Open http://localhost:5000
```

---

## Web Interface

The Flask UI lets you adjust fusion weights live, view per-result scores (CE, fusion, TF-IDF, BERT), and see real-time latency. Sidebar buttons provide preset example queries.

---

## Running Tests & Demo

```bash
# Full demo: showcase + comparison + speed test
python demo.py --index_dir ./index

# Side-by-side: TF-IDF vs BERT vs Hybrid
python demo.py --index_dir ./index --mode compare

# Run all 25 test cases
python test_cases.py --index_dir ./index

# Filter by category
python test_cases.py --index_dir ./index --category typo
python test_cases.py --index_dir ./index --category semantic

# Save results to JSON
python test_cases.py --index_dir ./index --save_report
```

Test categories: `semantic`, `lexical`, `hybrid`, `typo`, `long-tail`, `disambiguation`, `constraint`

---

## Configuration

**`phase2_search.py`**
```python
TFIDF_WEIGHT         = 0.3   # increase for exact-match queries
BERT_WEIGHT          = 0.7   # increase for natural language queries
RETRIEVAL_CANDIDATES = 200   # stage 1 candidate pool
RERANK_TOP_N         = 50    # candidates entering cross-encoder
FINAL_TOP_K          = 20    # results returned to user
```

**`phase1_indexing.py`**
```python
CHUNK_SIZE   = 50_000   # rows per CSV chunk (reduce if low RAM)
BERT_BATCH   = 256      # reduce to 32-64 if GPU OOM
MAX_FEATURES = 20_000   # TF-IDF vocabulary size
```

---

## Generated Index Files

| File | Size | Description |
|---|---|---|
| `tfidf_vectorizer.pkl` | ~50 MB | Fitted TF-IDF vectorizer |
| `tfidf_matrix.npz` | ~400 MB | Sparse TF-IDF matrix |
| `bert_embeddings.npy` | ~3.4 GB | Dense BERT embeddings (deletable after FAISS build) |
| `faiss_ivf.index` | ~3.6 GB | FAISS IVF index for ANN search |
| `product_ids.npy` | ~30 MB | Row → product ID mapping |
| `product_meta.parquet` | ~60 MB | Product titles and metadata |

---

## Running on Kaggle (Free GPU)

1. Create a new notebook, enable **GPU T4** in Session Options
2. Add the Amazon dataset via **Add Data**
3. Upload all `.py` files, then run:

```python
!pip install sentence-transformers faiss-cpu scikit-learn torch pandas numpy pyarrow scipy nltk tqdm joblib
import nltk; nltk.download('stopwords')

!python /kaggle/working/phase1_indexing.py \
    --csv /kaggle/input/YOUR-DATASET/train.csv \
    --out_dir /kaggle/working/index

!python /kaggle/working/phase2_search.py \
    --index_dir /kaggle/working/index \
    --query "gaming laptop"
```

---

## Tech Stack

| Component | Library |
|---|---|
| Bi-encoder + Cross-encoder | `sentence-transformers ≥ 2.7.0` |
| Vector index | `faiss-cpu / faiss-gpu ≥ 1.8.0` |
| TF-IDF | `scikit-learn ≥ 1.4.0` |
| Deep learning | `PyTorch ≥ 2.2.0` |
| Web UI | `Flask ≥ 3.0.0` |
| NLP preprocessing | `NLTK ≥ 3.8.0` |

---

## Acknowledgements

- [Amazon Product Dataset](https://www.kaggle.com/datasets/piyushjain16/amazon-product-data2) — Kaggle
- [Sentence-BERT](https://www.sbert.net/) — UKP Lab, TU Darmstadt
- [FAISS](https://github.com/facebookresearch/faiss) — Meta AI Research
- [MS-MARCO](https://microsoft.github.io/msmarco/) — Microsoft Research

---

MIT License

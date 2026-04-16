"""
Hybrid Product Search - Evaluation & Benchmarking
===================================================
Measures retrieval quality (NDCG@k, MRR) and latency across query sets.

Usage:
    python evaluate.py --index_dir ./index --queries queries.jsonl
    
queries.jsonl format (one JSON per line):
    {"query": "gaming laptop", "relevant_ids": ["B07GY5TDQ4", "B08V5RKPP7"]}
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

from phase2_search import HybridSearchEngine, SearchResult

log = logging.getLogger(__name__)
logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def dcg_at_k(relevance: List[int], k: int) -> float:
    """Discounted Cumulative Gain at rank k."""
    relevance = relevance[:k]
    if not relevance:
        return 0.0
    gains = [rel / np.log2(i + 2) for i, rel in enumerate(relevance)]
    return sum(gains)


def ndcg_at_k(results: List[SearchResult], relevant_ids: set, k: int) -> float:
    """Normalised DCG — compares actual ranking vs ideal ranking."""
    relevance = [1 if r.product_id in relevant_ids else 0 for r in results]
    actual_dcg = dcg_at_k(relevance, k)
    # Ideal: all relevant docs first
    ideal_relevance = sorted(relevance, reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevance, k)
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def mrr(results: List[SearchResult], relevant_ids: set) -> float:
    """Mean Reciprocal Rank — position of first relevant result."""
    for i, r in enumerate(results, start=1):
        if r.product_id in relevant_ids:
            return 1.0 / i
    return 0.0


def precision_at_k(results: List[SearchResult], relevant_ids: set, k: int) -> float:
    """Fraction of top-k results that are relevant."""
    hits = sum(1 for r in results[:k] if r.product_id in relevant_ids)
    return hits / k


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(
    engine: HybridSearchEngine,
    queries: List[Dict],
    k_values: List[int] = [5, 10, 20],
) -> Dict:
    """
    Evaluate the engine over a query set.
    
    Args:
        engine:   Loaded HybridSearchEngine instance.
        queries:  List of {"query": str, "relevant_ids": List[str]} dicts.
        k_values: Rank cutoffs to evaluate.
    
    Returns:
        Dictionary of aggregate metrics.
    """
    metrics = {k: {"ndcg": [], "precision": [], "mrr": []} for k in k_values}
    latencies = []

    for q in queries:
        query_text = q["query"]
        relevant = set(q["relevant_ids"])

        t0 = time.perf_counter()
        results = engine.search(query_text, top_k=max(k_values))
        latency = time.perf_counter() - t0
        latencies.append(latency)

        for k in k_values:
            metrics[k]["ndcg"].append(ndcg_at_k(results, relevant, k))
            metrics[k]["precision"].append(precision_at_k(results, relevant, k))
            metrics[k]["mrr"].append(mrr(results, relevant))

    # Aggregate
    report = {}
    for k in k_values:
        report[f"NDCG@{k}"]      = np.mean(metrics[k]["ndcg"])
        report[f"Precision@{k}"] = np.mean(metrics[k]["precision"])
        report[f"MRR@{k}"]       = np.mean(metrics[k]["mrr"])

    report["Latency_p50_ms"] = np.percentile(latencies, 50) * 1000
    report["Latency_p95_ms"] = np.percentile(latencies, 95) * 1000
    report["Latency_p99_ms"] = np.percentile(latencies, 99) * 1000
    report["n_queries"]      = len(queries)

    return report


def print_report(report: Dict):
    print(f"\n{'═'*45}")
    print(f"  Evaluation Report ({report['n_queries']} queries)")
    print(f"{'═'*45}")
    for k, v in report.items():
        if k == "n_queries":
            continue
        if isinstance(v, float):
            print(f"  {k:<22} {v:>8.4f}")
        else:
            print(f"  {k:<22} {v:>8}")
    print(f"{'═'*45}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--index_dir", default="./index")
    parser.add_argument("--queries",   required=True, help="Path to queries.jsonl")
    parser.add_argument("--k",         nargs="+", type=int, default=[5, 10, 20])
    args = parser.parse_args()

    with open(args.queries) as f:
        queries = [json.loads(line) for line in f if line.strip()]

    engine = HybridSearchEngine(index_dir=args.index_dir)
    report = run_benchmark(engine, queries, k_values=args.k)
    print_report(report)

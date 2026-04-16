"""
Hybrid Search — Quality Demo
=============================
Shows WHY hybrid search is better than TF-IDF alone or BERT alone.
Runs same queries through all 3 modes and compares results side by side.

Usage:
    python demo.py --index_dir ./index
    python demo.py --index_dir ./index --mode compare   # side by side comparison
    python demo.py --index_dir ./index --mode showcase  # best results only
"""

import argparse
import time
import os
from phase2_search import HybridSearchEngine, SearchResult
import phase2_search as ps

# ── Colors ────────────────────────────────────────────────────────────────────
G  = "\033[92m"   # green
R  = "\033[91m"   # red
Y  = "\033[93m"   # yellow
C  = "\033[96m"   # cyan
B  = "\033[94m"   # blue
W  = "\033[97m"   # white
DIM= "\033[90m"   # gray
BLD= "\033[1m"    # bold
RST= "\033[0m"    # reset

def clr(color, text): return f"{color}{text}{RST}"


# ─────────────────────────────────────────────────────────────────────────────
# DEMO QUERIES — each designed to show a specific strength
# ─────────────────────────────────────────────────────────────────────────────

DEMO_QUERIES = [

    {
        "query":    "laptop for playing video games",
        "proves":   "SEMANTIC: Natural language maps to 'gaming laptop' even without exact keywords",
        "category": "Semantic Understanding",
    },
    {
        "query":    "something to block out noise while studying",
        "proves":   "SEMANTIC: Intent understood — maps to noise cancelling headphones",
        "category": "Semantic Understanding",
    },
    {
        "query":    "RTX 4090 laptop 32GB RAM",
        "proves":   "LEXICAL: Exact GPU model + specs matched precisely by TF-IDF",
        "category": "Lexical Precision",
    },
    {
        "query":    "Apple AirPods Pro 2nd generation",
        "proves":   "LEXICAL: Brand + exact product name + version matched",
        "category": "Lexical Precision",
    },
    {
        "query":    "wireles blueetooth headphnes",
        "proves":   "TYPO TOLERANCE: BERT handles misspellings, TF-IDF alone would fail",
        "category": "Typo Handling",
    },
    {
        "query":    "gamng laptp with good grafics card",
        "proves":   "TYPO TOLERANCE: Multiple typos still returns correct results",
        "category": "Typo Handling",
    },
    {
        "query":    "Sony wireless headphones long battery life",
        "proves":   "HYBRID: Brand name (TF-IDF) + feature description (BERT) combined",
        "category": "Hybrid Strength",
    },
    {
        "query":    "lightweight laptop college student under 1000",
        "proves":   "HYBRID: Multiple constraints handled by both lexical and semantic paths",
        "category": "Hybrid Strength",
    },
    {
        "query":    "apple watch series 8",
        "proves":   "DISAMBIGUATION: Apple = smartwatch not fruit",
        "category": "Disambiguation",
    },
    {
        "query":    "ring doorbell camera motion detection",
        "proves":   "DISAMBIGUATION: Ring = doorbell not jewelry",
        "category": "Disambiguation",
    },
    {
        "query":    "waterproof speaker outdoor camping beach",
        "proves":   "MULTI-CONSTRAINT: Multiple attributes combined correctly",
        "category": "Multi-Constraint",
    },
    {
        "query":    "budget gaming headset under 50",
        "proves":   "PRICE CONSTRAINT: Budget + category understood",
        "category": "Multi-Constraint",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# SHOWCASE MODE — run all queries, show top results
# ─────────────────────────────────────────────────────────────────────────────

def run_showcase(engine: HybridSearchEngine):
    """Run all demo queries and show top 5 results each."""

    current_cat = None
    total_time = []

    print(f"\n{'═'*72}")
    print(clr(BLD, "  HYBRID SEARCH — LIVE DEMONSTRATION"))
    print(f"{'═'*72}")

    for i, demo in enumerate(DEMO_QUERIES):
        query    = demo["query"]
        proves   = demo["proves"]
        category = demo["category"]

        # Print category header
        if category != current_cat:
            current_cat = category
            print(f"\n\n  {clr(C, '◆ ' + category.upper())}")
            print(f"  {'─'*68}")

        # Run search
        t0 = time.perf_counter()
        results = engine.search(query, top_k=10)
        ms = (time.perf_counter() - t0) * 1000
        total_time.append(ms)

        # Print query
        print(f"\n  {clr(BLD+Y, f'Q{i+1}:')} {clr(W, query)}")
        print(f"  {clr(DIM, '→ ' + proves)}")
        print(f"  {clr(DIM, f'Latency: {ms:.0f}ms')}\n")

        # Print top 5
        for r in results[:5]:
            title = r.title[:62] + ("…" if len(r.title) > 62 else "")
            ce    = r.cross_encoder_score
            fusion= r.fusion_score

            # Color CE score by quality
            if ce >= 5.0:
                ce_str = clr(G, f"{ce:.3f}")
            elif ce >= 1.0:
                ce_str = clr(Y, f"{ce:.3f}")
            else:
                ce_str = clr(DIM, f"{ce:.3f}")

            print(f"    {clr(DIM, f'#{r.rank}')}  {title:<64}  CE={ce_str}")

    # Summary
    avg = sum(total_time) / len(total_time)
    print(f"\n\n{'═'*72}")
    print(clr(BLD, "  RESULTS SUMMARY"))
    print(f"{'═'*72}")
    print(f"  Queries run   : {len(DEMO_QUERIES)}")
    print(f"  Avg latency   : {avg:.0f}ms")
    print(f"  Min latency   : {min(total_time):.0f}ms")
    print(f"  Max latency   : {max(total_time):.0f}ms")
    print(f"{'═'*72}\n")


# ─────────────────────────────────────────────────────────────────────────────
# COMPARE MODE — TF-IDF only vs BERT only vs Hybrid side by side
# ─────────────────────────────────────────────────────────────────────────────

def search_with_weights(engine, query, tfidf_w, bert_w, top_k=5):
    """Run search with specific weights."""
    ps.TFIDF_WEIGHT = tfidf_w
    ps.BERT_WEIGHT  = bert_w
    return engine.search(query, top_k=top_k)


def run_comparison(engine: HybridSearchEngine):
    """
    For each query, show results from:
      - TF-IDF only  (weight: 1.0 / 0.0)
      - BERT only    (weight: 0.0 / 1.0)
      - Hybrid       (weight: 0.3 / 0.7)
    This visually proves hybrid is better.
    """

    # Use a subset of the most illustrative queries
    compare_queries = [
        {
            "query":  "laptop for playing video games",
            "proves": "Semantic query — BERT wins, TF-IDF misses",
        },
        {
            "query":  "RTX 4090 gaming laptop 32GB",
            "proves": "Exact specs — TF-IDF wins, Hybrid keeps precision",
        },
        {
            "query":  "wireles blueetooth headphnes",
            "proves": "Typos — BERT handles it, TF-IDF fails completely",
        },
        {
            "query":  "Sony wireless headphones long battery",
            "proves": "Brand + feature — Hybrid combines both strengths",
        },
        {
            "query":  "apple watch series 8",
            "proves": "Disambiguation — Hybrid ranks smartwatch correctly",
        },
    ]

    print(f"\n{'═'*72}")
    print(clr(BLD, "  COMPARISON: TF-IDF vs BERT vs HYBRID"))
    print(f"{'═'*72}")
    print(clr(DIM, "  Showing top 3 results per mode for each query\n"))

    for i, demo in enumerate(compare_queries):
        query  = demo["query"]
        proves = demo["proves"]

        print(f"\n  {'─'*68}")
        print(f"  {clr(BLD+Y, f'Query {i+1}:')} {clr(W, query)}")
        print(f"  {clr(DIM, proves)}")
        print(f"  {'─'*68}")

        # Run all 3 modes
        r_tfidf  = search_with_weights(engine, query, 1.0, 0.0, top_k=3)
        r_bert   = search_with_weights(engine, query, 0.0, 1.0, top_k=3)
        r_hybrid = search_with_weights(engine, query, 0.3, 0.7, top_k=3)

        # Reset to default
        ps.TFIDF_WEIGHT = 0.3
        ps.BERT_WEIGHT  = 0.7

        # Print side by side
        col_w = 34

        print(f"\n  {clr(B, 'TF-IDF ONLY (1.0/0.0)'):<44}  "
              f"{clr(C, 'BERT ONLY (0.0/1.0)'):<44}  "
              f"{clr(G, 'HYBRID (0.3/0.7)')}")
        print(f"  {'─'*col_w}  {'─'*col_w}  {'─'*col_w}")

        for rank in range(3):
            t = r_tfidf[rank].title[:col_w-4]  if rank < len(r_tfidf)  else ""
            b = r_bert[rank].title[:col_w-4]   if rank < len(r_bert)   else ""
            h = r_hybrid[rank].title[:col_w-4] if rank < len(r_hybrid) else ""

            t_ce = r_tfidf[rank].cross_encoder_score  if rank < len(r_tfidf)  else 0
            b_ce = r_bert[rank].cross_encoder_score   if rank < len(r_bert)   else 0
            h_ce = r_hybrid[rank].cross_encoder_score if rank < len(r_hybrid) else 0

            print(f"  {clr(DIM, f'#{rank+1}')} {t:<{col_w-3}} {clr(DIM, f'{t_ce:.2f}')}  "
                  f"  {clr(DIM, f'#{rank+1}')} {b:<{col_w-3}} {clr(DIM, f'{b_ce:.2f}')}  "
                  f"  {clr(DIM, f'#{rank+1}')} {h:<{col_w-3}} {clr(G, f'{h_ce:.2f}')}")

    print(f"\n{'═'*72}\n")


# ─────────────────────────────────────────────────────────────────────────────
# SPEED TEST — show latency across many queries
# ─────────────────────────────────────────────────────────────────────────────

def run_speed_test(engine: HybridSearchEngine):
    """Run all queries 3 times and report latency statistics."""

    queries = [d["query"] for d in DEMO_QUERIES]

    print(f"\n{'═'*72}")
    print(clr(BLD, "  SPEED TEST"))
    print(f"{'═'*72}\n")

    latencies = []

    for q in queries:
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            engine.search(q, top_k=10)
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = sum(times) / len(times)
        latencies.append(avg_ms)

        bar_len = int(avg_ms / 10)
        bar = clr(G, "█" * min(bar_len, 20)) + (clr(Y, "█" * (bar_len - 20)) if bar_len > 20 else "")
        print(f"  {q[:40]:<42} {avg_ms:>6.0f}ms  {bar}")

    avg   = sum(latencies) / len(latencies)
    p50   = sorted(latencies)[len(latencies)//2]
    p95   = sorted(latencies)[int(len(latencies)*0.95)]
    worst = max(latencies)

    print(f"\n  {'─'*50}")
    print(f"  {'Average':<20} {avg:.0f}ms")
    print(f"  {'Median (p50)':<20} {p50:.0f}ms")
    print(f"  {'p95':<20} {p95:.0f}ms")
    print(f"  {'Worst':<20} {worst:.0f}ms")
    print(f"{'═'*72}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid search demo")
    parser.add_argument("--index_dir", default="./index")
    parser.add_argument("--mode", default="all",
                        choices=["showcase", "compare", "speed", "all"],
                        help="showcase=top results | compare=side by side | speed=latency | all=everything")
    args = parser.parse_args()

    print(f"\nLoading engine from {args.index_dir} ...")
    engine = HybridSearchEngine(index_dir=args.index_dir)
    print("Engine ready!\n")

    if args.mode in ("showcase", "all"):
        run_showcase(engine)

    if args.mode in ("compare", "all"):
        run_comparison(engine)

    if args.mode in ("speed", "all"):
        run_speed_test(engine)

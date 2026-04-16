"""
Hybrid Product Search — Flask Frontend
=======================================
Run:
    python flask_app.py --index_dir ./index

Opens at: http://localhost:5000
"""

import argparse
import time
from flask import Flask, render_template_string, request, jsonify
from phase2_search import HybridSearchEngine

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--index_dir", default="./index")
parser.add_argument("--port", type=int, default=5000)
args = parser.parse_args()

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Load engine once at startup ───────────────────────────────────────────────
print(f"Loading search engine from {args.index_dir} ...")
engine = HybridSearchEngine(index_dir=args.index_dir)
print("Engine ready!")

# ── HTML Template ─────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>HybridSearch</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap" rel="stylesheet"/>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --ink:     #1a1814;
    --paper:   #fafaf8;
    --muted:   #f0ece4;
    --border:  #e8e4dc;
    --accent:  #c85a1e;
    --ghost:   #8a8578;
    --white:   #ffffff;
}

body {
    font-family: 'DM Sans', sans-serif;
    background: var(--paper);
    color: var(--ink);
    min-height: 100vh;
}

/* ── Layout ── */
.layout { display: flex; min-height: 100vh; }

.sidebar {
    width: 260px;
    min-width: 260px;
    background: var(--ink);
    color: var(--border);
    padding: 2rem 1.4rem;
    display: flex;
    flex-direction: column;
    gap: 1.8rem;
    position: sticky;
    top: 0;
    height: 100vh;
    overflow-y: auto;
}

.main {
    flex: 1;
    padding: 2.5rem 3rem;
    max-width: 900px;
}

/* ── Logo ── */
.logo {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.6rem;
    letter-spacing: -0.03em;
    color: var(--border);
    line-height: 1;
}
.logo span { color: var(--accent); }
.tagline {
    font-size: 0.68rem;
    color: var(--ghost);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
    font-weight: 500;
}

/* ── Sidebar sections ── */
.sb-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ghost);
    margin-bottom: 0.7rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #2e2b27;
}

.sb-setting { margin-bottom: 1rem; }
.sb-setting label {
    font-size: 0.78rem;
    color: #c0bcb4;
    display: block;
    margin-bottom: 0.3rem;
}
.sb-setting input[type=range] {
    width: 100%;
    accent-color: var(--accent);
}
.sb-setting input[type=number] {
    width: 100%;
    background: #2e2b27;
    border: 1px solid #3e3b37;
    color: var(--border);
    padding: 0.3rem 0.6rem;
    font-size: 0.82rem;
    border-radius: 2px;
    font-family: 'DM Sans', sans-serif;
}
.weight-display {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: var(--ghost);
    margin-top: 0.2rem;
}
.weight-val { color: var(--accent); font-weight: 600; }

/* ── Example queries ── */
.example-btn {
    display: block;
    width: 100%;
    text-align: left;
    background: #2e2b27;
    border: 1px solid #3e3b37;
    color: #c0bcb4;
    padding: 0.45rem 0.7rem;
    font-size: 0.75rem;
    font-family: 'DM Sans', sans-serif;
    cursor: pointer;
    margin-bottom: 0.4rem;
    border-radius: 2px;
    transition: all 0.12s;
}
.example-btn:hover {
    background: var(--accent);
    color: var(--white);
    border-color: var(--accent);
}

/* ── Header ── */
.page-header {
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.5rem;
    margin-bottom: 2rem;
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2rem;
    letter-spacing: -0.03em;
    color: var(--ink);
}
.page-title span { color: var(--accent); }
.page-sub {
    font-size: 0.82rem;
    color: var(--ghost);
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 300;
}

/* ── Search bar ── */
.search-wrap {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}
.search-input {
    flex: 1;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 1.05rem;
    border: 2px solid var(--ink);
    padding: 0.8rem 1.1rem;
    background: var(--white);
    color: var(--ink);
    box-shadow: 4px 4px 0 var(--ink);
    outline: none;
    transition: all 0.12s;
    border-radius: 0;
}
.search-input:focus {
    box-shadow: 6px 6px 0 var(--accent);
    border-color: var(--accent);
}
.search-input::placeholder { color: #b0a898; font-weight: 400; }

.search-btn {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.82rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background: var(--ink);
    color: var(--paper);
    border: 2px solid var(--ink);
    padding: 0 1.6rem;
    cursor: pointer;
    box-shadow: 3px 3px 0 var(--accent);
    transition: all 0.1s;
    border-radius: 0;
    white-space: nowrap;
}
.search-btn:hover {
    box-shadow: 5px 5px 0 var(--accent);
    transform: translate(-1px, -1px);
}
.search-btn:active {
    box-shadow: 1px 1px 0 var(--accent);
    transform: translate(2px, 2px);
}
.search-tip {
    font-size: 0.75rem;
    color: var(--ghost);
    font-style: italic;
}

/* ── Stats row ── */
.stats-row {
    display: flex;
    gap: 0.75rem;
    margin: 1.5rem 0;
}
.stat-card {
    flex: 1;
    background: var(--white);
    border: 1.5px solid var(--border);
    padding: 0.8rem 1rem;
    text-align: center;
}
.stat-num {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.5rem;
    color: var(--ink);
    line-height: 1;
}
.stat-lbl {
    font-size: 0.65rem;
    color: var(--ghost);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.25rem;
    font-weight: 500;
}

/* ── Section label ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ghost);
    margin-bottom: 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}

/* ── Result cards ── */
.result-card {
    background: var(--paper);
    border: 1.5px solid var(--border);
    border-left: 4px solid var(--accent);
    padding: 1rem 1.2rem;
    margin-bottom: 0.65rem;
    transition: all 0.12s;
    cursor: default;
}
.result-card:hover {
    background: var(--white);
    border-left-color: var(--ink);
    box-shadow: 3px 3px 0 var(--border);
    transform: translateX(2px);
}
.result-rank {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 0.68rem;
    color: var(--accent);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.result-title {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    color: var(--ink);
    line-height: 1.45;
    margin-bottom: 0.5rem;
}
.result-meta { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.badge {
    font-size: 0.68rem;
    font-weight: 500;
    padding: 0.15rem 0.5rem;
    border-radius: 2px;
}
.badge-score {
    background: #fde8d8;
    color: var(--ink);
    font-weight: 700;
}
.badge-gray {
    background: var(--muted);
    color: #6b6660;
}

/* ── Empty / loading states ── */
.empty-state {
    text-align: center;
    padding: 5rem 2rem;
    color: var(--ghost);
}
.empty-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    opacity: 0.3;
}
.empty-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    color: #a09890;
}
.empty-sub { font-size: 0.82rem; margin-top: 0.4rem; }

#loading {
    display: none;
    text-align: center;
    padding: 3rem;
    color: var(--ghost);
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.spinner {
    display: inline-block;
    width: 20px; height: 20px;
    border: 2px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin-right: 0.6rem;
    vertical-align: middle;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* ── Toggle checkbox ── */
.toggle-wrap {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}
.toggle-wrap input[type=checkbox] {
    accent-color: var(--accent);
    width: 14px; height: 14px;
}
.toggle-wrap label {
    font-size: 0.78rem;
    color: #c0bcb4;
    cursor: pointer;
}

/* ── Tech info ── */
.tech-info {
    font-size: 0.68rem;
    color: #4a4740;
    line-height: 1.8;
}
</style>
</head>
<body>

<div class="layout">

  <!-- ── Sidebar ── -->
  <aside class="sidebar">
    <div>
      <div class="logo">Hybrid<span>Search</span></div>
      <div class="tagline">Amazon · 2.25M Products</div>
    </div>

    <div>
      <div class="sb-label">Settings</div>

      <div class="sb-setting">
        <label>Results to show</label>
        <input type="number" id="top-k" value="10" min="5" max="20" step="5"/>
      </div>

      <div class="sb-setting">
        <label>TF-IDF weight: <span class="weight-val" id="tfidf-val">0.30</span></label>
        <input type="range" id="tfidf-weight" min="0" max="1" step="0.05" value="0.3"
               oninput="updateWeights(this.value)"/>
        <div class="weight-display">
          <span>Lexical</span>
          <span>BERT: <span class="weight-val" id="bert-val">0.70</span></span>
        </div>
      </div>

      <div class="toggle-wrap">
        <input type="checkbox" id="show-scores" checked/>
        <label for="show-scores">Show scores</label>
      </div>
      <div class="toggle-wrap">
        <input type="checkbox" id="show-ids"/>
        <label for="show-ids">Show product IDs</label>
      </div>
    </div>

    <div>
      <div class="sb-label">Example Queries</div>
      <button class="example-btn" onclick="setQuery('gaming laptop RTX')">gaming laptop RTX</button>
      <button class="example-btn" onclick="setQuery('wireless noise cancelling headphones')">wireless noise cancelling headphones</button>
      <button class="example-btn" onclick="setQuery('coffee maker under 50 dollars')">coffee maker under 50 dollars</button>
      <button class="example-btn" onclick="setQuery('running shoes for men')">running shoes for men</button>
      <button class="example-btn" onclick="setQuery('iPhone 14 case')">iPhone 14 case</button>
      <button class="example-btn" onclick="setQuery('yoga mat non slip')">yoga mat non slip</button>
      <button class="example-btn" onclick="setQuery('mechanical keyboard RGB')">mechanical keyboard RGB</button>
      <button class="example-btn" onclick="setQuery('air fryer 5 quart')">air fryer 5 quart</button>
    </div>

    <div class="tech-info">
      Stage 1: TF-IDF + FAISS → Top 200<br>
      Stage 2: Cross-Encoder → Top 20<br>
      Bi-encoder: all-MiniLM-L6-v2<br>
      Re-ranker: ms-marco-MiniLM-L-6-v2
    </div>
  </aside>

  <!-- ── Main ── -->
  <main class="main">

    <div class="page-header">
      <div class="page-title">Hybrid<span>Search</span></div>
      <div class="page-sub">TF-IDF · Sentence-BERT · Cross-Encoder Re-Ranking</div>
    </div>

    <!-- Search bar -->
    <div class="search-wrap">
      <input
        class="search-input"
        id="query-input"
        type="text"
        placeholder='Try "gaming laptop" or "wireless earbuds for gym"'
        onkeydown="if(event.key==='Enter') doSearch()"
        autofocus
      />
      <button class="search-btn" onclick="doSearch()">Search →</button>
    </div>
    <div class="search-tip">
      Use natural language — "noise cancelling headphones for travel" works better than just "headphones"
    </div>

    <!-- Loading -->
    <div id="loading">
      <span class="spinner"></span> Searching…
    </div>

    <!-- Results area -->
    <div id="results-area"></div>

  </main>
</div>

<script>
function updateWeights(v) {
    const tfidf = parseFloat(v).toFixed(2);
    const bert  = (1 - parseFloat(v)).toFixed(2);
    document.getElementById('tfidf-val').textContent = tfidf;
    document.getElementById('bert-val').textContent  = bert;
}

function setQuery(q) {
    document.getElementById('query-input').value = q;
    doSearch();
}

async function doSearch() {
    const query     = document.getElementById('query-input').value.trim();
    const topK      = parseInt(document.getElementById('top-k').value);
    const tfidfW    = parseFloat(document.getElementById('tfidf-weight').value);
    const showScores= document.getElementById('show-scores').checked;
    const showIds   = document.getElementById('show-ids').checked;

    if (!query) return;

    document.getElementById('loading').style.display = 'block';
    document.getElementById('results-area').innerHTML = '';

    try {
        const res = await fetch('/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query, top_k: topK,
                tfidf_weight: tfidfW,
                bert_weight: parseFloat((1 - tfidfW).toFixed(2))
            })
        });
        const data = await res.json();
        renderResults(data, showScores, showIds);
    } catch(e) {
        document.getElementById('results-area').innerHTML =
            `<div class="empty-state"><div class="empty-title">Search failed: ${e.message}</div></div>`;
    } finally {
        document.getElementById('loading').style.display = 'none';
    }
}

function renderResults(data, showScores, showIds) {
    const area = document.getElementById('results-area');

    if (data.error) {
        area.innerHTML = `<div class="empty-state"><div class="empty-title">Error: ${data.error}</div></div>`;
        return;
    }

    const results = data.results;
    if (!results || results.length === 0) {
        area.innerHTML = `
          <div class="empty-state">
            <div class="empty-icon">🔍</div>
            <div class="empty-title">No results found</div>
            <div class="empty-sub">Try a different query</div>
          </div>`;
        return;
    }

    // Stats row
    let html = `
      <div class="stats-row">
        <div class="stat-card"><div class="stat-num">${results.length}</div><div class="stat-lbl">Results</div></div>
        <div class="stat-card"><div class="stat-num">${data.latency_ms}ms</div><div class="stat-lbl">Latency</div></div>
        <div class="stat-card"><div class="stat-num">200</div><div class="stat-lbl">Stage 1 candidates</div></div>
        <div class="stat-card"><div class="stat-num">50</div><div class="stat-lbl">Re-ranked</div></div>
      </div>
      <div class="section-label">Search Results — "${data.query}"</div>
    `;

    // Result cards
    results.forEach(r => {
        const scoresHtml = showScores ? `
          <span class="badge badge-score">CE ${r.cross_encoder_score.toFixed(3)}</span>
          <span class="badge badge-score">Fusion ${r.fusion_score.toFixed(3)}</span>
          <span class="badge badge-gray">TF-IDF ${r.tfidf_score.toFixed(3)}</span>
          <span class="badge badge-gray">BERT ${r.bert_score.toFixed(3)}</span>
        ` : '';

        const idHtml = showIds
          ? `<span class="badge badge-gray">ID: ${r.product_id}</span>`
          : '';

        const typeHtml = r.product_type_id
          ? `<span class="badge badge-gray">${r.product_type_id}</span>`
          : '';

        html += `
          <div class="result-card">
            <div class="result-rank">#${r.rank}</div>
            <div class="result-title">${r.title}</div>
            <div class="result-meta">${scoresHtml}${typeHtml}${idHtml}</div>
          </div>`;
    });

    area.innerHTML = html;
}
</script>

</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query        = data.get("query", "").strip()
    top_k        = int(data.get("top_k", 10))
    tfidf_weight = float(data.get("tfidf_weight", 0.3))
    bert_weight  = float(data.get("bert_weight", 0.7))

    if not query:
        return jsonify({"error": "Empty query"}), 400

    # Patch weights dynamically
    import phase2_search as ps
    ps.TFIDF_WEIGHT = tfidf_weight
    ps.BERT_WEIGHT  = bert_weight

    t0 = time.perf_counter()
    try:
        results = engine.search(query, top_k=top_k)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    latency_ms = round((time.perf_counter() - t0) * 1000)

    return jsonify({
        "query":      query,
        "latency_ms": latency_ms,
        "results": [
            {
                "rank":                 r.rank,
                "product_id":          r.product_id,
                "title":               r.title,
                "product_type_id":     r.product_type_id,
                "tfidf_score":         round(r.tfidf_score, 4),
                "bert_score":          round(r.bert_score, 4),
                "fusion_score":        round(r.fusion_score, 4),
                "cross_encoder_score": round(r.cross_encoder_score, 4),
            }
            for r in results
        ]
    })


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n  HybridSearch Flask App")
    print(f"  Open → http://localhost:{args.port}\n")
    app.run(host="0.0.0.0", port=args.port, debug=False)
import os
import re
import json
import html
import time
import sqlite3
import requests
import numpy as np
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
import uvicorn

# === KONFIGURATION ===
DB_PATH = r"C:\ne\ne_wiki.db"
VECTOR_MMAP_FILE = r"C:\ne\ne_vectors_1024.mmap"
META_JSONL_FILE = r"C:\ne\ne_chunks_meta.jsonl"
META_OFFSETS_FILE = r"C:\ne\ne_meta_offsets.npy"

VECTOR_DIM = 1024
OLLAMA_BASE = "http://localhost:11434"
EMBED_MODEL = "bge-m3"

app = FastAPI(title="Nationalencyklopedin 2000 – Lokal Wiki")

# Ladda vektor-mmap och metadata-offsets vid start (om de finns)
vecs_mmap = None
meta_offsets = None
RAG_AVAILABLE = False

def init_rag():
    global vecs_mmap, meta_offsets, RAG_AVAILABLE
    if not (os.path.exists(VECTOR_MMAP_FILE) and os.path.exists(META_JSONL_FILE)):
        print("[Info] Vektorfiler saknas – AI-RAG-fliken inaktiverad tills de finns.")
        return

    num_chunks = os.path.getsize(VECTOR_MMAP_FILE) // (VECTOR_DIM * 4)
    vecs_mmap = np.memmap(VECTOR_MMAP_FILE, dtype="float32", mode="r", shape=(num_chunks, VECTOR_DIM))

    if os.path.exists(META_OFFSETS_FILE):
        meta_offsets = np.load(META_OFFSETS_FILE)
    else:
        print("Bygger byte-offset-index för RAG-metadata (~1 s)...")
        offs = np.zeros(num_chunks, dtype=np.int64)
        with open(META_JSONL_FILE, "rb") as f:
            idx = 0
            while idx < num_chunks:
                offs[idx] = f.tell()
                if not f.readline():
                    break
                idx += 1
        np.save(META_OFFSETS_FILE, offs)
        meta_offsets = offs

    RAG_AVAILABLE = True
    print(f"[OK] RAG-motor redo ({num_chunks:,} vektorer via mmap).")

init_rag()

# def get_db():
    # conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    # conn.row_factory = sqlite3.Row
    # return conn
    
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def sanitize_fts_query(q: str) -> str:
    tokens = re.findall(r"[0-9A-Za-zÅÄÖåäöÉéÜüÆæØø]+", q)
    if not tokens:
        return ""
    return " ".join(f'"{t}"*' for t in tokens[:8])

# === HTML-MALL (Ren encyklopedi-design med ljust/mörkt läge) ===
def render_page(title: str, body_html: str, search_val: str = "", active_tab: str = "wiki") -> HTMLResponse:
    safe_title = html.escape(title)
    safe_q = html.escape(search_val, quote=True)
    page = f"""<!DOCTYPE html>
<html lang="sv">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title} – NE 2000</title>
<style>
  :root {{
    --bg: #f8f9fa; --surface: #ffffff; --text: #1f2328; --muted: #59636e;
    --border: #d0d7de; --accent: #1a56db; --accent-hover: #1e40af;
    --badge-bg: #eef2ff; --badge-text: #1e40af; --shadow: 0 2px 8px rgba(0,0,0,0.06);
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0d1117; --surface: #161b22; --text: #e6edf3; --muted: #8b949e;
      --border: #30363d; --accent: #58a6ff; --accent-hover: #79c0ff;
      --badge-bg: #1f2937; --badge-text: #93c5fd; --shadow: 0 2px 10px rgba(0,0,0,0.4);
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.65;
  }}
  header {{
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 0.75rem 1.25rem; position: sticky; top: 0; z-index: 20;
  }}
  .nav-inner {{
    max-width: 960px; margin: 0 auto; display: flex; flex-wrap: wrap;
    align-items: center; gap: 0.85rem;
  }}
  .brand {{
    font-family: Georgia, "Times New Roman", serif; font-size: 1.3rem; font-weight: 700;
    color: var(--text); text-decoration: none; white-space: nowrap;
  }}
  .brand span {{ color: var(--accent); }}
  .search-wrap {{ position: relative; flex: 1; min-width: 220px; }}
  .search-wrap form {{ display: flex; gap: 0.4rem; }}
  .search-wrap input {{
    width: 100%; padding: 0.5rem 0.75rem; font-size: 0.95rem;
    border: 1px solid var(--border); border-radius: 6px;
    background: var(--bg); color: var(--text);
  }}
  .search-wrap input:focus {{ outline: 2px solid var(--accent); border-color: transparent; }}
  .btn {{
    padding: 0.5rem 0.9rem; font-size: 0.9rem; font-weight: 500;
    border: 1px solid var(--border); border-radius: 6px; cursor: pointer;
    background: var(--surface); color: var(--text); text-decoration: none;
    white-space: nowrap; display: inline-flex; align-items: center;
  }}
  .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .btn-primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .btn-primary:hover {{ background: var(--accent-hover); color: #fff; }}
  .nav-links {{ display: flex; gap: 0.5rem; align-items: center; }}
  .nav-links a.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  #suggestions {{
    position: absolute; top: 100%; left: 0; right: 0; margin-top: 4px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
    box-shadow: var(--shadow); display: none; overflow: hidden; z-index: 30;
  }}
  #suggestions a {{
    display: block; padding: 0.5rem 0.75rem; color: var(--text); text-decoration: none;
    border-bottom: 1px solid var(--border); font-size: 0.92rem;
  }}
  #suggestions a:last-child {{ border-bottom: none; }}
  #suggestions a:hover {{ background: var(--badge-bg); color: var(--accent); }}
  main {{
    max-width: 960px; margin: 1.75rem auto; padding: 0 1.25rem 3rem;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 2rem; box-shadow: var(--shadow);
  }}
  h1 {{
    font-family: Georgia, "Times New Roman", serif; font-size: 2rem;
    margin: 0 0 0.5rem; line-height: 1.25; border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
  }}
  .meta-line {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 1.25rem; }}
  .article-body {{
    font-family: Georgia, "Times New Roman", serif; font-size: 1.08rem;
  }}
  .article-body p {{ margin: 0 0 1rem; }}
  a.ne-link {{ color: var(--accent); text-decoration: none; border-bottom: 1px dotted var(--accent); }}
  a.ne-link:hover {{ border-bottom-style: solid; }}
  .backlinks {{
    margin-top: 2rem; padding-top: 1.25rem; border-top: 1px solid var(--border);
  }}
  .backlinks h3 {{ font-size: 0.95rem; color: var(--muted); margin: 0 0 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tag-list {{ display: flex; flex-wrap: wrap; gap: 0.45rem; }}
  .tag {{
    background: var(--badge-bg); color: var(--badge-text);
    padding: 0.25rem 0.6rem; border-radius: 5px; font-size: 0.85rem; text-decoration: none;
  }}
  .tag:hover {{ text-decoration: underline; }}
  .result-item {{ padding: 1rem 0; border-bottom: 1px solid var(--border); }}
  .result-item:last-child {{ border-bottom: none; }}
  .result-title {{ font-size: 1.15rem; font-weight: 600; color: var(--accent); text-decoration: none; }}
  .result-title:hover {{ text-decoration: underline; }}
  .result-snippet {{ color: var(--muted); font-size: 0.93rem; margin: 0.3rem 0 0; }}
  .score-badge {{
    font-size: 0.78rem; background: var(--badge-bg); color: var(--badge-text);
    padding: 0.15rem 0.45rem; border-radius: 4px; margin-left: 0.4rem; vertical-align: middle;
  }}
  .rag-box {{ display: flex; flex-direction: column; gap: 0.8rem; }}
  .rag-controls {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
  .rag-controls input {{ flex: 1; min-width: 240px; padding: 0.65rem 0.85rem; font-size: 1rem; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--text); }}
  .rag-controls select {{ padding: 0.6rem; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--text); }}
  #rag-answer {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 1.25rem; white-space: pre-wrap; display: none;
  }}
</style>
</head>
<body>
<header>
  <div class="nav-inner">
    <a class="brand" href="/">NE <span>2000</span></a>
    <div class="search-wrap">
      <form action="/search" method="get" autocomplete="off">
        <input id="q-input" type="search" name="q" value="{safe_q}" placeholder="Slå upp i Nationalencyklopedin (176 511 artiklar)...">
        <button class="btn btn-primary" type="submit">Sök</button>
      </form>
      <div id="suggestions"></div>
    </div>
    <div class="nav-links">
      <a class="btn {'active' if active_tab=='rag' else ''}" href="/rag">Fråga NE (AI)</a>
      <a class="btn" href="/random">Slumpa</a>
    </div>
  </div>
</header>
<main>
  {body_html}
</main>
<script>
const qInput = document.getElementById('q-input');
const suggBox = document.getElementById('suggestions');
let timer = null;
qInput.addEventListener('input', () => {{
  clearTimeout(timer);
  const val = qInput.value.trim();
  if (val.length < 2) {{ suggBox.style.display = 'none'; return; }}
  timer = setTimeout(async () => {{
    const res = await fetch('/api/suggest?q=' + encodeURIComponent(val));
    const items = await res.json();
    if (!items.length) {{ suggBox.style.display = 'none'; return; }}
    suggBox.innerHTML = items.map(i => `<a href="/article/${{i.id}}">${{i.title}}</a>`).join('');
    suggBox.style.display = 'block';
  }}, 120);
}});
document.addEventListener('click', (e) => {{
  if (!e.target.closest('.search-wrap')) suggBox.style.display = 'none';
}});
</script>
</body>
</html>"""
    return HTMLResponse(page)

# === WIKI-ROUTES ===
@app.get("/", response_class=HTMLResponse)
def home():
    conn = get_db()
    total_art = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    total_links = conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    samples = conn.execute("SELECT id, title FROM articles ORDER BY RANDOM() LIMIT 12").fetchall()
    conn.close()

    tags = "".join(f'<a class="tag" href="/article/{r["id"]}">{html.escape(r["title"])}</a>' for r in samples)
    body = f"""
    <div class="card">
      <h1>Nationalencyklopedin (2000)</h1>
      <p class="meta-line">Lokal självhostad encyklopedi &bull; <strong>{total_art:,}</strong> artiklar &bull; <strong>{total_links:,}</strong> korsreferenser &bull; 100 % offline</p>
      <p>Sök direkt på uppslagsord i fältet ovan, klicka dig fram via korsreferenser eller använd <strong>Fråga NE (AI)</strong> för semantisk vektorsökning och lokal RAG via Ollama.</p>
      <div class="backlinks">
        <h3>Urval ur uppslagsverket</h3>
        <div class="tag-list">{tags}</div>
      </div>
    </div>
    """
    return render_page("Startsida", body)

@app.get("/random")
def random_article():
    conn = get_db()
    row = conn.execute("SELECT id FROM articles ORDER BY RANDOM() LIMIT 1").fetchone()
    conn.close()
    return RedirectResponse(url=f"/article/{row['id']}")

@app.get("/article/{article_id}", response_class=HTMLResponse)
def view_article(article_id: int):
    conn = get_db()
    art = conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
    if not art:
        conn.close()
        raise HTTPException(status_code=404, detail="Artikeln hittades inte")

    backlinks = conn.execute("""
        SELECT DISTINCT a.id, a.title
        FROM links l
        JOIN articles a ON a.id = l.from_id
        WHERE l.to_id = ?
        ORDER BY a.title COLLATE NOCASE
        LIMIT 30
    """, (article_id,)).fetchall()
    conn.close()

    bl_html = ""
    if backlinks:
        tags = "".join(f'<a class="tag" href="/article/{r["id"]}">{html.escape(r["title"])}</a>' for r in backlinks)
        bl_html = f"""
        <div class="backlinks">
          <h3>Artiklar som länkar hit ({len(backlinks)}{'+' if len(backlinks)==30 else ''})</h3>
          <div class="tag-list">{tags}</div>
        </div>"""

    body = f"""
    <div class="card">
      <h1>{html.escape(art['title'])}</h1>
      <div class="meta-line">Artikel-ID #{art['id']} &bull; Nationalencyklopedin (2000)</div>
      <div class="article-body">{art['text_html']}</div>
      {bl_html}
    </div>
    """
    return render_page(art["title"], body)

@app.get("/api/suggest")
def suggest(q: str = Query("", min_length=1)):
    conn = get_db()
    rows = conn.execute(
        "SELECT id, title FROM articles WHERE title LIKE ? COLLATE NOCASE ORDER BY LENGTH(title), title LIMIT 10",
        (q + "%",)
    ).fetchall()
    conn.close()
    return [{"id": r["id"], "title": r["title"]} for r in rows]

@app.get("/search", response_class=HTMLResponse)
def search(q: str = Query("")):
    q = q.strip()
    if not q:
        return RedirectResponse("/")

    t0 = time.perf_counter()
    conn = get_db()
    # Exakt titelträff först
    exact = conn.execute(
        "SELECT id, title, text_plain FROM articles WHERE title LIKE ? COLLATE NOCASE ORDER BY LENGTH(title) LIMIT 5",
        (q + "%",)
    ).fetchall()

    fts_q = sanitize_fts_query(q)
    fts_rows = []
    if fts_q:
        fts_rows = conn.execute("""
            SELECT a.id, a.title, a.text_plain
            FROM articles_fts f
            JOIN articles a ON a.id = f.rowid
            WHERE articles_fts MATCH ?
            ORDER BY bm25(articles_fts, 10.0, 1.0)
            LIMIT 30
        """, (fts_q,)).fetchall()
    conn.close()
    ms = (time.perf_counter() - t0) * 1000

    seen = set()
    merged = []
    for r in list(exact) + list(fts_rows):
        if r["id"] not in seen:
            seen.add(r["id"])
            merged.append(r)

    items_html = ""
    for r in merged[:30]:
        snip = html.escape(r["text_plain"][:240]) + ("..." if len(r["text_plain"]) > 240 else "")
        items_html += f"""
        <div class="result-item">
          <a class="result-title" href="/article/{r['id']}">{html.escape(r['title'])}</a>
          <p class="result-snippet">{snip}</p>
        </div>"""

    if not items_html:
        items_html = "<p>Inga exakta textträffar. Prova <strong>Fråga NE (AI)</strong> för semantisk sökning!</p>"

    body = f"""
    <div class="card">
      <h1>Sökresultat för &ldquo;{html.escape(q)}&rdquo;</h1>
      <div class="meta-line">{len(merged)} träffar ({ms:.1f} ms via SQLite FTS5)</div>
      {items_html}
    </div>
    """
    return render_page(f"Sök: {q}", body, search_val=q)

# === AI-RAG ROUTES ===
@app.get("/api/models")
def list_ollama_models():
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", []) if "embed" not in m["name"] and "bge" not in m["name"]]
        return {"models": models}
    except Exception:
        return {"models": []}

@app.get("/rag", response_class=HTMLResponse)
def rag_page():
    if not RAG_AVAILABLE:
        return render_page("Fråga NE (AI)", '<div class="card"><h1>AI-RAG ej aktiv</h1><p>Hittade inte <code>ne_vectors_1024.mmap</code>.</p></div>', active_tab="rag")

    body = """
    <div class="card">
      <h1>Fråga Nationalencyklopedin (AI-RAG)</h1>
      <div class="meta-line">Semantisk sökning i 208 909 vektorer (<code>bge-m3</code> via mmap) + lokal Ollama-syntes</div>
      <div class="rag-box">
        <div class="rag-controls">
          <input id="rag-q" type="text" placeholder="T.ex. Hur fungerar ett kärnkraftverk? eller Vilka regementen fanns i Örebro?">
          <select id="rag-model">
            <option value="">Endast vektorsökning (snabbast)</option>
          </select>
          <button class="btn btn-primary" onclick="runRag()">Fråga NE</button>
        </div>
        <div id="rag-status" class="meta-line" style="margin:0;"></div>
        <div id="rag-answer"></div>
        <div id="rag-sources"></div>
      </div>
    </div>
    <script>
    fetch('/api/models').then(r => r.json()).then(d => {
      const sel = document.getElementById('rag-model');
      d.models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m; opt.textContent = 'RAG-svar med ' + m;
        sel.appendChild(opt);
      });
    });
    document.getElementById('rag-q').addEventListener('keydown', e => { if (e.key === 'Enter') runRag(); });
    async function runRag() {
      const q = document.getElementById('rag-q').value.trim();
      const model = document.getElementById('rag-model').value;
      if (!q) return;
      const status = document.getElementById('rag-status');
      const ansBox = document.getElementById('rag-answer');
      const srcBox = document.getElementById('rag-sources');
      status.textContent = model ? 'Söker i vektorerna och genererar svar med ' + model + '...' : 'Söker i 208 909 vektorer...';
      ansBox.style.display = 'none'; srcBox.innerHTML = '';
      try {
        const res = await fetch('/api/rag?q=' + encodeURIComponent(q) + '&model=' + encodeURIComponent(model));
        const data = await res.json();
        status.textContent = `GPU-Embed: ${data.t_embed_ms} ms | Vektorsökning (mmap): ${data.t_search_ms} ms | Disk-lookup: ${data.t_disk_ms} ms` + (data.t_llm_ms ? ` | LLM: ${data.t_llm_ms} ms` : '');
        if (data.answer) {
          ansBox.textContent = data.answer;
          ansBox.style.display = 'block';
        }
        srcBox.innerHTML = '<h3>Källartiklar ur NE 2000</h3>' + data.sources.map((s, i) => `
          <div class="result-item">
            <a class="result-title" href="/article/${s.article_id}">#${i+1} ${s.title}</a>
            <span class="score-badge">Likhet: ${s.score.toFixed(3)}</span>
            <p class="result-snippet">${s.snippet}</p>
          </div>`).join('');
      } catch (err) {
        status.textContent = 'Fel vid sökning: ' + err;
      }
    }
    </script>
    """
    return render_page("Fråga NE (AI)", body, active_tab="rag")

@app.get("/api/rag")
def api_rag(q: str = Query(..., min_length=1), model: str = Query("")):
    if not RAG_AVAILABLE:
        raise HTTPException(status_code=503, detail="RAG-vektorer saknas")

    # 1. Embedda frågan
    t0 = time.perf_counter()
    r = requests.post(f"{OLLAMA_BASE}/api/embed", json={"model": EMBED_MODEL, "input": [q]}, timeout=60)
    r.raise_for_status()
    q_vec = np.array(r.json()["embeddings"][0], dtype=np.float32)
    norm = np.linalg.norm(q_vec)
    if norm > 0:
        q_vec /= norm
    t_embed = (time.perf_counter() - t0) * 1000

    # 2. Cosine similarity direkt mot mmap-filen
    t1 = time.perf_counter()
    scores = np.dot(vecs_mmap, q_vec)
    top_k = 5
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    t_search = (time.perf_counter() - t1) * 1000

    # 3. Hämta vinnande chunks från disken via byte-offsets
    t2 = time.perf_counter()
    sources = []
    with open(META_JSONL_FILE, "rb") as mf:
        for idx in top_idx:
            mf.seek(int(meta_offsets[int(idx)]))
            item = json.loads(mf.readline().decode("utf-8"))
            clean_snip = item["text"].replace(f"Uppslagsord: {item['title']}\n", "")
            sources.append({
                "article_id": item["article_id"],
                "title": item["title"],
                "score": float(scores[idx]),
                "text": item["text"],
                "snippet": html.escape(clean_snip[:320]) + ("..." if len(clean_snip) > 320 else "")
            })
    t_disk = (time.perf_counter() - t2) * 1000

    # 4. Valfritt LLM-svar
    answer = None
    t_llm = None
    if model.strip():
        t3 = time.perf_counter()
        ctx = "\n\n---\n\n".join(f"[{s['title']}]\n{s['text']}" for s in sources)
        prompt = (
            "Du är en svensk uppslagsboksassistent för Nationalencyklopedin (år 2000). "
            "Besvara frågan tydligt och sakligt ENDAST utifrån källutdragen nedan, och nämn vilka artiklar du bygger svaret på.\n\n"
            f"KÄLLOR:\n{ctx}\n\nFRÅGA: {q}\n\nSVAR:"
        )
        # gen = requests.post(
            # f"{OLLAMA_BASE}/api/generate",
            # json={"model": model.strip(), "prompt": prompt, "stream": False},
            # timeout=180
        # )
        gen = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={
                "model": model.strip(),
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192}
            },
            timeout=180
        )


        gen.raise_for_status()
        answer = gen.json().get("response", "").strip()
        t_llm = round((time.perf_counter() - t3) * 1000, 1)

    return {
        "t_embed_ms": round(t_embed, 1),
        "t_search_ms": round(t_search, 1),
        "t_disk_ms": round(t_disk, 2),
        "t_llm_ms": t_llm,
        "answer": answer,
        "sources": [{k: v for k, v in s.items() if k != "text"} for s in sources]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
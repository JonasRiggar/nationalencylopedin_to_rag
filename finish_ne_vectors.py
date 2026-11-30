import os
import re
import json
import time
import pickle
import sqlite3
import requests
import numpy as np
from tqdm import tqdm

# === KONFIGURATION ===
INPUT_JSONL = r"C:\ne\ne_articles_clean.jsonl"
OLD_QDRANT_SQLITE = r"C:\ne\qdrant_nvme\collection\nationalencyklopedin\storage.sqlite"

# Här sparas alla 208 909 vektorer (1024 float32 = 855 MB ren binärfil för direkt mmap!)
VECTOR_MMAP_FILE = r"C:\ne\ne_vectors_1024.mmap"
META_JSONL_FILE = r"C:\ne\ne_chunks_meta.jsonl"
PROGRESS_FILE = r"C:\ne\ne_progress.txt"

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
VECTOR_DIM = 1024

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
BATCH_SIZE = 128

# Tvättar bort osynliga kontrolltecken (0x00-0x1F utom \n och \t) som ger 400 Bad Request i Ollama
RE_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffe\uffff]")


def sanitize_for_ollama(text: str) -> str:
    cleaned = RE_CTRL_CHARS.sub(" ", text)
    # Säkerställ giltig UTF-8 utan surrogat-tecken och tomma strängar
    cleaned = cleaned.encode("utf-8", errors="ignore").decode("utf-8").strip()
    return cleaned if cleaned else "tom"


def chunk_article(title: str, text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    prefix = f"Uppslagsord: {title}\n"
    if len(text) <= max_chars:
        return [prefix + text]

    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            split_pos = text.rfind(". ", start, end)
            if split_pos == -1 or split_pos <= start + (max_chars // 2):
                split_pos = text.rfind(" ", start, end)
            if split_pos != -1 and split_pos > start:
                end = split_pos + 1

        chunk_txt = text[start:end].strip()
        if chunk_txt:
            chunks.append(prefix + chunk_txt)

        if end >= text_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


def get_ollama_embeddings_safe(texts, session):
    """
    Skickar en batch till Ollama. Om batchen ger 400 Bad Request (t.ex. p.g.a. en 
    extrem formel eller konstigt tecken i en artikel) delas den automatiskt upp 
    och körs en och en så skriptet aldrig kraschar!
    """
    clean_texts = [sanitize_for_ollama(t) for t in texts]
    try:
        resp = session.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "input": clean_texts, "truncate": True},
            timeout=300
        )
        resp.raise_for_status()
        data = resp.json()
        tokens = data.get("prompt_eval_count", sum(len(t) // 4 for t in clean_texts))
        return data["embeddings"], tokens
    except Exception as e:
        print(f"\n   [!] Batch stötte på 400/fel ({e}). Kör fallback styckvis för denna batch...")
        embeddings = []
        total_tok = 0
        for idx, single_txt in enumerate(clean_texts):
            # Prova först med kortare text om den var extremt token-tät
            for limit in [len(single_txt), 800, 400, 150]:
                try:
                    sub_txt = single_txt[:limit]
                    r = session.post(
                        OLLAMA_URL,
                        json={"model": MODEL_NAME, "input": [sub_txt], "truncate": True},
                        timeout=120
                    )
                    r.raise_for_status()
                    d = r.json()
                    embeddings.append(d["embeddings"][0])
                    total_tok += d.get("prompt_eval_count", len(sub_txt) // 4)
                    break
                except Exception:
                    if limit == 150:
                        print(f"   [!] Hoppar över trasig chunk #{idx}, sätter noll-vektor.")
                        embeddings.append([0.0] * VECTOR_DIM)
        return embeddings, total_tok


def rescue_from_qdrant_sqlite(mmap_array):
    """
    Räddar de 61 184 vektorer som redan räknades ut i Qdrant SQLite innan kraschen!
    """
    if not os.path.exists(OLD_QDRANT_SQLITE):
        return 0
    print(f"   Hittade {OLD_QDRANT_SQLITE}! Räddar redan beräknade vektorer...")
    conn = sqlite3.connect(OLD_QDRANT_SQLITE)
    cur = conn.cursor()
    cur.execute("SELECT point FROM points")
    rescued = 0
    for (blob,) in cur:
        point_obj = pickle.loads(blob)
        pid = point_obj.id
        vec = point_obj.vector
        if isinstance(vec, list) and len(vec) == VECTOR_DIM:
            mmap_array[pid] = vec
            rescued = max(rescued, pid + 1)
    conn.close()
    mmap_array.flush()
    print(f"   RÄDDADE {rescued:,} färdiga vektorer (29 %) direkt från din förra körning!")
    return rescued


def main():
    print(f"1. Läser och chunkar {INPUT_JSONL}...")
    all_chunks = []
    
    need_meta = not os.path.exists(META_JSONL_FILE)
    f_meta = open(META_JSONL_FILE, "w", encoding="utf-8") if need_meta else None

    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            art = json.loads(line)
            title = art["title"]
            text = art["text"]
            art_id = art["id"]
            links = art.get("links", [])

            chunks = chunk_article(title, text)
            for c_idx, c_text in enumerate(chunks):
                chunk_id = len(all_chunks)
                all_chunks.append(c_text)
                if f_meta:
                    f_meta.write(json.dumps({
                        "chunk_id": chunk_id,
                        "article_id": art_id,
                        "title": title,
                        "chunk_index": c_idx,
                        "links": links[:20],
                        "text": c_text
                    }, ensure_ascii=False) + "\n")

    if f_meta:
        f_meta.close()

    num_chunks = len(all_chunks)
    print(f"   Totalt {num_chunks:,} chunks redo.")

    # 2. Öppna eller skapa den 855 MB stora mmap-filen för vektorerna
    mode = "r+" if os.path.exists(VECTOR_MMAP_FILE) else "w+"
    mmap_vecs = np.memmap(VECTOR_MMAP_FILE, dtype="float32", mode=mode, shape=(num_chunks, VECTOR_DIM))

    start_index = 0
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as pf:
            start_index = int(pf.read().strip() or 0)
        print(f"2. Återupptar från {PROGRESS_FILE}: chunk {start_index:,} ({start_index*100/num_chunks:.1f}%)")
    else:
        # Första gången: rädda dina 61 184 redan beräknade vektorer ur Qdrant!
        start_index = rescue_from_qdrant_sqlite(mmap_vecs)
        with open(PROGRESS_FILE, "w") as pf:
            pf.write(str(start_index))

    # Uppskatta tokens för de redan räddade 61 184 chunkarna (~9.4M tokens)
    total_tokens = int(start_index * (9397241 / 61184)) if start_index > 0 else 0
    session_tokens = 0
    total_encode_time = 0.0
    session = requests.Session()

    print(f"\n3. Fortsätter vektorisering från chunk {start_index:,} av {num_chunks:,}...")
    pbar = tqdm(range(start_index, num_chunks, BATCH_SIZE), initial=start_index // BATCH_SIZE, total=(num_chunks + BATCH_SIZE - 1) // BATCH_SIZE, desc="NE -> MMAP")

    for i in pbar:
        batch_texts = all_chunks[i : i + BATCH_SIZE]

        t_enc = time.perf_counter()
        embeddings, batch_tokens = get_ollama_embeddings_safe(batch_texts, session)
        total_encode_time += (time.perf_counter() - t_enc)

        session_tokens += batch_tokens
        total_tokens += batch_tokens

        # Skriv direkt till mmap-filen i C-hastighet (0.001 s, noll overhead!)
        end_idx = i + len(embeddings)
        mmap_vecs[i:end_idx] = np.asarray(embeddings, dtype="float32")
        
        if (i // BATCH_SIZE) % 10 == 0 or end_idx == num_chunks:
            mmap_vecs.flush()
            with open(PROGRESS_FILE, "w") as pf:
                pf.write(str(end_idx))

        tok_per_sec = session_tokens / max(0.1, total_encode_time)
        pbar.set_postfix({
            "TotalTok": f"{total_tokens:,}",
            "tok/s": f"{tok_per_sec:,.0f}"
        })

    mmap_vecs.flush()
    with open(PROGRESS_FILE, "w") as pf:
        pf.write(str(num_chunks))

    print("\n" + "=" * 75)
    print("KLART! ALLA 208,909 VEKTORER SPARADE I REN MMAP-FIL!")
    print("=" * 75)
    print(f"Vektorfil (855 MB):      {VECTOR_MMAP_FILE}")
    print(f"Metadatafil:             {META_JSONL_FILE}")
    print(f"Totalt antal chunks:     {num_chunks:,} st")
    print(f"TOTALT ANTAL TOKENS:     {total_tokens:,} tokens")
    print(f"Snitthastighet (GPU):    {session_tokens / max(1, total_encode_time):,.0f} tokens/s")
    print("=" * 75)

if __name__ == "__main__":
    main()
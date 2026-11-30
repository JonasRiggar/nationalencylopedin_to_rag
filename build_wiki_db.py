import os
import re
import html
import time
import struct
import sqlite3

DATA_DIR = r"C:\ne\Data"
DB_PATH = r"C:\ne\ne_wiki.db"

RAW_KEY_NE = bytes.fromhex(
    "44 36 b2 29 29 21 2a 64 2b 29 64 01 28 2d 2a 68 "
    "64 20 36 b2 29 29 21 2a 64 37 2b 29 64 25 28 20 "
    "36 2d 23 64 26 28 21 32 64 37 25 2a 2a 6a"
)

def build_fast_xor_streams(key: bytes, max_len: int = 262144):
    klen = len(key)
    return [key[seed:] + (key * ((max_len // klen) + 2)) for seed in range(klen - 1)]

XOR_STREAMS = build_fast_xor_streams(RAW_KEY_NE)

def fast_xor_decrypt(data: bytes, seed: int) -> bytes:
    stream = XOR_STREAMS[seed % 45][:len(data)]
    return (int.from_bytes(data, "little") ^ int.from_bytes(stream, "little")).to_bytes(len(data), "little")

RE_LINK = re.compile(r"\\LA(\d+)\\0¤?(?:\\[a-zA-Z0-9])*([^\\]+?)\\l\\u")
RE_BOLD = re.compile(r"\\F(.*?)\\!")
RE_ITALIC = re.compile(r"\\K\\f(.*?)\\!")
RE_MATH_MINUS = re.compile(r'(\d)"(\d+)')
RE_LEFTOVER_LINK = re.compile(r"\\LA(\d+)\\0¤?")
RE_CODES = re.compile(r"\\(?:[A-Za-z!½§0-9]|1[0-9A-Za-zÉÈ]|E[0-9]|I\\[§0-9]+\\i)")
RE_HTML_TAGS = re.compile(r"<[^>]+>")

def format_ne_article(raw_bytes: bytes):
    txt = html.escape(raw_bytes.rstrip(b"\x00").decode("cp1252", errors="replace"), quote=False)
    found_links = set()

    def repl_link(m):
        target_id = int(m.group(1))
        found_links.add(target_id)
        return f'<a class="ne-link" href="/article/{target_id}">{m.group(2)}</a>'

    txt = RE_LINK.sub(repl_link, txt)
    txt = RE_LEFTOVER_LINK.sub("", txt)
    txt = RE_BOLD.sub(r"<strong>\1</strong>", txt)
    txt = RE_ITALIC.sub(r"<em>\1</em>", txt)
    txt = txt.replace(r"\_", "&nbsp;").replace(r"\|[", "")
    txt = RE_MATH_MINUS.sub(r"\1<sup>&minus;\2</sup>", txt)
    txt = RE_CODES.sub("", txt).replace("_", "")

    txt = txt.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in txt.split("\n") if p.strip()]
    text_html = "".join(f"<p>{p}</p>" for p in paragraphs)
    plain = html.unescape(RE_HTML_TAGS.sub("", text_html).replace("&nbsp;", " ").replace("&minus;", "-"))
    return text_html, plain, found_links

def get_subfile_info(big_path: str, target_name: str):
    with open(big_path, "rb") as f:
        count = struct.unpack("<H", f.read(2))[0]
        for _ in range(count):
            entry = f.read(268)
            size, offset = struct.unpack("<II", entry[:8])
            name = entry[8:].split(b"\x00")[0].decode("latin-1", errors="replace")
            if target_name.lower() in name.lower():
                return offset, size
    raise FileNotFoundError(target_name)

def main():
    t0 = time.perf_counter()
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous = OFF")
    cur.execute("PRAGMA journal_mode = MEMORY")
    cur.execute("PRAGMA temp_store = MEMORY")

    cur.executescript("""
        CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT NOT NULL, text_html TEXT NOT NULL, text_plain TEXT NOT NULL);
        CREATE TABLE links (from_id INTEGER NOT NULL, to_id INTEGER NOT NULL);
        CREATE VIRTUAL TABLE articles_fts USING fts5(title, text_plain, content='articles', content_rowid='id', tokenize='unicode61');
    """)

    ad_path = os.path.join(DATA_DIR, "ad.big")
    hdd_path = os.path.join(DATA_DIR, "HDD.BIG")
    ctx_off, _ = get_subfile_info(ad_path, "ne.ctx")
    cat_off, _ = get_subfile_info(hdd_path, "ne.cat")

    print("Bygger NE Wiki-databas...")
    articles_batch, links_batch = [], []
    count = 0

    with open(ad_path, "rb") as f_ad, open(hdd_path, "rb") as f_hdd:
        f_ad.seek(ctx_off)
        num_ctx = struct.unpack("<I", f_ad.read(4))[0]
        ctx_offsets = struct.unpack(f"<{num_ctx}I", f_ad.read(num_ctx * 4))

        f_hdd.seek(cat_off)
        num_cat = struct.unpack("<I", f_hdd.read(4))[0]
        cat_offsets = struct.unpack(f"<{num_cat}I", f_hdd.read(num_cat * 4))

        for idx in range(2, num_ctx - 1):
            a_start, a_end = ctx_offsets[idx], ctx_offsets[idx + 1]
            if a_end <= a_start:
                continue

            art_id = idx - 1
            if art_id + 1 < num_cat:
                t_start, t_end = cat_offsets[art_id], cat_offsets[art_id + 1]
                f_hdd.seek(cat_off + t_start)
                title = re.sub(r"\s+", " ", f_hdd.read(t_end - t_start)[1:].decode("cp1252", errors="replace").strip())
            else:
                title = f"Artikel {art_id}"

            f_ad.seek(ctx_off + a_start)
            dec = fast_xor_decrypt(f_ad.read(a_end - a_start), art_id)
            text_html, text_plain, target_ids = format_ne_article(dec)
            if not text_plain:
                continue

            articles_batch.append((art_id, title, text_html, text_plain))
            for tid in target_ids:
                if tid != art_id:
                    links_batch.append((art_id, tid))
            count += 1

            if len(articles_batch) >= 10000:
                cur.executemany("INSERT INTO articles VALUES (?, ?, ?, ?)", articles_batch)
                cur.executemany("INSERT INTO links VALUES (?, ?)", links_batch)
                articles_batch.clear()
                links_batch.clear()
                print(f"  -> {count:,} artiklar ({time.perf_counter() - t0:.1f} s)")

        if articles_batch:
            cur.executemany("INSERT INTO articles VALUES (?, ?, ?, ?)", articles_batch)
            cur.executemany("INSERT INTO links VALUES (?, ?)", links_batch)

    print("Bygger sökindex (FTS5) och backlinks...")
    cur.execute("CREATE INDEX idx_articles_title ON articles(title COLLATE NOCASE)")
    cur.execute("CREATE INDEX idx_links_to ON links(to_id)")
    cur.execute("CREATE INDEX idx_links_from ON links(from_id)")
    cur.execute("INSERT INTO articles_fts(articles_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()
    print(f"\nKLART på {time.perf_counter() - t0:.1f} s! ({os.path.getsize(DB_PATH)/1024/1024:.1f} MB, {count:,} artiklar)")

if __name__ == "__main__":
    main()
import os
import re
import json
import time
import struct

DATA_DIR = r"C:\ne\Data"
OUTPUT_FILE = r"C:\ne\ne_articles.jsonl"

# De 46 råa nyckelbytena ur ne.exe (0x2bdd10)
RAW_KEY_NE = bytes.fromhex(
    "44 36 b2 29 29 21 2a 64 2b 29 64 01 28 2d 2a 68 "
    "64 20 36 b2 29 29 21 2a 64 37 2b 29 64 25 28 20 "
    "36 2d 23 64 26 28 21 32 64 37 25 2a 2a 6a"
)

def build_fast_xor_streams(key: bytes, max_len: int = 262144):
    """
    Förberäknar de 45 möjliga nyckelströmmarna så vi kan XOR:a 
    hela artiklar i C-hastighet via int.from_bytes / bytes-slicing.
    """
    klen = len(key) # 46
    streams = []
    for seed in range(klen - 1): # 0..44
        # Första blocket börjar på index 'seed' upp till 45, därefter repeteras hela 46-bytesnyckeln
        prefix = key[seed:]
        repeats = (max_len // klen) + 2
        stream = prefix + (key * repeats)
        streams.append(stream)
    return streams

XOR_STREAMS = build_fast_xor_streams(RAW_KEY_NE)

def fast_xor_decrypt(data: bytes, seed: int) -> bytes:
    stream = XOR_STREAMS[seed % 45][:len(data)]
    # Snabb XOR i Python via stora heltal (C-optimerat i CPython)
    a = int.from_bytes(data, "little")
    b = int.from_bytes(stream, "little")
    return (a ^ b).to_bytes(len(data), "little")

# Regex-mönster för att städa NE:s interna formateringskoder till ren text
RE_LINK = re.compile(r"\\LA\d+\x00¤?(?:\\[a-zA-Z])*([^\\]+)\\l\\u")
RE_CODES = re.compile(r"\\(?:[A-Za-z!½§0-9]|1[0-9A-Za-zÉÈ]|E[0-9]|I\\[§0-9]+\\i)")

def clean_ne_text(raw_bytes: bytes) -> str:
    # Ta bort avslutande noll-byte och avkoda som Windows-1252 (svensk Latin-1)
    txt = raw_bytes.rstrip(b"\x00").decode("cp1252", errors="replace")
    
    # 1. Gör om korsreferenser (\LA7654\0¤\h\U\f\kar\l\u -> ar)
    txt = RE_LINK.sub(r"\1", txt)
    
    # 2. Ta bort styrkoder (\F, \!, \K, \f, \a, \e, etc.)
    txt = RE_CODES.sub("", txt)
    
    # 3. Städa ev. kvarvarande enstaka backslash-koder och radbrytningar
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    return txt

def get_subfile_info(big_path: str, target_name: str):
    with open(big_path, "rb") as f:
        count = struct.unpack("<H", f.read(2))[0]
        for _ in range(count):
            entry = f.read(268)
            size, offset = struct.unpack("<II", entry[:8])
            name = entry[8:].split(b"\x00")[0].decode("latin-1", errors="replace")
            if target_name.lower() in name.lower():
                return offset, size
    raise FileNotFoundError(f"Hittade inte {target_name} i {big_path}")

def export_all_articles():
    t0 = time.perf_counter()
    ad_path = os.path.join(DATA_DIR, "ad.big")
    hdd_path = os.path.join(DATA_DIR, "HDD.BIG")
    
    ctx_off, ctx_size = get_subfile_info(ad_path, "ne.ctx")
    cat_off, cat_size = get_subfile_info(hdd_path, "ne.cat")
    
    with open(ad_path, "rb") as f_ad, \
         open(hdd_path, "rb") as f_hdd, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as f_out:
        
        # Läs offset-tabellen för ne.ctx
        f_ad.seek(ctx_off)
        num_ctx = struct.unpack("<I", f_ad.read(4))[0]
        ctx_offsets = struct.unpack(f"<{num_ctx}I", f_ad.read(num_ctx * 4))
        
        # Läs offset-tabellen för ne.cat (titlar)
        f_hdd.seek(cat_off)
        num_cat = struct.unpack("<I", f_hdd.read(4))[0]
        cat_offsets = struct.unpack(f"<{num_cat}I", f_hdd.read(num_cat * 4))
        
        print(f"Startar extrahering av {num_ctx:,} poster ur ne.ctx...")
        exported = 0
        total_chars = 0
        
        for idx in range(2, num_ctx - 1):
            a_start = ctx_offsets[idx]
            a_end = ctx_offsets[idx + 1]
            a_len = a_end - a_start
            if a_len <= 0:
                continue
                
            # Läs titel ur ne.cat (index idx - 1)
            t_idx = idx - 1
            if t_idx + 1 < num_cat:
                t_start = cat_offsets[t_idx]
                t_end = cat_offsets[t_idx + 1]
                f_hdd.seek(cat_off + t_start)
                t_raw = f_hdd.read(t_end - t_start)
                title = t_raw[1:].decode("cp1252", errors="replace").strip()
            else:
                title = f"Artikel {idx}"
                
            # Läs och dekryptera artikel ur ne.ctx
            f_ad.seek(ctx_off + a_start)
            a_raw = f_ad.read(a_len)
            dec_bytes = fast_xor_decrypt(a_raw, idx - 1)
            
            clean_txt = clean_ne_text(dec_bytes)
            if not clean_txt:
                continue
                
            record = {
                "id": t_idx,
                "title": title,
                "text": clean_txt
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
            total_chars += len(clean_txt)
            
            if exported % 25000 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  -> {exported:,} artiklar klara ({elapsed:.1f} s)...")
                
    total_time = time.perf_counter() - t0
    est_tokens = int(total_chars / 4.2)
    print("\n" + "=" * 70)
    print(f"KLART PÅ {total_time:.2f} SEKUNDER!")
    print(f"Exporterade artiklar: {exported:,} st -> {OUTPUT_FILE}")
    print(f"Total ren textmängd:  {total_chars:,} tecken (~{total_chars/1024/1024:.1f} MB)")
    print(f"Uppskattade tokens:   ~{est_tokens:,} tokens")
    print("=" * 70)

if __name__ == "__main__":
    export_all_articles()
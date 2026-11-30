import re
import json

INPUT_FILE = r"C:\ne\ne_articles.jsonl"
CLEAN_FILE = r"C:\ne\ne_articles_clean.jsonl"

# 1. Hitta alla korsreferenser av typen A13480¤barockstämning
RE_FIND_LINKS = re.compile(r"\bA(\d+)¤")

# 2. Ersätt 10"18 (i potenser) med 10^-18
RE_MATH_MINUS = re.compile(r'(\d)"(\d)')

def polish_text(text: str):
    # Extrahera alla länkade artikel-IDn som heltal
    links = [int(m) for m in RE_FIND_LINKS.findall(text)]
    
    # Ta bort A12345¤ framför det länkade ordet
    text = RE_FIND_LINKS.sub("", text)
    
    # Byt ut \_ mot vanligt mellanslag (t.ex. 90\_000 -> 90 000)
    text = text.replace(r"\_", " ")
    
    # Ta bort kvarvarande specialsekvenser som \|[ (receptsymbolen i art 20)
    text = text.replace(r"\|[", "")
    
    # Fixa potenser som 10"18 -> 10^-18
    text = RE_MATH_MINUS.sub(r"\1^-\2", text)
    
    # Ta bort betonings-understreck inne i ord (t.ex. a_na -> ana)
    text = text.replace("_", "")
    
    # Städa dubbla mellanslag
    text = re.sub(r"\s+", " ", text).strip()
    return text, links

count = 0
total_chars = 0

with open(INPUT_FILE, "r", encoding="utf-8") as fin, \
     open(CLEAN_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        obj = json.loads(line)
        clean_txt, links = polish_text(obj["text"])
        
        obj["text"] = clean_txt
        if links:
            obj["links"] = links
            
        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        count += 1
        total_chars += len(clean_txt)

print(f"Städade {count:,} artiklar -> {CLEAN_FILE}")
print(f"Ren textmängd: {total_chars:,} tecken ({total_chars/1024/1024:.1f} MB)")
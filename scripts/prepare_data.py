import argparse, json, re
from pathlib import Path
from danory.data import read_texts

def clean(s):
    s = s.replace("\x00", " ")
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["pretrain", "sft"], required=True)
args = ap.parse_args()
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
cfg_path = Path("configs/data.yaml")
import yaml
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
entries = cfg[args.stage]
out = Path(f"data/processed/{args.stage}.txt")
seen = set()
count = 0
with out.open("w", encoding="utf-8") as w:
    for entry in entries:
        for text in read_texts(entry["path"], entry["format"]):
            text = clean(text)
            if len(text) < 40:
                continue
            key = hash(text)
            if key in seen:
                continue
            seen.add(key)
            w.write(text + "\n\n")
            count += 1
print(f"Prepared {count:,} unique records -> {out}")
if count == 0:
    raise SystemExit(
        f"No input records found for {args.stage}. Add licensed files under data/raw "
        "and update configs/data.yaml. This starter does not silently download datasets."
    )

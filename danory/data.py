import json, random
from pathlib import Path
import torch

def read_texts(path, fmt):
    p = Path(path)
    if not p.exists():
        return []
    if fmt == "text":
        return [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    if fmt == "jsonl":
        out = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "text" in obj:
                        out.append(str(obj["text"]))
                    elif "messages" in obj:
                        out.append("\n".join(str(m.get("content","")) for m in obj["messages"]))
                except Exception:
                    continue
        return out
    raise ValueError(f"Unsupported format: {fmt}")

class TokenBlockDataset(torch.utils.data.Dataset):
    def __init__(self, token_files, seq_len):
        self.blocks = []
        for fn in token_files:
            data = torch.load(fn, map_location="cpu", weights_only=True)
            ids = data.long()
            usable = (len(ids) - 1) // seq_len
            for i in range(usable):
                start = i * seq_len
                self.blocks.append(ids[start:start+seq_len+1])
        self.seq_len = seq_len

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        x = self.blocks[idx][:-1]
        y = self.blocks[idx][1:]
        return x, y

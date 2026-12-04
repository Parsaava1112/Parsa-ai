from pathlib import Path
import torch
from tokenizers import Tokenizer

tok_path = Path("output/tokenizer/tokenizer.json")
tok = Tokenizer.from_file(str(tok_path))
src = Path("data/processed/pretrain.txt")
outdir = Path("data/processed/tokens")
outdir.mkdir(parents=True, exist_ok=True)
buffer = []
shard_size = 2_000_000
shard = 0
with src.open(encoding="utf-8") as f:
    for line in f:
        ids = tok.encode(line).ids
        buffer.extend(ids)
        if len(buffer) >= shard_size:
            torch.save(torch.tensor(buffer, dtype=torch.int32), outdir / f"pretrain-{shard:05d}.pt")
            buffer = []
            shard += 1
if buffer:
    torch.save(torch.tensor(buffer, dtype=torch.int32), outdir / f"pretrain-{shard:05d}.pt")
print(f"Created {shard + (1 if buffer else 0)} token shards")

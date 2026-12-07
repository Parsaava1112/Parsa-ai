import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PretrainBlocks(Dataset):
    """Memory-mapped token stream; does not load a multi-million-token corpus into RAM."""
    def __init__(self, path, seq_len):
        self.path = str(path)
        self.tokens = np.memmap(self.path, mode="r", dtype=np.int32)
        self.seq_len = int(seq_len)
        self.n = max(0, (len(self.tokens) - 1) // self.seq_len)
        if self.n == 0:
            raise RuntimeError(f"Not enough tokens in {self.path} for seq_len={self.seq_len}")

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        start = int(index) * self.seq_len
        x = np.array(self.tokens[start:start + self.seq_len], dtype=np.int64, copy=True)
        y = np.array(self.tokens[start + 1:start + self.seq_len + 1], dtype=np.int64, copy=True)
        return torch.from_numpy(x), torch.from_numpy(y)


class SFTBlocks(Dataset):
    """Random-access JSONL dataset; stores only byte offsets in RAM."""
    def __init__(self, path):
        self.path = str(path)
        self.offsets = []
        with open(self.path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        self._file = None
        if not self.offsets:
            raise RuntimeError(f"No SFT examples in {self.path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self._file is None or self._file.closed:
            self._file = open(self.path, "rb")
        self._file.seek(self.offsets[int(index)])
        row = json.loads(self._file.readline().decode("utf-8"))
        return (
            torch.tensor(row["input_ids"], dtype=torch.long),
            torch.tensor(row["labels"], dtype=torch.long),
        )

    def __del__(self):
        try:
            if self._file and not self._file.closed:
                self._file.close()
        except Exception:
            pass


def sft_collate(batch, pad_id=0):
    max_len = max(len(x) for x, _ in batch)
    x_batch = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    y_batch = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        x_batch[i, :len(x)] = x
        y_batch[i, :len(y)] = y
    return x_batch, y_batch

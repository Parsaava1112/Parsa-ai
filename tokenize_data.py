import json
from pathlib import Path

import numpy as np
import yaml
from tokenizers import Tokenizer


def encode_pretrain(src, out, tokenizer):
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise RuntimeError("Tokenizer is missing [EOS]")
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    buffer = []
    with src.open("r", encoding="utf-8") as source, out.open("wb") as target:
        for line in source:
            text = line.strip()
            if not text:
                continue
            buffer.extend(tokenizer.encode(text).ids)
            buffer.append(eos_id)
            if len(buffer) >= 100000:
                np.asarray(buffer, dtype=np.int32).tofile(target)
                total += len(buffer)
                buffer.clear()
        if buffer:
            np.asarray(buffer, dtype=np.int32).tofile(target)
            total += len(buffer)
    if total < 2:
        raise RuntimeError(f"Not enough tokens in {src}")
    meta = {"dtype": "int32", "tokens": total, "path": out.name}
    out.with_suffix(out.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: tokens={total:,} ({total * 4 / (1024**3):.2f} GiB)")


def encode_sft(src, out, tokenizer, max_len):
    ids = {
        "system": tokenizer.token_to_id("<|system|>"),
        "user": tokenizer.token_to_id("<|user|>"),
        "assistant": tokenizer.token_to_id("<|assistant|>"),
    }
    end_id = tokenizer.token_to_id("<|end|>")
    if any(v is None for v in ids.values()) or end_id is None:
        raise RuntimeError("Tokenizer is missing chat special tokens")
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8") as source, out.open("w", encoding="utf-8") as target:
        for line in source:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            input_ids, labels = [], []
            for msg in obj.get("messages", []):
                role = msg.get("role", "user")
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                marker = ids.get(role, ids["user"])
                piece = [marker] + tokenizer.encode(content).ids + [end_id]
                input_ids.extend(piece)
                if role == "assistant":
                    labels.extend(piece)
                else:
                    labels.extend([-100] * len(piece))
            if len(input_ids) < 2:
                continue
            input_ids = input_ids[:max_len + 1]
            labels = labels[:max_len + 1]
            x = input_ids[:-1]
            y = labels[1:]
            if len(x) != len(y) or not any(value != -100 for value in y):
                continue
            target.write(json.dumps({"input_ids": x, "labels": y}, separators=(",", ":")) + "\n")
            count += 1
            if count % 100000 == 0:
                print(f"{src}: encoded {count:,} examples")
    if count == 0:
        raise RuntimeError(f"No valid SFT examples in {src}")
    print(f"{out}: examples={count:,}")


def main():
    model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    max_len = int(model_cfg["max_seq_len"])
    tokenizer = Tokenizer.from_file("output/tokenizer/tokenizer.json")
    token_dir = Path("data/processed/tokens")
    token_dir.mkdir(parents=True, exist_ok=True)
    encode_pretrain(Path("data/processed/pretrain_train.txt"), token_dir / "pretrain_train.bin", tokenizer)
    encode_pretrain(Path("data/processed/pretrain_val.txt"), token_dir / "pretrain_val.bin", tokenizer)
    encode_sft(Path("data/processed/sft_train.jsonl"), token_dir / "sft_train.jsonl", tokenizer, max_len)
    encode_sft(Path("data/processed/sft_val.jsonl"), token_dir / "sft_val.jsonl", tokenizer, max_len)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from danory.checkpoint import load
from danory.model import DanoryGPT


def main():
    parser = argparse.ArgumentParser(description="Generate text with Danory GPT v9.1")
    parser.add_argument("--checkpoint", default="output/checkpoints/sft_latest.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file("output/tokenizer/tokenizer.json")
    tokenizer_vocab = tokenizer.get_vocab_size()
    model_vocab = int(cfg["vocab_size"])
    if tokenizer_vocab > model_vocab:
        raise SystemExit("Tokenizer vocabulary exceeds model embedding vocabulary.")

    model = DanoryGPT(cfg)
    checkpoint = load(args.checkpoint, model)
    model.eval()
    prompt_ids = tokenizer.encode(
        "<|user|>" + args.prompt + "<|end|><|assistant|>"
    ).ids
    if not prompt_ids:
        raise SystemExit("Prompt tokenization returned no tokens.")
    x = torch.tensor([prompt_ids], dtype=torch.long)
    eos_id = tokenizer.token_to_id("<|end|>")

    with torch.inference_mode():
        for _ in range(max(0, args.max_new_tokens)):
            context = x[:, -int(cfg["max_seq_len"]):]
            logits, _ = model(context)
            next_logits = logits[0, -1, :tokenizer_vocab]
            next_logits = next_logits / max(float(args.temperature), 1e-5)
            if args.top_k > 0:
                k = min(int(args.top_k), next_logits.numel())
                values, indices = torch.topk(next_logits, k)
                probabilities = torch.softmax(values, dim=-1)
                next_token = indices[torch.multinomial(probabilities, 1)]
            else:
                next_token = torch.multinomial(torch.softmax(next_logits, dim=-1), 1)
            x = torch.cat((x, next_token.view(1, 1)), dim=1)
            if eos_id is not None and int(next_token) == eos_id:
                break

    generated = x[0, len(prompt_ids):].tolist()
    print(tokenizer.decode(generated, skip_special_tokens=True))
    print(
        f"Loaded checkpoint: stage={checkpoint.get('stage')} "
        f"step={checkpoint.get('step')} params={model.parameter_count():,}"
    )


if __name__ == "__main__":
    main()

from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


def main():
    data_path = Path("data/processed/pretrain_train.txt")
    if not data_path.exists() or data_path.stat().st_size == 0:
        raise SystemExit("Pretraining text file is empty.")
    model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    vocab_size = int(model_cfg["vocab_size"])
    output = Path("output/tokenizer")
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special_tokens = [
        "[PAD]", "[UNK]", "[BOS]", "[EOS]",
        "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train([str(data_path)], trainer)
    tokenizer.save(str(output / "tokenizer.json"))
    actual = tokenizer.get_vocab_size()
    print(f"Tokenizer vocabulary: {actual:,} / configured embedding vocabulary: {vocab_size:,}")
    if actual > vocab_size:
        raise SystemExit("Tokenizer vocabulary exceeds configured model embedding size.")


if __name__ == "__main__":
    main()

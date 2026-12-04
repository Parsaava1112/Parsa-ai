from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

src = Path("data/processed/pretrain.txt")
out = Path("output/tokenizer")
out.mkdir(parents=True, exist_ok=True)
tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.normalizer = normalizers.NFKC()
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=24000,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)
tok.train([str(src)], trainer)
tok.save(str(out / "tokenizer.json"))
print("Tokenizer saved:", out / "tokenizer.json")

from pathlib import Path
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders,normalizers
src=Path('data/processed/pretrain_train.txt')
if not src.exists() or src.stat().st_size==0: raise SystemExit('Pretraining text file is empty.')
out=Path('output/tokenizer'); out.mkdir(parents=True,exist_ok=True)
tok=Tokenizer(models.BPE(unk_token='[UNK]'))
tok.normalizer=normalizers.NFKC()
tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder=decoders.ByteLevel()
special=['[PAD]','[UNK]','[BOS]','[EOS]','<|system|>','<|user|>','<|assistant|>','<|end|>']
trainer=trainers.BpeTrainer(vocab_size=24000,min_frequency=2,special_tokens=special,initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train([str(src)],trainer); tok.save(str(out/'tokenizer.json'))
print('Tokenizer vocab:',tok.get_vocab_size())

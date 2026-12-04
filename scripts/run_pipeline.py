import os, glob, json, yaml, random, torch
from pathlib import Path
from danory.model import DanoryGPT
from danory.data import TokenBlockDataset
from danory.trainer import train
from danory.checkpoint import load

torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
mode = os.getenv("DANORY_MODE", "from_scratch")
steps = int(os.getenv("DANORY_STEPS_THIS_RUN", "100"))
pre_steps = int(os.getenv("DANORY_PRETRAIN_STEPS", "10000"))
sft_steps = int(os.getenv("DANORY_SFT_STEPS", "2000"))
force = os.getenv("DANORY_FORCE_RESTART", "false").lower() == "true"
Path("output/checkpoints").mkdir(parents=True, exist_ok=True)
Path("output/reports").mkdir(parents=True, exist_ok=True)
model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
train_cfg = yaml.safe_load(Path("configs/training.yaml").read_text())
train_cfg["max_steps"] = pre_steps if mode in ("from_scratch", "pretrain") else sft_steps

token_path = Path("output/tokenizer/tokenizer.json")
if not token_path.exists() and mode not in ("sft", "evaluate", "resume"):
    raise SystemExit("Tokenizer missing. Run data preparation and tokenizer build first.")

from tokenizers import Tokenizer
if token_path.exists():
    tokenizer = Tokenizer.from_file(str(token_path))
    model_cfg["vocab_size"] = tokenizer.get_vocab_size()

model = DanoryGPT(model_cfg)
print(f"Danory GPT v9 | parameters={model.parameter_count():,} | device=cpu")
ckpt = Path("output/checkpoints/latest.pt")
restored = list(Path("restored").rglob("latest.pt")) if Path("restored").exists() else []
if restored and not ckpt.exists():
    import shutil
    shutil.copy2(restored[0], ckpt)

if mode == "evaluate":
    if not ckpt.exists():
        raise SystemExit("No checkpoint available for evaluation.")
    load(ckpt, model)
    print("Checkpoint loaded. Add held-out evaluation datasets before claiming quality.")
    raise SystemExit(0)

if mode in ("from_scratch", "pretrain", "resume"):
    if force and ckpt.exists():
        ckpt.unlink()
    token_files = sorted(glob.glob("data/processed/tokens/*.pt"))
    if not token_files:
        raise SystemExit("Token shards missing. Run scripts/tokenize_corpus.py.")
    ds = TokenBlockDataset(token_files, model_cfg["max_seq_len"])
    if len(ds) == 0:
        raise SystemExit("Not enough token data for one training sequence.")
    resume = str(ckpt) if mode == "resume" and ckpt.exists() else None
    train(model, ds, train_cfg, "pretrain", steps, resume_path=resume)

elif mode == "sft":
    if not ckpt.exists():
        raise SystemExit("SFT requires a restored completed pretraining checkpoint.")
    load(ckpt, model)
    sft_src = Path("data/processed/sft.txt")
    if not sft_src.exists():
        raise SystemExit("SFT dataset missing. Prepare and tokenize SFT data separately before SFT.")
    print("SFT data is present, but this starter requires supervised packing/label masking before SFT.")
    raise SystemExit("SFT trainer not enabled until chat-template and masked-label pipeline is configured.")

state = {
    "mode": mode, "stage": "pretrain" if mode != "sft" else "sft",
    "parameters": model.parameter_count(), "checkpoint": str(ckpt)
}
Path("output/run_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

import json
import os
import random
import shutil
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from danory.checkpoint import load, sha256
from danory.data import PretrainBlocks, SFTBlocks
from danory.model import DanoryGPT
from danory.trainer import run_train


def env_int(name, default):
    try:
        value = int(os.getenv(name, str(default)))
        if value < 1:
            raise ValueError
        return value
    except ValueError:
        raise SystemExit(f"{name} must be a positive integer")


def main():
    train_cfg = yaml.safe_load(Path("configs/training.yaml").read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(max(1, int(train_cfg.get("num_threads", 2))))
    random.seed(int(train_cfg.get("seed", 1337)))
    torch.manual_seed(int(train_cfg.get("seed", 1337)))

    mode = os.getenv("DANORY_MODE", "from_scratch")
    budget = env_int("DANORY_STEPS_THIS_RUN", 100)
    pretrain_target = env_int("DANORY_PRETRAIN_STEPS", 100000)
    sft_target = env_int("DANORY_SFT_STEPS", 20000)
    force_restart = os.getenv("DANORY_FORCE_RESTART", "false").lower() == "true"

    Path("output/checkpoints").mkdir(parents=True, exist_ok=True)
    Path("output/reports").mkdir(parents=True, exist_ok=True)
    tokenizer_path = Path("output/tokenizer/tokenizer.json")
    pretrain_checkpoint = Path("output/checkpoints/pretrain_latest.pt")
    sft_checkpoint = Path("output/checkpoints/sft_latest.pt")

    if force_restart:
        if mode != "from_scratch":
            raise SystemExit("force_restart is allowed only with mode=from_scratch")
        shutil.rmtree("output/checkpoints", ignore_errors=True)
        shutil.rmtree("output/reports", ignore_errors=True)
        Path("output/checkpoints").mkdir(parents=True, exist_ok=True)
        Path("output/reports").mkdir(parents=True, exist_ok=True)
        state_file = Path("output/run_state.json")
        if state_file.exists():
            state_file.unlink()

    if mode != "evaluate" and not tokenizer_path.exists():
        raise SystemExit("Tokenizer missing. Run from_scratch or restore danory-v9-state.")

    tokenizer = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path.exists() else None
    if tokenizer is not None:
        tokenizer_vocab = tokenizer.get_vocab_size()
        configured_vocab = int(model_cfg["vocab_size"])
        if tokenizer_vocab > configured_vocab:
            raise SystemExit(
                f"Tokenizer has {tokenizer_vocab} tokens but model config allows {configured_vocab}."
            )
    else:
        tokenizer_vocab = None

    # Keep configured embedding vocabulary fixed at 32k so the architecture remains >500M.
    model = DanoryGPT(model_cfg)
    parameter_count = model.parameter_count()
    print(
        f"Danory GPT v9.1 | params={parameter_count:,} "
        f"({parameter_count / 1e6:.2f}M) | tokenizer_vocab={tokenizer_vocab} | CPU"
    )
    if parameter_count <= 500_000_000:
        raise SystemExit("Configured architecture is not above 500 million parameters.")

    tokenizer_hash = sha256(tokenizer_path) if tokenizer_path.exists() else None

    def get_datasets(stage):
        if stage == "pretrain":
            return (
                PretrainBlocks("data/processed/tokens/pretrain_train.bin", model_cfg["max_seq_len"]),
                PretrainBlocks("data/processed/tokens/pretrain_val.bin", model_cfg["max_seq_len"]),
            )
        return (
            SFTBlocks("data/processed/tokens/sft_train.jsonl"),
            SFTBlocks("data/processed/tokens/sft_val.jsonl"),
        )

    def run_stage(stage, remaining_steps, resume=False):
        checkpoint = pretrain_checkpoint if stage == "pretrain" else sft_checkpoint
        target = pretrain_target if stage == "pretrain" else sft_target
        train_data, val_data = get_datasets(stage)
        source_hash = None
        if stage == "sft":
            if not pretrain_checkpoint.exists():
                raise SystemExit("SFT requires a pretraining checkpoint.")
            load(pretrain_checkpoint, model)
            source_hash = sha256(pretrain_checkpoint)
        resume_path = str(checkpoint) if resume and checkpoint.exists() else None
        return run_train(
            model=model,
            dataset=train_data,
            validation_dataset=val_data,
            train_cfg=train_cfg,
            model_cfg=model_cfg,
            stage=stage,
            target_steps=target,
            steps_this_run=remaining_steps,
            checkpoint=str(checkpoint),
            resume_path=resume_path,
            source_hash=source_hash,
            tokenizer_hash=tokenizer_hash,
        )

    if mode == "evaluate":
        candidate = sft_checkpoint if sft_checkpoint.exists() else pretrain_checkpoint
        if not candidate.exists():
            raise SystemExit("No checkpoint found to evaluate.")
        state = load(candidate, model)
        print(f"Loaded {state.get('stage')} checkpoint at optimizer step {state.get('step')}.")
        raise SystemExit(0)

    if mode == "from_scratch":
        if pretrain_checkpoint.exists() and not force_restart:
            raise SystemExit("Checkpoint exists. Use resume, or force_restart=true for a new run.")
        run_stage("pretrain", budget, resume=False)

    elif mode in ("resume", "sft"):
        if sft_checkpoint.exists() and mode == "resume":
            state = load(sft_checkpoint, model)
            stage = "sft"
        elif pretrain_checkpoint.exists():
            state = load(pretrain_checkpoint, model)
            stage = "pretrain"
        else:
            raise SystemExit("No checkpoint found. Start with from_scratch.")

        if stage == "pretrain":
            previous_step = int(state.get("step", 0))
            completed = run_stage("pretrain", budget, resume=True)
            used = completed - previous_step
            if completed >= pretrain_target:
                remaining = max(0, budget - used)
                if remaining > 0:
                    print("Pretraining target reached; switching to SFT.")
                    run_stage("sft", remaining, resume=sft_checkpoint.exists())
                else:
                    print("Pretraining target reached. The next resume run will start SFT.")
        else:
            run_stage("sft", budget, resume=True)
    else:
        raise SystemExit(f"Unsupported DANORY_MODE: {mode}")

    state = {
        "mode": mode,
        "pretrain_target_optimizer_steps": pretrain_target,
        "sft_target_optimizer_steps": sft_target,
        "parameters": parameter_count,
        "tokenizer_vocab": tokenizer_vocab,
        "pretrain_checkpoint_sha256": sha256(pretrain_checkpoint) if pretrain_checkpoint.exists() else None,
        "sft_checkpoint_sha256": sha256(sft_checkpoint) if sft_checkpoint.exists() else None,
    }
    for key, path in (("pretrain_optimizer_step", pretrain_checkpoint),
                      ("sft_optimizer_step", sft_checkpoint)):
        if path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state[key] = int(payload.get("step", 0))
    Path("output/run_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

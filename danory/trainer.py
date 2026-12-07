import json
import math
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from danory.checkpoint import save, load
from danory.data import sft_collate


@torch.no_grad()
def evaluate(model, dataset, stage, batch_size=1, max_batches=20):
    if dataset is None or len(dataset) == 0:
        return None
    collate = (lambda batch: sft_collate(batch, 0)) if stage == "sft" else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate)
    model.eval()
    values = []
    for index, (x, y) in enumerate(loader):
        if index >= max_batches:
            break
        _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            values.append(loss.detach().item())
    model.train()
    return sum(values) / len(values) if values else None


def run_train(model, dataset, validation_dataset, train_cfg, model_cfg,
              stage, target_steps, steps_this_run, checkpoint,
              resume_path=None, source_hash=None, tokenizer_hash=None):
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg["betas"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    start_step = 0
    best_val = float("inf")
    if resume_path:
        state = load(resume_path, model, optimizer)
        if state.get("stage") != stage:
            raise RuntimeError(f"Checkpoint stage {state.get('stage')} cannot resume {stage}")
        start_step = int(state.get("step", 0))
        best_val = float(state.get("best_validation_loss") or float("inf"))
        source_hash = state.get("source_checkpoint_sha256") or source_hash
        print(f"Restored {stage}: optimizer/model at optimizer_step={start_step}")

    batch_size = int(train_cfg["micro_batch_size"])
    accumulation = int(train_cfg["gradient_accumulation"])
    collate = (lambda batch: sft_collate(batch, 0)) if stage == "sft" else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, collate_fn=collate)
    if len(loader) == 0:
        raise RuntimeError(f"{stage} dataset has no batches")
    iterator = iter(loader)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    target_steps = int(target_steps)
    end_step = min(target_steps, start_step + int(steps_this_run))
    if start_step >= target_steps:
        print(f"{stage} already complete at {start_step}/{target_steps}")
        return start_step

    report_dir = Path("output/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / f"{stage}_metrics.jsonl"
    latest_path = Path(checkpoint)
    best_path = latest_path.with_name(latest_path.stem.replace("_latest", "_best") + latest_path.suffix)

    for optimizer_step in range(start_step + 1, end_step + 1):
        optimizer.zero_grad(set_to_none=True)
        micro_losses = []
        for _ in range(accumulation):
            try:
                x, y = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                x, y = next(iterator)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {stage} loss at optimizer step {optimizer_step}")
            (loss / accumulation).backward()
            micro_losses.append(loss.detach().item())

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
        warmup = int(train_cfg["warmup_steps"])
        if optimizer_step <= warmup:
            learning_rate = float(train_cfg["learning_rate"]) * optimizer_step / max(1, warmup)
        else:
            progress = min(1.0, (optimizer_step - warmup) / max(1, target_steps - warmup))
            learning_rate = float(train_cfg["min_learning_rate"]) + (
                float(train_cfg["learning_rate"]) - float(train_cfg["min_learning_rate"])
            ) * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.step()

        train_loss = sum(micro_losses) / len(micro_losses)
        if optimizer_step % int(train_cfg["log_interval"]) == 0 or optimizer_step == end_step:
            print(
                f"{stage} optimizer_step={optimizer_step}/{target_steps} "
                f"train_loss={train_loss:.5f} lr={learning_rate:.3e} "
                f"grad_norm={float(grad_norm.detach()):.3f}"
            )

        eval_interval = int(train_cfg.get("eval_interval", train_cfg["save_interval"]))
        should_save = (
            optimizer_step % int(train_cfg["save_interval"]) == 0
            or optimizer_step == end_step
        )
        should_eval = (
            optimizer_step % eval_interval == 0
            or optimizer_step == end_step
            or should_save
        )
        val_loss = None
        if should_eval:
            val_loss = evaluate(
                model, validation_dataset, stage, batch_size,
                max_batches=int(train_cfg.get("eval_batches", 20))
            )
            print(f"{stage} validation_loss={val_loss}" if val_loss is not None
                  else f"{stage} validation_loss=unavailable")
            metric = {
                "stage": stage,
                "optimizer_step": optimizer_step,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "learning_rate": learning_rate,
                "grad_norm": float(grad_norm.detach()),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric, ensure_ascii=False) + "\n")

        improved = val_loss is not None and val_loss < best_val
        if improved:
            best_val = val_loss
        if should_save:
            save(
                latest_path, model, optimizer, optimizer_step, stage, "latest",
                model_cfg, source_hash, tokenizer_hash, best_val
            )
            if improved:
                save(
                    best_path, model, optimizer, optimizer_step, stage, "best",
                    model_cfg, source_hash, tokenizer_hash, best_val
                )
                print(f"New best {stage} checkpoint: validation_loss={best_val:.6f}")

    return end_step

import math, random, torch
from torch.utils.data import DataLoader
from danory.checkpoint import save, load

def train(model, dataset, cfg, stage, steps, resume_path=None, init_path=None):
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"],
        betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"]
    )
    start_step = 0
    source_hash = None
    if resume_path:
        ckpt = load(resume_path, model, optimizer)
        start_step = int(ckpt["step"])
        source_hash = ckpt.get("source_checkpoint_sha256")
        print(f"Resumed {stage} at step {start_step}")
    elif init_path:
        ckpt = load(init_path, model, None)
        source_hash = ckpt.get("source_checkpoint_sha256")
        print(f"Initialized {stage} weights from {init_path}; optimizer starts fresh.")
    loader = DataLoader(dataset, batch_size=cfg["micro_batch_size"], shuffle=True, num_workers=0)
    iterator = iter(loader)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    actual_steps = min(int(steps), int(cfg["max_steps"]))
    for step in range(start_step, actual_steps):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        x, y = x.long().to(device), y.long().to(device)
        _, loss = model(x, y)
        (loss / cfg["gradient_accumulation"]).backward()
        if (step + 1) % cfg["gradient_accumulation"] == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            lr = cfg["learning_rate"]
            if step < cfg["warmup_steps"]:
                lr *= (step + 1) / max(1, cfg["warmup_steps"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0:
            print(f"{stage} step={step+1}/{actual_steps} loss={loss.item():.4f}")
        if (step + 1) % cfg["save_interval"] == 0:
            save("output/checkpoints/latest.pt", model, optimizer, step+1, stage, "main", model.cfg, source_hash)
    save("output/checkpoints/latest.pt", model, optimizer, actual_steps, stage, "main", model.cfg, source_hash)
    return actual_steps

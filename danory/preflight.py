import os, psutil, torch, yaml
from pathlib import Path

cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
ram_gb = psutil.virtual_memory().total / (1024**3)
cpu_count = os.cpu_count() or 1
# Rough lower-bound estimate for FP32 AdamW: weights + gradients + two moments,
# excluding activations, dataloader, Python and checkpoint copies.
params = (cfg["vocab_size"] * cfg["d_model"] +
          cfg["n_layers"] * (4*cfg["d_model"]**2 + 3*cfg["d_model"]*cfg["d_ff"]) +
          cfg["d_model"] * cfg["vocab_size"])
estimated_gb = params * 16 / (1024**3)
print(f"CPU threads: {cpu_count}")
print(f"System RAM: {ram_gb:.2f} GiB")
print(f"Estimated parameter count: {params:,}")
print(f"Estimated FP32 AdamW state lower bound: {estimated_gb:.2f} GiB")
print("Device: CPU only")
if ram_gb < estimated_gb * 1.5:
    raise SystemExit(
        "Insufficient RAM for this model configuration with FP32 AdamW. "
        "Reduce model dimensions in configs/model.yaml before training. "
        "This guard prevents a likely out-of-memory failure."
    )

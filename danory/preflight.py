import os, yaml, psutil, torch
from pathlib import Path
cfg=yaml.safe_load(Path('configs/model.yaml').read_text())
ram=psutil.virtual_memory().total/(1024**3)
d=cfg['d_model']; heads=cfg['n_heads']; kv=cfg['n_kv_heads']
head_dim=d//heads
if d%heads or heads%kv: raise SystemExit('Invalid attention dimensions in model.yaml')
kv_dim=kv*head_dim
embedding=d*cfg['vocab_size']*(1 if cfg.get('tie_embeddings',True) else 2)
per_layer=(2*d*d)+(2*d*kv_dim)+(3*d*cfg['d_ff'])
params=embedding+cfg['n_layers']*per_layer+2*d*cfg['n_layers']+d
# FP32 weights + gradients + Adam first/second moments; activation memory is extra.
need=params*16/(1024**3)
print(f"CPU threads available: {os.cpu_count()}; configured threads: {min(2,os.cpu_count() or 1)}")
print(f"RAM: {ram:.2f} GiB | estimated parameters: {params:,} | FP32 AdamW state floor: {need:.2f} GiB")
print("Device: CPU")
if need*1.6 > ram:
    raise SystemExit("Insufficient RAM estimate. Reduce configs/model.yaml; this estimate excludes activations and checkpoint overhead.")
torch.set_num_threads(max(1,min(2,os.cpu_count() or 1)))

import os
import yaml
import psutil
import torch

from danory.model import parameter_count_from_config


def main():
    cfg = yaml.safe_load(open("configs/model.yaml", encoding="utf-8"))
    total_ram = psutil.virtual_memory().total / (1024 ** 3)
    available_ram = psutil.virtual_memory().available / (1024 ** 3)
    params = parameter_count_from_config(cfg)
    # Approximate FP32 model + gradients + Adam first/second moments (16 bytes/parameter).
    optimizer_floor = params * 16 / (1024 ** 3)
    print(f"CPU logical cores: {os.cpu_count()}")
    print(f"RAM total/available: {total_ram:.2f}/{available_ram:.2f} GiB")
    print(f"Architecture parameters: {params:,} ({params / 1e6:.2f}M)")
    print(f"Approximate FP32 weights+gradients+AdamW states floor: {optimizer_floor:.2f} GiB")
    print("Note: activations, dataloader, Python, and checkpoint buffers require additional memory.")
    print("Device: CPU")
    strict = os.getenv("DANORY_STRICT_PREFLIGHT", "false").lower() == "true"
    if optimizer_floor * 1.5 > available_ram:
        message = (
            "WARNING: available RAM is below the conservative estimate. "
            "The run may be terminated by the operating system."
        )
        print(message)
        if strict:
            raise SystemExit("Strict preflight enabled; refusing to start.")
    torch.set_num_threads(max(1, min(int(os.getenv("OMP_NUM_THREADS", "4")), os.cpu_count() or 1)))


if __name__ == "__main__":
    main()

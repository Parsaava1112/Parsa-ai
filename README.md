# Danory GPT v9 — CPU-only training scaffold

This repository is a **starter implementation**, not a claim that a 500M model can be fully trained on a standard GitHub-hosted CPU runner.

## Important limitations

- The configured architecture is a design target. `danory.preflight` estimates the minimum FP32 AdamW memory and intentionally stops if the runner appears too small.
- A standard GitHub Actions runner may not have enough RAM or CPU time for this architecture or a meaningful from-scratch corpus run.
- The initial trainer implements causal-language-model pretraining only. The SFT entry point deliberately stops until a reviewed chat dataset, chat template, and correct assistant-only loss masking are configured. Do not treat ordinary concatenated text as high-quality SFT.
- Dataset downloads are not automatic. This avoids silently ingesting datasets with unknown licenses or inconsistent schemas.
- Checkpoint artifacts expire according to GitHub retention settings. Keep external durable backups for long projects.

## Quick start

1. Review dataset licenses and place approved text files in `data/raw/`.
2. Configure `configs/data.yaml`.
3. Review model dimensions and runner RAM.
4. Push to GitHub.
5. Open Actions → Danory GPT v9 CPU Training → Run workflow.
6. For a first smoke test, use a small model config and a small dataset.

## Input data

- Pretraining: `data/raw/pretrain.txt`, one or more text records separated by blank lines.
- SFT: `data/raw/sft.jsonl`, but SFT is not enabled until the chat-format pipeline is implemented.

## CPU feasibility

The 500M parameter target is not a realistic default for a low-memory CPU runner. Reduce `d_model`, `n_layers`, `d_ff`, and vocabulary size for smoke tests. The preflight check estimates FP32 AdamW state as roughly 16 bytes per parameter before activations and other overhead.

## Workflow modes

- `from_scratch`: prepare pretraining data/tokenizer and train from random initialization.
- `pretrain`: run a pretraining segment.
- `resume`: restore a checkpoint and continue.
- `sft`: guarded; currently stops until proper SFT preparation/trainer is added.
- `evaluate`: verifies checkpoint loading only; not a benchmark suite.

## Security

Never commit HF tokens or private datasets. Add `HF_TOKEN` as a GitHub Actions secret only if a dataset requires authentication.

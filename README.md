# Danory GPT v9 — CPU training project

This repository is a restart-from-random-weights Persian decoder-only language-model research project. One GitHub Actions workflow controls data preparation, pretraining, checkpointing, and supervised fine-tuning (SFT).

## Important reality check

- The default model configuration is a **CPU smoke/research profile**, approximately 29 million parameters with the current vocabulary and dimensions, not 500M.
- A 500M-parameter model trained from scratch with AdamW in FP32 needs several GiB for weights, gradients, and optimizer states alone, before activations, data, and Python overhead. Standard GitHub-hosted CPU runners are not a practical environment for completing a large 500M pretraining run.
- `configs/model_500m_reference.yaml` is a reference shape only. It is not the default and is expected to fail preflight on ordinary runners.
- A successful workflow run proves code execution and checkpoint creation, not that the model has learned broad scientific competence. Quality requires held-out benchmarks and human review.

## Two stages

1. **Pretraining:** causal next-token prediction on Persian text.
2. **SFT:** conversation examples with loss applied to assistant tokens only. User/system tokens are masked with `-100`.

The controller uses `steps_this_run` as a per-job budget. `from_scratch` initializes random weights and runs a pretraining segment. On later `resume` runs, it restores model + optimizer; after the pretraining target is reached, it automatically starts SFT if any job-step budget remains. Otherwise the next `resume` run begins SFT.

## One workflow

`.github/workflows/danory-v9.yml`

Inputs:
- `from_scratch`: fresh run; prepares public datasets, trains tokenizer, tokenizes, then starts pretraining.
- `resume`: requires `source_run_id` from the prior successful/partially successful workflow run. Restores the artifact and continues automatically.
- `evaluate`: restores a checkpoint and verifies that it loads.

The `danory-v9-state` artifact contains checkpoints, tokenizer, tokenized data, and reports. Artifacts expire after 30 days; download and back up important checkpoints outside GitHub before expiry.

## Dataset sources and license cautions

Configured sources:
- `SLPL/naab`: large Persian text corpus. The current Hugging Face card metadata declares MIT, while the detailed licensing section says "mit?". Review its source composition and personal-data cautions before redistribution.
- `shekar-ai/Shiraz`: quality-filtered Persian web corpus. Its card states ODC-BY for the compilation, but underlying web content retains its own rights and site terms.
- `ParsiAI/FarsInstruct`: Persian instruction dataset; its dataset card declares Apache-2.0.
- `safora/PersianSciQA-Extractive`: scientific Persian QA; CC-BY-SA-4.0 obligations apply.

The pipeline streams only the configured `max_samples` per source. Review dataset cards and licensing before training or redistributing model weights. Public dataset availability does not automatically grant rights to every underlying document. A Hugging Face token is optional for public datasets; if needed, add it as repository secret `HF_TOKEN`.

## First run recommended values

- mode: `from_scratch`
- steps_this_run: `10`
- pretrain_steps: `20`
- sft_steps: `10`
- force_restart: `false`

These are smoke-test values only. After successful preparation and training, use `resume` with the previous run ID and increase step targets gradually.

## Important resume procedure

1. Open Actions and select the completed or partially completed run.
2. Copy its numeric run ID from the run page URL.
3. Run this same workflow with `mode=resume` and `source_run_id` set to that ID.
4. Keep the same dataset/config/tokenizer. Changing tokenizer or architecture requires a new run from scratch.
5. Download and back up `danory-v9-state` artifacts regularly.

## Local checks

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m danory.preflight
```

## Structure

- `danory/model.py`: Transformer, GQA, RoPE, RMSNorm, SwiGLU
- `danory/trainer.py`: CPU trainer, AdamW, gradient accumulation, validation and checkpoints
- `scripts/prepare_data.py`: streaming Hugging Face dataset ingestion and deterministic validation split
- `scripts/build_tokenizer.py`: BPE tokenizer with chat markers
- `scripts/tokenize_data.py`: pretraining and assistant-masked SFT tokenization
- `scripts/run_pipeline.py`: two-stage controller
- `configs/`: model, training, and dataset settings

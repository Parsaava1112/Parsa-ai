# Danory GPT v9.1 changes

- Active model config now computes to 552,531,456 parameters (above 500M).
- Replaced 24k vocabulary / small model settings with a fixed 32k embedding vocabulary.
- Added PersianML Persian corpus and mOSCAR-Persian for pretraining.
- Added Parto-Persian-v1 and Jibay JCF chat data for SFT.
- Raised per-source accepted-record caps to 2,000,000; actual rows remain limited by upstream availability.
- Added JCF-to-chat parser for Jibay records.
- Added SQLite-backed exact deduplication and per-source counts in data manifests.
- Replaced all-in-RAM token tensors with int32 binary token streams and memory mapping.
- Replaced all-in-RAM SFT token lists with JSONL random access and byte offsets.
- Fixed gradient-accumulation accounting so configured steps count optimizer updates.
- Added best/latest checkpoints, optimizer/RNG state, metrics, and safer resume behavior.
- Fixed tokenizer/model vocabulary mismatch by keeping the configured embedding size fixed and masking generation to tokenizer IDs.
- Updated the GitHub Actions workflow to call the actual root-level script paths in this archive.
- Added tests for model forward/loss, parameter-count formula, and >500M active config.

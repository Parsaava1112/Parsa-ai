import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import yaml
from datasets import load_dataset


def clean(value, max_chars):
    text = str(value or "").replace("\x00", " ").replace("\r", "\n")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(\u200c){2,}", "\u200c", text)
    return text.strip()[:max_chars]


def first_value(row, fields):
    for key in fields or []:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""



def parse_jcf(raw):
    """Convert Jibay Chat Format blocks into role/content messages."""
    systems = re.findall(r"<\[role_system\]>(.*?)<\[role_system_end\]>", raw, flags=re.S)
    users = re.findall(r"<\[role_user\]>(.*?)<\[role_user_end\]>", raw, flags=re.S)
    assistants = re.findall(r"<\[role_assistant\]>(.*?)<\[role_assistant_end\]>", raw, flags=re.S)
    if not users or not assistants:
        return []
    messages = []
    if systems and systems[0].strip():
        messages.append({"role": "system", "content": systems[0].strip()})
    for user_text, assistant_text in zip(users, assistants):
        if user_text.strip() and assistant_text.strip():
            messages.append({"role": "user", "content": user_text.strip()})
            messages.append({"role": "assistant", "content": assistant_text.strip()})
    return messages


def stable_val(key, ratio):
    number = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return number % 10000 < int(ratio * 10000)


def load_stream(repo, config, split, token):
    kwargs = {"split": split, "streaming": True, "token": token, "trust_remote_code": True}
    if config:
        kwargs["name"] = config
    try:
        return load_dataset(repo, **kwargs)
    except Exception as first_error:
        # Fallback for repositories that publish data files alongside legacy dataset scripts.
        try:
            from huggingface_hub import HfApi, hf_hub_url
            files = HfApi().list_repo_files(repo_id=repo, repo_type="dataset", token=token)
            candidates = [
                name for name in files
                if name.lower().endswith((".parquet", ".jsonl", ".json", ".csv", ".txt"))
                and not name.startswith(".")
            ]
            if not candidates:
                raise RuntimeError("No directly loadable parquet/jsonl/json/csv/txt files found")
            # Prefer files in the requested split when the repository names them.
            split_files = [f for f in candidates if split.lower() in Path(f).name.lower()]
            chosen = split_files or candidates
            extension = Path(chosen[0]).suffix.lower()
            if any(Path(f).suffix.lower() != extension for f in chosen):
                chosen = [f for f in chosen if Path(f).suffix.lower() == extension]
            urls = [hf_hub_url(repo, f, repo_type="dataset") for f in chosen]
            loader = {".parquet": "parquet", ".jsonl": "json", ".json": "json",
                      ".csv": "csv", ".txt": "text"}.get(extension)
            if loader is None:
                raise RuntimeError(f"Unsupported data-file extension: {extension}")
            return load_dataset(loader, data_files={"train": urls}, split="train",
                                streaming=True, token=token)
        except Exception as fallback_error:
            raise RuntimeError(
                f"standard loader failed ({type(first_error).__name__}: {first_error}); "
                f"file fallback failed ({type(fallback_error).__name__}: {fallback_error})"
            ) from fallback_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pretrain", "sft", "all"], default="all")
    parser.add_argument("--max-records", type=int, default=0,
                        help="Optional extra per-source cap for quick tests")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or None
    validation_ratio = float(cfg.get("validation_ratio", 0.02))
    max_chars = int(cfg.get("max_record_chars", 20000))
    stages = ["pretrain", "sft"] if args.stage == "all" else [args.stage]

    for stage in stages:
        suffix = "txt" if stage == "pretrain" else "jsonl"
        train_path = out_dir / f"{stage}_train.{suffix}"
        val_path = out_dir / f"{stage}_val.{suffix}"
        db_path = out_dir / f".{stage}_dedupe.sqlite3"
        if db_path.exists():
            db_path.unlink()
        db = sqlite3.connect(db_path)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY)")
        total = val_count = 0
        failures = []
        source_stats = []
        sources = cfg.get(stage, {}).get("sources", [])

        with train_path.open("w", encoding="utf-8") as train_f, val_path.open("w", encoding="utf-8") as val_f:
            for source in sources:
                repo = source["id"]
                source_limit = int(source.get("max_samples", 1000000))
                if args.max_records:
                    source_limit = min(source_limit, args.max_records)
                accepted = scanned = 0
                try:
                    stream = load_stream(repo, source.get("config"), source.get("split", "train"), token)
                    for row in stream:
                        scanned += 1
                        if stage == "pretrain":
                            text = clean(first_value(row, source.get("text_fields", ["text", "content"])), max_chars)
                            if len(text) < int(cfg.get("min_pretrain_chars", 80)):
                                continue
                            key_material = text
                        else:
                            messages = None
                            if source.get("format") == "jcf":
                                raw_conversation = clean(
                                    first_value(row, source.get("conversation_fields", ["text"])),
                                    max_chars,
                                )
                                messages = parse_jcf(raw_conversation)
                                if not messages:
                                    continue
                                key_material = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                            else:
                                prompt = clean(first_value(row, source.get("prompt_fields", ["instruction", "question", "prompt"])), max_chars)
                                answer = clean(first_value(row, source.get("answer_fields", ["output", "answer", "response"])), max_chars)
                                context = clean(first_value(row, source.get("context_fields", ["context", "passage"])), max_chars)
                                if context and context not in prompt:
                                    prompt = (prompt + "\n\nمتن مرجع:\n" + context).strip()
                                if not prompt or not answer or len(prompt) + len(answer) < 30:
                                    continue
                                messages = [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": answer},
                                ]
                                key_material = prompt + "\n" + answer

                        digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
                        try:
                            db.execute("INSERT INTO seen(digest) VALUES (?)", (digest,))
                        except sqlite3.IntegrityError:
                            continue

                        is_val = stable_val(digest, validation_ratio)
                        if stage == "pretrain":
                            target = val_f if is_val else train_f
                            target.write(text.replace("\n", " ") + "\n")
                        else:
                            record = {
                                "messages": messages,
                                "source": repo,
                                "license_note": source.get("license_note", "Review upstream terms."),
                            }
                            target = val_f if is_val else train_f
                            target.write(json.dumps(record, ensure_ascii=False) + "\n")
                        accepted += 1
                        total += 1
                        val_count += int(is_val)
                        if accepted % 10000 == 0:
                            db.commit()
                            print(f"{repo}: accepted {accepted:,}/{source_limit:,}; scanned={scanned:,}")
                        if accepted >= source_limit:
                            break
                    db.commit()
                    source_stats.append({
                        "dataset": repo,
                        "accepted_records": accepted,
                        "scanned_records": scanned,
                        "configured_cap": source_limit,
                        "status": "ok",
                    })
                    print(f"{repo}: accepted {accepted:,} records (cap {source_limit:,}; scanned={scanned:,})")
                except Exception as exc:
                    db.commit()
                    message = f"{repo}: {type(exc).__name__}: {exc}"
                    failures.append(message)
                    source_stats.append({
                        "dataset": repo,
                        "accepted_records": accepted,
                        "scanned_records": scanned,
                        "configured_cap": source_limit,
                        "status": "failed",
                        "error": message,
                    })
                    print("WARNING dataset failed:", message)

        db.close()
        if total == 0:
            raise SystemExit(f"No {stage} records were prepared. Inspect dataset errors and source schemas.")
        manifest = {
            "stage": stage,
            "records_including_validation": total,
            "training_records": total - val_count,
            "validation_records": val_count,
            "validation_ratio": validation_ratio,
            "sources": sources,
            "source_stats": source_stats,
            "failures": failures,
            "note": "Per-source caps are upper bounds; actual counts depend on upstream availability and schemas.",
        }
        Path("output").mkdir(exist_ok=True)
        Path(f"output/{stage}_data_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{stage}: total={total:,}; train={total-val_count:,}; validation={val_count:,}; output={train_path}")


if __name__ == "__main__":
    main()

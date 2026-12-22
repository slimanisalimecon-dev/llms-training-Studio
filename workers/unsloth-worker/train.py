#!/usr/bin/env python3
"""Official Unsloth QLoRA / LoRA / SFT / DPO / GRPO worker for Unsloth Cloud Studio.

Outputs written to --output-dir (default: ./outputs):
  - lora_adapter/ (or merged/gguf export)
  - trainer_state.json (real log_history metrics)
  - artifact_manifest.json (verifiable metadata + SHA-256 checksums)

Supports --dry-run-validate on CPU machines without PyTorch/CUDA to verify
config JSON and JSONL dataset schema before uploading to Colab/Kaggle.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    config: dict,
    output_dir: Path,
    train_loss: float | None = None,
    global_step: int = 0,
    runtime_sec: float | None = None,
    gpu_name: str = "Unknown GPU",
) -> dict:
    adapter_dir = output_dir / "lora_adapter"
    files = {}
    if adapter_dir.exists():
        for p in sorted(adapter_dir.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(output_dir))
                files[rel] = {
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }

    return {
        "schema_version": "1.0",
        "base_model_id": config.get("baseModelId", ""),
        "dataset_name": config.get("datasetName", ""),
        "method": config.get("method", "QLoRA"),
        "precision": config.get("precision", "4bit-nf4"),
        "lora_rank": int(config.get("loraRank", 16)),
        "lora_alpha": int(config.get("loraAlpha", 16)),
        "learning_rate": float(config.get("learningRate", 2e-4)),
        "max_seq_length": int(config.get("maxSeqLength", 2048)),
        "export_format": config.get("exportFormat", "lora_adapter"),
        "global_step": int(global_step),
        "final_train_loss": train_loss,
        "train_runtime_sec": runtime_sec,
        "gpu_name": gpu_name,
        "provenance": "Imported Real Artifact",
        "artifact_files": files,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def validate_jsonl_dataset(dataset_path: Path) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    rows = 0
    invalid = 0
    for idx, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                invalid += 1
            else:
                rows += 1
        except json.JSONDecodeError:
            invalid += 1
    return {"rows": rows, "invalid_lines": invalid, "valid": rows > 0 and invalid == 0}


def run_training(config: dict, dataset_path: Path, output_dir: Path) -> None:
    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for real Unsloth training. Run this worker inside Google Colab, Kaggle GPU, or a CUDA container."
        )

    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = gpu_props.name
    output_dir.mkdir(parents=True, exist_ok=True)

    method = config.get("method", "QLoRA")
    base_model_id = config["baseModelId"]
    max_seq_length = int(config.get("maxSeqLength", 2048))
    is_4bit = config.get("precision") == "4bit-nf4" or method == "QLoRA"
    is_full = method == "Full Fine-Tuning"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_id,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=is_4bit,
        full_finetuning=is_full,
    )

    if not is_full:
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(config.get("loraRank", 16)),
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=int(config.get("loraAlpha", 16)),
            lora_dropout=float(config.get("loraDropout", 0.0)),
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=int(config.get("seed", 3407)),
        )

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    eos_token = tokenizer.eos_token or ""
    alpaca = (
        "### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}"
    )

    def format_fn(examples):
        if "prompt" in examples and "chosen" in examples and "rejected" in examples:
            return examples
        if "messages" in examples:
            return {
                "text": [
                    tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                    for m in examples["messages"]
                ]
            }
        first_col = next(iter(examples.values()))
        n = len(first_col)
        inst = examples.get("instruction", examples.get("question", [""] * n))
        inp = examples.get("input", examples.get("context", [""] * n))
        out = examples.get("output", examples.get("answer", examples.get("response", [""] * n)))
        return {"text": [alpaca.format(i, x, o) + eos_token for i, x, o in zip(inst, inp, out)]}

    dataset = dataset.map(format_fn, batched=True)

    common = dict(
        output_dir=str(output_dir),
        learning_rate=float(config.get("learningRate", 2e-4)),
        per_device_train_batch_size=int(config.get("batchSize", 2)),
        gradient_accumulation_steps=int(config.get("gradientAccumulation", 4)),
        num_train_epochs=float(config.get("epochs", 1)),
        max_steps=int(config.get("maxSteps", 60)),
        logging_steps=1,
        save_steps=int(config.get("checkpointSteps", 30)),
        warmup_steps=int(config.get("warmupSteps", 5)),
        weight_decay=float(config.get("weightDecay", 0.01)),
        lr_scheduler_type=config.get("scheduler", "linear"),
        optim=config.get("optimizer", "adamw_8bit"),
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        seed=int(config.get("seed", 3407)),
        report_to="none",
    )

    if method == "DPO":
        PatchDPOTrainer()
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            args=DPOConfig(**common, max_length=max_seq_length, max_prompt_length=max_seq_length // 2),
            train_dataset=dataset,
        )
    elif method == "GRPO":
        def reward_fn(completions, **kwargs):
            return [0.5 if 40 <= len(c) <= 1200 else 0.1 for c in completions]

        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[reward_fn],
            args=GRPOConfig(
                **common,
                max_prompt_length=min(512, max_seq_length // 2),
                max_completion_length=min(1024, max_seq_length // 2),
            ),
            train_dataset=dataset,
        )
    else:
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            args=TrainingArguments(**common),
        )

    stats = trainer.train()
    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    state_payload = {
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
        "max_steps": trainer.state.max_steps,
        "train_runtime": stats.metrics.get("train_runtime"),
        "train_loss": stats.metrics.get("train_loss"),
        "base_model": base_model_id,
        "method": method,
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(state_payload, indent=2), encoding="utf-8")

    manifest = build_manifest(
        config=config,
        output_dir=output_dir,
        train_loss=stats.metrics.get("train_loss"),
        global_step=trainer.state.global_step,
        runtime_sec=stats.metrics.get("train_runtime"),
        gpu_name=gpu_name,
    )
    (output_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done. Import outputs/trainer_state.json and outputs/artifact_manifest.json into Unsloth Cloud Studio.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Unsloth Cloud Studio Training Worker")
    parser.add_argument("--config", required=True, help="Path to training config JSON")
    parser.add_argument("--dataset", required=True, help="Path to JSONL dataset")
    parser.add_argument("--output-dir", default="outputs", help="Directory for adapter and manifest outputs")
    parser.add_argument("--dry-run-validate", action="store_true", help="Validate config and dataset without CUDA")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not config.get("baseModelId"):
        raise ValueError("config.baseModelId is required")

    ds_check = validate_jsonl_dataset(Path(args.dataset))
    print("Dataset validation:", json.dumps(ds_check))
    if not ds_check["valid"]:
        print("Dataset failed validation.", file=sys.stderr)
        return 1

    if args.dry_run_validate:
        print("Dry-run validation passed. Ready to execute on an authorized CUDA GPU runtime.")
        return 0

    run_training(config, Path(args.dataset), Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

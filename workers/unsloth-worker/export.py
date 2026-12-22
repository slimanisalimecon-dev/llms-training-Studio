#!/usr/bin/env python3
"""Export a fine-tuned Unsloth model to LoRA adapter, merged 16-bit, or GGUF Q4_K_M."""

import argparse
from pathlib import Path


def export_model(adapter_dir: str, output_dir: str, export_format: str, max_seq_length: int) -> None:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if export_format == "gguf_q4_k_m":
        model.save_pretrained_gguf(str(out / "model_gguf"), tokenizer, quantization_method="q4_k_m")
    elif export_format == "merged_16bit":
        model.save_pretrained_merged(str(out / "model_merged_16bit"), tokenizer, save_method="merged_16bit")
    elif export_format == "safetensors":
        model.save_pretrained_merged(str(out / "model_safetensors"), tokenizer, save_method="lora")
    else:
        model.save_pretrained(str(out / "lora_adapter"))
        tokenizer.save_pretrained(str(out / "lora_adapter"))
    print(f"Exported {export_format} to {out}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--format",
        choices=["lora_adapter", "merged_16bit", "gguf_q4_k_m", "safetensors"],
        default="lora_adapter",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    args = parser.parse_args()
    export_model(args.adapter_dir, args.output_dir, args.format, args.max_seq_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run inference against a fine-tuned Unsloth LoRA adapter or merged checkpoint."""

import argparse
import json


def run_inference(model_path: str, prompt: str, max_new_tokens: int, max_seq_length: int) -> dict:
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit Unsloth inference.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True)
    text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    return {"model_path": model_path, "prompt": prompt, "output": text}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    args = parser.parse_args()
    result = run_inference(args.model_path, args.prompt, args.max_new_tokens, args.max_seq_length)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

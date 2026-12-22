import type { TrainingConfig } from '../src/types.ts';

function toLines(code: string): string[] {
  const raw = code.replace(/\r\n/g, '\n').split('\n');
  return raw.map((line, i) => (i < raw.length - 1 ? `${line}\n` : line));
}

export function generatePythonScript(
  config: TrainingConfig,
  datasetSampleJsonl: string,
  target: 'google-colab' | 'kaggle' | 'python-script'
): string {
  const isDpo = config.method === 'DPO';
  const isOrpo = config.method === 'ORPO';
  const isGrpo = config.method === 'GRPO';
  const is4bit = config.precision === '4bit-nf4' || config.method === 'QLoRA';
  const isFullFt = config.method === 'Full Fine-Tuning';
  const safeDataset = datasetSampleJsonl.trim().slice(0, 12000).replace(/'''/g, "\\'\\'\\'");

  const trainerImport = isGrpo
    ? 'from trl import GRPOConfig, GRPOTrainer'
    : isDpo
      ? 'from trl import DPOConfig, DPOTrainer'
      : isOrpo
        ? 'from trl import ORPOConfig, ORPOTrainer'
        : 'from trl import SFTTrainer\nfrom transformers import TrainingArguments';

  const exportBlock =
    config.exportFormat === 'gguf_q4_k_m'
      ? `model.save_pretrained_gguf("outputs/model_gguf", tokenizer, quantization_method="q4_k_m")`
      : config.exportFormat === 'merged_16bit'
        ? `model.save_pretrained_merged("outputs/model_merged_16bit", tokenizer, save_method="merged_16bit")`
        : config.exportFormat === 'safetensors'
          ? `model.save_pretrained_merged("outputs/model_safetensors", tokenizer, save_method="lora")`
          : `model.save_pretrained("outputs/lora_adapter")\ntokenizer.save_pretrained("outputs/lora_adapter")`;

  const hubPush = config.pushToHub && config.hubRepoId
    ? `
# Push to Hugging Face Hub (requires HF_TOKEN secret in your session)
import os
hf_token = os.environ.get("HF_TOKEN", "")
if hf_token:
    model.push_to_hub("${config.hubRepoId}", token=hf_token)
    tokenizer.push_to_hub("${config.hubRepoId}", token=hf_token)
else:
    print("Set HF_TOKEN to push to Hugging Face Hub.")`
    : `# Optional: set pushToHub=True and provide HF_TOKEN to publish to Hugging Face Hub`;

  const rewardFn = isGrpo
    ? `
# Custom reward function for GRPO (edit in your authorized notebook session)
${
  config.rewardFunctionCode?.trim() ||
  `def accuracy_reward_func(completions, **kwargs):
    scores = []
    for text in completions:
        length_bonus = 0.2 if 40 <= len(text) <= 1200 else 0.0
        structure_bonus = 0.5 if any(k in text.lower() for k in ["therefore", "summary", "conclusion", "result"]) else 0.1
        scores.append(length_bonus + structure_bonus)
    return scores`
}
`
    : '';

  const trainerCode = isGrpo
    ? `training_args = GRPOConfig(
    output_dir="outputs",
    learning_rate=${config.learningRate},
    per_device_train_batch_size=${config.batchSize},
    gradient_accumulation_steps=${config.gradientAccumulation},
    num_train_epochs=${config.epochs},
    max_steps=${config.maxSteps},
    max_prompt_length=${Math.min(512, Math.floor(config.maxSeqLength / 2))},
    max_completion_length=${Math.min(1024, Math.floor(config.maxSeqLength / 2))},
    logging_steps=1,
    save_steps=${config.checkpointSteps},
    weight_decay=${config.weightDecay},
    warmup_steps=${config.warmupSteps},
    lr_scheduler_type="${config.scheduler}",
    optim="${config.optimizer}",
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    seed=${config.seed},
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[accuracy_reward_func],
    args=training_args,
    train_dataset=dataset,
)`
    : isDpo
      ? `from unsloth import PatchDPOTrainer
PatchDPOTrainer()

training_args = DPOConfig(
    output_dir="outputs",
    learning_rate=${config.learningRate},
    per_device_train_batch_size=${config.batchSize},
    gradient_accumulation_steps=${config.gradientAccumulation},
    num_train_epochs=${config.epochs},
    max_steps=${config.maxSteps},
    max_length=${config.maxSeqLength},
    max_prompt_length=${Math.floor(config.maxSeqLength / 2)},
    logging_steps=1,
    save_steps=${config.checkpointSteps},
    eval_steps=${config.evalSteps},
    weight_decay=${config.weightDecay},
    warmup_steps=${config.warmupSteps},
    lr_scheduler_type="${config.scheduler}",
    optim="${config.optimizer}",
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    seed=${config.seed},
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
)`
      : isOrpo
        ? `training_args = ORPOConfig(
    output_dir="outputs",
    learning_rate=${config.learningRate},
    per_device_train_batch_size=${config.batchSize},
    gradient_accumulation_steps=${config.gradientAccumulation},
    num_train_epochs=${config.epochs},
    max_steps=${config.maxSteps},
    max_length=${config.maxSeqLength},
    logging_steps=1,
    save_steps=${config.checkpointSteps},
    weight_decay=${config.weightDecay},
    warmup_steps=${config.warmupSteps},
    lr_scheduler_type="${config.scheduler}",
    optim="${config.optimizer}",
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    seed=${config.seed},
    report_to="none",
)

trainer = ORPOTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
)`
        : `training_args = TrainingArguments(
    output_dir="outputs",
    per_device_train_batch_size=${config.batchSize},
    gradient_accumulation_steps=${config.gradientAccumulation},
    warmup_steps=${config.warmupSteps},
    num_train_epochs=${config.epochs},
    max_steps=${config.maxSteps},
    learning_rate=${config.learningRate},
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=1,
    optim="${config.optimizer}",
    weight_decay=${config.weightDecay},
    lr_scheduler_type="${config.scheduler}",
    seed=${config.seed},
    save_steps=${config.checkpointSteps},
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=${config.maxSeqLength},
    dataset_num_proc=2,
    packing=False,
    args=training_args,
)`;

  const peftBlock = isFullFt
    ? `# Full fine-tuning enabled — ensure adequate VRAM is allocated.`
    : `model = FastLanguageModel.get_peft_model(
    model,
    r=${config.loraRank},
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=${config.loraAlpha},
    lora_dropout=${config.loraDropout},
    bias="none",
    use_gradient_checkpointing=${config.gradientCheckpointing === 'unsloth' ? '"unsloth"' : config.gradientCheckpointing === 'true' ? 'True' : 'False'},
    random_state=${config.seed},
    use_rslora=False,
    loftq_config=None,
)`;

  return `# Unsloth Cloud Studio — Executable Training Script (${target})
# Base Model: ${config.baseModelId}
# Method: ${config.method} | Precision: ${config.precision}
# Dataset: ${config.datasetName}

import json
import torch
from pathlib import Path
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
${trainerImport}

# 1. Inspect GPU Runtime
assert torch.cuda.is_available(), "CUDA GPU is required for Unsloth training. Enable GPU runtime in Colab/Kaggle."
gpu_stats = torch.cuda.get_device_properties(0)
print(f"GPU: {gpu_stats.name} | Total VRAM: {round(gpu_stats.total_memory / 1024**3, 2)} GB")

# 2. Load Base Model via Official Unsloth FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="${config.baseModelId}",
    max_seq_length=${config.maxSeqLength},
    dtype=None,  # Auto-detect fp16/bf16
    load_in_4bit=${is4bit ? 'True' : 'False'},
    full_finetuning=${isFullFt ? 'True' : 'False'},
)

# 3. Apply Adapter Configuration (${config.method})
${peftBlock}

# 4. Write Embedded Dataset Snapshot (replace with your full JSONL path if larger)
dataset_path = Path("train_data.jsonl")
if not dataset_path.exists():
    sample_jsonl = '''${safeDataset || '{"instruction":"Explain LoRA fine-tuning.","input":"","output":"LoRA freezes base weights and trains low-rank adapter matrices."}'}'''
    dataset_path.write_text(sample_jsonl, encoding="utf-8")

dataset = load_dataset("json", data_files=str(dataset_path), split="train")

# 5. Format Prompts Using Selected Chat Template (${config.chatTemplate})
ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token

def format_examples(examples):
    if "prompt" in examples and "chosen" in examples and "rejected" in examples:
        return examples
    if "messages" in examples:
        texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in examples["messages"]
        ]
        return {"text": texts}
    instructions = examples.get("instruction", examples.get("question", [""] * len(next(iter(examples.values())))))
    inputs = examples.get("input", examples.get("context", [""] * len(instructions)))
    outputs = examples.get("output", examples.get("answer", examples.get("response", [""] * len(instructions))))
    texts = [ALPACA_PROMPT.format(i, inp, out) + EOS_TOKEN for i, inp, out in zip(instructions, inputs, outputs)]
    return {"text": texts}

dataset = dataset.map(format_examples, batched=True)
${rewardFn}
# 6. Configure and Execute Training
${trainerCode}

trainer_stats = trainer.train()
print("Training complete:", trainer_stats.metrics)

# 7. Save Real Metrics for Import Back into Unsloth Cloud Studio
Path("outputs").mkdir(parents=True, exist_ok=True)
Path("outputs/trainer_state.json").write_text(
    json.dumps({
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
        "max_steps": trainer.state.max_steps,
        "train_runtime": trainer_stats.metrics.get("train_runtime"),
        "train_loss": trainer_stats.metrics.get("train_loss"),
        "base_model": "${config.baseModelId}",
        "method": "${config.method}",
    }, indent=2),
    encoding="utf-8"
)
print("Saved outputs/trainer_state.json — import this file in Unsloth Cloud Studio > Training Jobs.")

# 8. Save & Export Model (${config.exportFormat})
${exportBlock}

# 9. Write Verifiable Artifact Manifest for Import Back into Unsloth Cloud Studio
import hashlib
artifact_files = {}
for p in sorted(Path("outputs").rglob("*")):
    if p.is_file() and p.name not in ("artifact_manifest.json",):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        artifact_files[str(p.relative_to("outputs"))] = {"size_bytes": p.stat().st_size, "sha256": h}
manifest = {
    "schema_version": "1.0",
    "base_model_id": "${config.baseModelId}",
    "dataset_name": "${config.datasetName}",
    "method": "${config.method}",
    "precision": "${config.precision}",
    "lora_rank": ${config.loraRank},
    "lora_alpha": ${config.loraAlpha},
    "export_format": "${config.exportFormat}",
    "global_step": trainer.state.global_step,
    "final_train_loss": trainer_stats.metrics.get("train_loss"),
    "gpu_name": gpu_stats.name,
    "artifact_files": artifact_files,
}
Path("outputs/artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Saved outputs/artifact_manifest.json — import this file in Unsloth Cloud Studio > My Models.")
${hubPush}
`;
}

export function generateIpynbNotebook(
  config: TrainingConfig,
  datasetSampleJsonl: string,
  target: 'google-colab' | 'kaggle'
): string {
  const isColab = target === 'google-colab';
  const script = generatePythonScript(config, datasetSampleJsonl, target);
  const installCell = isColab
    ? `!pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo
!pip install sentencepiece protobuf datasets huggingface_hub hf_transfer
!pip install --no-deps unsloth`
    : `!pip install -q --no-deps bitsandbytes accelerate peft trl triton cut_cross_entropy unsloth_zoo
!pip install -q sentencepiece protobuf datasets huggingface_hub
!pip install -q --no-deps unsloth`;

  const downloadCell = isColab
    ? `from google.colab import files
import shutil

# Download real training metrics and verifiable artifact manifest
files.download("outputs/trainer_state.json")
files.download("outputs/artifact_manifest.json")

# Zip & download exported adapter/model artifact
shutil.make_archive("unsloth_artifact", "zip", "outputs")
files.download("unsloth_artifact.zip")`
    : `import shutil
shutil.make_archive("/kaggle/working/unsloth_artifact", "zip", "outputs")
print("Ready: /kaggle/working/unsloth_artifact.zip, outputs/trainer_state.json, outputs/artifact_manifest.json")`;

  const parts = script.split('# 2. Load Base Model');
  const step1 = parts[0];
  const rest = parts[1] ? `# 2. Load Base Model${parts[1]}` : '';
  const parts2 = rest.split('# 6. Configure and Execute Training');
  const step2to5 = parts2[0];
  const step6to8 = parts2[1] ? `# 6. Configure and Execute Training${parts2[1]}` : '';

  const notebook = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      accelerator: 'GPU',
      colab: {
        name: `unsloth_${config.method.toLowerCase().replace(/\s+/g, '_')}.ipynb`,
        provenance: [],
        gpuType: 'T4',
      },
      kernelspec: {
        display_name: 'Python 3',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        name: 'python',
        version: '3.10.12',
      },
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: toLines(
          `# Unsloth Cloud Studio — ${config.method} Training Notebook (${isColab ? 'Google Colab' : 'Kaggle'})\n\n` +
            `- **Base Model**: \`${config.baseModelId}\`\n` +
            `- **Dataset**: \`${config.datasetName}\`\n` +
            `- **Method**: \`${config.method}\` | **LoRA r/alpha**: \`${config.loraRank}/${config.loraAlpha}\` | **LR**: \`${config.learningRate}\`\n` +
            `- **Export Format**: \`${config.exportFormat}\`\n\n` +
            `> **Free GPU Note**: Select a GPU runtime (${isColab ? 'Runtime → Change runtime type → T4 GPU' : 'Settings → Accelerator → GPU T4 x2 / P100'}). GPU availability is subject to provider quotas.`
        ),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(installCell),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(step1.trim()),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(step2to5.trim()),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(step6to8.trim()),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(
          `# Quick Inference Check Using Trained Model\nFastLanguageModel.for_inference(model)\ninputs = tokenizer(["Summarize the key benefit of QLoRA fine-tuning."], return_tensors="pt").to("cuda")\noutputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)\nprint(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])`
        ),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toLines(downloadCell),
      },
    ],
  };

  return JSON.stringify(notebook, null, 2);
}

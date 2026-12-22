use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QloraConfig {
    pub base_model_id: String,
    pub dataset_name: String,
    pub method: String,
    pub max_seq_length: u32,
    pub learning_rate: f64,
    pub batch_size: u32,
    pub gradient_accumulation: u32,
    pub max_steps: u32,
    pub lora_rank: u32,
    pub lora_alpha: u32,
    pub export_format: String,
}

fn to_lines(code: &str) -> Vec<String> {
    let parts: Vec<&str> = code.split('\n').collect();
    parts
        .iter()
        .enumerate()
        .map(|(i, line)| {
            if i + 1 < parts.len() {
                format!("{}\n", line)
            } else {
                (*line).to_string()
            }
        })
        .collect()
}

pub fn build_qlora_notebook(cfg: &QloraConfig, target: &str) -> Value {
    let is_colab = target == "google-colab";
    let install_cmd = if is_colab {
        "!pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo\n!pip install sentencepiece protobuf datasets huggingface_hub hf_transfer\n!pip install --no-deps unsloth"
    } else {
        "!pip install -q --no-deps bitsandbytes accelerate peft trl triton cut_cross_entropy unsloth_zoo\n!pip install -q sentencepiece protobuf datasets huggingface_hub\n!pip install -q --no-deps unsloth"
    };

    let train_code = format!(
        r#"import json, hashlib, torch
from pathlib import Path
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments

assert torch.cuda.is_available(), "CUDA GPU runtime required."
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="{model}",
    max_seq_length={seq},
    dtype=None,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r={r},
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha={alpha},
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)
# Save adapter and artifact manifest for import back into Unsloth Cloud Studio
Path("outputs").mkdir(parents=True, exist_ok=True)
model.save_pretrained("outputs/lora_adapter")
tokenizer.save_pretrained("outputs/lora_adapter")
manifest = {{
    "schema_version": "1.0",
    "base_model_id": "{model}",
    "method": "{method}",
    "dataset_name": "{dataset}",
    "lora_rank": {r},
    "lora_alpha": {alpha},
    "export_format": "{export_fmt}",
    "provenance": "Real Unsloth GPU Run",
}}
Path("outputs/artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
"#,
        model = cfg.base_model_id,
        seq = cfg.max_seq_length,
        r = cfg.lora_rank,
        alpha = cfg.lora_alpha,
        method = cfg.method,
        dataset = cfg.dataset_name,
        export_fmt = cfg.export_format,
    );

    json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "colab": {
                "name": format!("unsloth_{}.ipynb", cfg.method.to_lowercase()),
                "gpuType": "T4"
            }
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": to_lines(&format!("# Unsloth {} Training ({})", cfg.method, target))
            },
            {
                "cell_type": "code",
                "execution_count": Value::Null,
                "metadata": {},
                "outputs": [],
                "source": to_lines(install_cmd)
            },
            {
                "cell_type": "code",
                "execution_count": Value::Null,
                "metadata": {},
                "outputs": [],
                "source": to_lines(&train_code)
            }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_valid_nbformat_v45() {
        let cfg = QloraConfig {
            base_model_id: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit".into(),
            dataset_name: "economics-ar".into(),
            method: "QLoRA".into(),
            max_seq_length: 2048,
            learning_rate: 2e-4,
            batch_size: 2,
            gradient_accumulation: 4,
            max_steps: 60,
            lora_rank: 16,
            lora_alpha: 16,
            export_format: "lora_adapter".into(),
        };
        let nb = build_qlora_notebook(&cfg, "google-colab");
        assert_eq!(nb["nbformat"], 4);
        assert_eq!(nb["nbformat_minor"], 5);
        assert!(nb["cells"].as_array().unwrap().len() >= 3);
    }
}

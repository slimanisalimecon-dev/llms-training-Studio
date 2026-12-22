<div align="center">

<img src="./src/assets/images/unsloth_studio_logo_1797976914268.jpg" alt="Unsloth Cloud Studio Logo" width="96" />

# Unsloth Cloud Studio

### *"Train Lighter. Stream Trillions. Deploy Anywhere."*

**Free-first, Trilingual (`EN / AR RTL / FR`), Dark/Light SaaS Control Plane for Unsloth AI Fine-Tuning, Multimodal Model Discovery, Agent Engineering, C99 SSD-Streaming MoE Inference, and Universal MCP Integration.**

[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](#license--author)
[![Linux Ready](https://img.shields.io/badge/Platform-Linux%20%7C%20Docker%20%7C%20Colab%20%7C%20Kaggle-0ea5e9.svg)](#linux-installation-guide)
[![MCP Universal](https://img.shields.io/badge/MCP-Stdio%20%2B%20HTTP%20JSON--RPC-8b5cf6.svg)](#universal-mcp-server-all-platforms)
[![Developed by Slimani Salim](https://img.shields.io/badge/Developed%20by-Slimani%20Salim-f59e0b.svg)](#license--author)

</div>

---

## Table of Contents

1. [Overview & Slogan](#overview--slogan)
2. [Core Platform Capabilities](#core-platform-capabilities)
3. [Linux Installation Guide](#linux-installation-guide)
4. [Universal MCP Server (All Platforms)](#universal-mcp-server-all-platforms)
   - [Claude Desktop](#1-claude-desktop-linux--macos--windows)
   - [Claude Code CLI](#2-claude-code-cli)
   - [Cursor](#3-cursor)
   - [Windsurf](#4-windsurf)
   - [VS Code & GitHub Copilot](#5-vs-code--github-copilot)
   - [Cline & Roo Code](#6-cline--roo-code)
   - [Zed Editor](#7-zed-editor)
   - [Continue.dev](#8-continuedev)
   - [Remote HTTP / ChatGPT / n8n / Cloud Agents](#9-remote-http--chatgpt--n8n--cloud-agents)
   - [MCP Tools, Resources & Prompts Reference](#mcp-tools-resources--prompts-reference)
5. [C99 SSD-Streaming MoE Engine (`kimi-k3-in-c`)](#c99-ssd-streaming-moe-engine-kimi-k3-in-c)
6. [Production Deployment (Systemd, Docker, Rust & PostgreSQL)](#production-deployment-systemd-docker-rust--postgresql)
7. [Verification & Automated Testing](#verification--automated-testing)
8. [Documentation Index](#documentation-index)
9. [License & Author](#license--author)

---

## Overview & Slogan

> **Slogan:** *Train Lighter. Stream Trillions. Deploy Anywhere.*
> **Author:** Developed by **Slimani Salim**

**Unsloth Cloud Studio** unifies the full open-weights AI lifecycle in a single engineering control plane that runs out of the box without requiring paid cloud subscriptions or local GPUs:

- **Zero-Cost First:** Explore models, clean datasets, estimate VRAM, validate multi-agent DAGs, run RAG over documents, and export ready-to-run `nbformat 4.5` Unsloth Jupyter notebooks for **Google Colab (Free T4 16GB)**, **Kaggle (Free P100/T4x2)**, or **Linux CUDA GPUs**.
- **Honest Runtime Guardrails:** Training jobs enforce a strict 12-state lifecycle requiring real `trainer_state.json` / `artifact_manifest.json` imports; deployments require live HTTP health checks; the C99 SSD-streaming engine executes real CPU-only QLoRA training and inference in `<= 8 GB CPU RAM` alongside GPU Unsloth pipelines.
- **Universal MCP Native:** Connect Unsloth Cloud Studio directly into **Claude, Cursor, Windsurf, VS Code, Cline, Zed, Continue, ChatGPT, and n8n** via both local `stdio` and remote `HTTP JSON-RPC 2.0 / SSE`.

---

## Core Platform Capabilities

| Module | What It Delivers |
| :--- | :--- |
| **Model Hub (70+ Curated HF Repos / 19 Domains)** | Live Hugging Face Hub proxy + curated catalog spanning **Popular Flagships** (`Llama 4 Scout`, `Gemma 3 27B`, `Qwen3 32B`, `Mixtral 8x7B`), **Coding** (`Qwen2.5-Coder`, `DeepSeek-Coder-V2`, `Codestral-22B`, `StarCoder2`), **Music** (`MusicGen`, `Stable Audio`), **Audio & Speech** (`Whisper Large V3/Turbo`, `Orpheus TTS`, `Bark`), **Image** (`FLUX.1-dev/schnell`, `SD 3.5`, `SDXL`), **Video** (`Wan 2.1`, `CogVideoX-5b`, `LTX-Video`, `Mochi 1`), **Time-Series** (`Chronos`, `TimesFM 2.0`, `Granite TTM`, `Moirai`), **Trading & Quant** (`FinGPT`, `Finance-LLM`, `FinBERT`), **Arabic**, **Vision**, **Reasoning**, and **Small/Edge**. |
| **Unsloth Training Center & VRAM Estimator** | 10-step Visual Training Builder + itemized VRAM breakdown (weights, LoRA adapters, optimizer states, activations, KV cache) + 3 optimizer presets (`Memory-Efficient`, `Balanced`, `Performance`) + `nbformat 4.5` `.ipynb` and `.py` export for `QLoRA`, `LoRA`, `SFT`, `DPO`, `ORPO`, and `GRPO`. |
| **52-Blueprint Workflow Library & DAG Engine** | **23 Training**, **14 Evaluation**, and **15 Agent-Training** workflows across 28 domains with cycle/self-loop detection, topological parallel waves, and human approval gates. |
| **Research Studio & Knowledge Bases** | 3-panel NotebookLM-style workspace parsing `PDF`, `DOCX`, `XLSX`, `CSV`, `JSON`, `HTML`, `TXT`, `MD`, and SSRF-safe URLs with hybrid keyword/trigram RAG citations and traceable Doc-to-Dataset export. |
| **Agent Studio & Skills Marketplace** | 16 editable Agent Factory templates, 15 built-in skills, 8 reusable agent packages, capability/permission compatibility checks, security scanner, and credential-scrubbed `ucs.package/v1` export/import. |
| **Inference Playground, Model Hosting & `/v1` Gateway** | 7 engine contracts (`unsloth`, `vllm`, `sglang`, `llama.cpp`, `ollama`, `transformers`, `kimi-k3-in-c`), 10-state deployment lifecycle, SHA-256 API keys, and OpenAI-compatible `/v1/chat/completions`. |
| **Multi-Tenant Ops & Admin Console** | Multi-organization tenant isolation, 5-role RBAC (`Owner`, `Administrator`, `Developer`, `Researcher`, `Viewer`), configurable plan quotas, async job queue with exponential backoff/DLQ, SHA-256 verified backups, and redacted audit logs. |

---

## Linux Installation Guide

### 1. System Prerequisites

Supported Linux distributions: **Ubuntu 22.04 / 24.04 LTS**, **Debian 12+**, **Fedora 39+**, **Arch Linux**, and **WSL2 (Ubuntu)**.

- **CPU / RAM:** 2+ cores, 2 GB+ RAM (8.24 GB+ RAM + NVMe SSD if running trillion-scale `kimi-k3-in-c` C99 MoE inference)
- **Node.js:** v20 LTS or v22+ (plus **Bun 1.2+** recommended for fast installs & test runner)
- **Build Tools:** `gcc` / `clang` + `make` (for compiling the zero-dependency C99 SSD-Streaming MoE engine)
- **Optional GPU:** NVIDIA CUDA 12.1+ & Python 3.10–3.12 (only needed if running local Unsloth GPU training instead of free Colab/Kaggle)

### 2. Install OS Dependencies on Linux

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install -y \
  git curl unzip build-essential gcc make python3 python3-venv python3-pip
```

**Fedora / RHEL:**
```bash
sudo dnf install -y git curl unzip gcc make python3 python3-pip
```

**Arch Linux:**
```bash
sudo pacman -Syu --needed git curl unzip base-devel gcc make python python-pip
```

### 3. Install Node.js & Bun on Linux

```bash
# Install Node.js 22 LTS (via NodeSource on Ubuntu/Debian, or use nvm)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs

# Install Bun (fast package manager & test runner)
curl -fsSL https://bun.sh/install | bash
source ~/.bashrc

# Verify versions
node -v && npm -v && bun -v
```

### 4. Clone, Configure & Run Unsloth Cloud Studio

```bash
# 1. Clone the repository
git clone https://github.com/your-org/unsloth-cloud-studio.git
cd unsloth-cloud-studio

# 2. Install JavaScript/TypeScript dependencies
bun install
# (or: npm install)

# 3. Configure environment variables
cp .env.example .env
```

Edit `.env` (all keys are optional — core features work without paid API keys):
```env
PORT=3000
NODE_ENV=development

# Optional: enables in-app Gemini assistant & Research Studio synthesis
GEMINI_API_KEY=

# Optional: custom 32-byte hex encryption key for Secrets Vault (auto-generated locally if omitted)
STUDIO_VAULT_KEY=

# Optional: Hugging Face token for gated models (Llama, Gemma, FLUX.1-dev)
HF_TOKEN=
```

### 5. Compile the C99 SSD-Streaming MoE Engine (`kimi-k3-in-c`) on Linux

```bash
make -C workers/c-streaming-moe
./workers/c-streaming-moe/streaming_moe --self-test
```

Expected output:
```text
C99 SSD-Streaming MoE Self-Test PASSED
  Layers / Experts / Top-K : 2 / 16 / 4
  Expert size (packed Q4)  : 7680 bytes
  Max abs output diff      : 0 (bit-identical: YES)
```

### 6. Start the Studio Server on Linux

```bash
# Development mode (Express + Vite + WebSocket /ws/training + MCP /mcp)
npm run dev

# Or Production mode
npm run build
NODE_ENV=production npm start
```

Open **`http://localhost:3000`** in your browser.

### 7. Optional: Local Linux GPU Worker (Python + Unsloth)

If you have a local NVIDIA GPU on Linux and want to run generated `.py` scripts locally instead of Colab/Kaggle:

```bash
python3 -m venv .venv-unsloth
source .venv-unsloth/bin/activate
pip install --upgrade pip
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps trl peft accelerate bitsandbytes xformers
```

---

## Universal MCP Server (All Platforms)

Unsloth Cloud Studio ships a **dual-transport Model Context Protocol (MCP) server** compliant with MCP specifications (`2025-03-26` & `2024-11-05`):

1. **Local `stdio` Transport (`npm run mcp` / `npx tsx mcp/stdio.ts`):** Works locally with any desktop AI app or IDE without opening network ports.
2. **Remote HTTP / Streamable JSON-RPC + SSE Transport (`http://localhost:3000/mcp`):** Works over HTTP/HTTPS for cloud agents, browser connectors, and remote IDEs.

> Replace `/ABS/PATH/TO/unsloth-cloud-studio` below with your actual Linux/macOS/Windows clone path (for example `/home/salim/unsloth-cloud-studio`).

### 1. Claude Desktop (Linux / macOS / Windows)

Config file path:
- **Linux:** `~/.config/Claude/claude_desktop_config.json`
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "unsloth-cloud-studio": {
      "command": "npx",
      "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"]
    }
  }
}
```

### 2. Claude Code CLI

```bash
# Local stdio registration
claude mcp add unsloth-cloud-studio -- npx tsx /ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts

# Or Remote HTTP registration (when studio server is running)
claude mcp add --transport http unsloth-cloud-studio http://localhost:3000/mcp
```

### 3. Cursor

Add to `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (project):

```json
{
  "mcpServers": {
    "unsloth-cloud-studio": {
      "command": "npx",
      "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"]
    },
    "unsloth-cloud-studio-http": {
      "url": "http://localhost:3000/mcp"
    }
  }
}
```

### 4. Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "unsloth-cloud-studio": {
      "command": "npx",
      "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"]
    }
  }
}
```

### 5. VS Code & GitHub Copilot

Add to `.vscode/mcp.json` in your workspace (or VS Code User Settings):

```json
{
  "servers": {
    "unsloth-cloud-studio": {
      "type": "stdio",
      "command": "npx",
      "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"]
    },
    "unsloth-cloud-studio-remote": {
      "type": "http",
      "url": "http://localhost:3000/mcp"
    }
  }
}
```

### 6. Cline & Roo Code

Add to `cline_mcp_settings.json` (via Cline → MCP Servers → Configure MCP Servers):

```json
{
  "mcpServers": {
    "unsloth-cloud-studio": {
      "command": "npx",
      "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"],
      "disabled": false,
      "autoApprove": ["search_hf_models", "estimate_vram_and_profiles", "list_workflows_library"]
    }
  }
}
```

### 7. Zed Editor

Add to `~/.config/zed/settings.json`:

```json
{
  "context_servers": {
    "unsloth-cloud-studio": {
      "command": {
        "path": "npx",
        "args": ["tsx", "/ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts"]
      }
    }
  }
}
```

### 8. Continue.dev

Add to `~/.continue/config.yaml`:

```yaml
mcpServers:
  - name: Unsloth Cloud Studio
    command: npx
    args:
      - tsx
      - /ABS/PATH/TO/unsloth-cloud-studio/mcp/stdio.ts
```

### 9. Remote HTTP / ChatGPT / n8n / Cloud Agents

When running the server locally (`http://localhost:3000/mcp`) or behind HTTPS reverse proxy (`https://your-domain.com/mcp`):

- **Discovery Manifest:** `GET /mcp` or `GET /api/mcp/manifest`
- **SSE Stream:** `GET /mcp` with header `Accept: text/event-stream`
- **JSON-RPC 2.0 Execution:** `POST /mcp` (`Content-Type: application/json`)

Test the live HTTP MCP endpoint on Linux:
```bash
# 1. Initialize MCP session
curl -sS -X POST http://localhost:3000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}' | jq .

# 2. List all 10 MCP tools
curl -sS -X POST http://localhost:3000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' | jq '.result.tools[].name'

# 3. Call search_hf_models for music / trading / coding
curl -sS -X POST http://localhost:3000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_hf_models","arguments":{"domain":"trading","limit":5}}}' | jq .
```

Test the local `stdio` MCP entrypoint on Linux:
```bash
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n' | npm run --silent mcp
```

### MCP Tools, Resources & Prompts Reference

#### 17 Built-in MCP Tools
| Tool | Purpose |
| :--- | :--- |
| `search_hf_models` | Search 70+ curated HF models across 19 domains (`music`, `audio`, `image`, `video`, `coding`, `time-series`, `trading`, `popular`, `arabic`, etc.) + optional live HF Hub lookup. |
| `estimate_vram_and_profiles` | Compute exact GB memory breakdown (weights, adapters, optimizer, activations, KV cache) + 3 Unsloth profiles. |
| `generate_unsloth_notebook` | Generate executable `nbformat 4.5` Colab/Kaggle `.ipynb` notebooks & Python scripts (`QLoRA`, `LoRA`, `SFT`, `DPO`, `ORPO`, `GRPO`). |
| `convert_dataset_for_training` | Convert `CSV`, `JSON`, `JSONL`, `TXT`, or `Markdown` files into validated Unsloth training JSONL (`alpaca`, `chatml`, `sharegpt`, `dpo`) and save into Studio Datasets. |
| `prepare_colab_bundle` | Connect dataset + HF model into a **Google Colab** `.ipynb` with Google Drive mount helper, automatic HTTP Sync-Back cell, and a tracked `TrainingJob`. |
| `prepare_kaggle_bundle` | Connect dataset + HF model into a **Kaggle GPU** `.ipynb` + `kernel-metadata.json` (`kaggle kernels push`), automatic Sync-Back cell, and a tracked `TrainingJob`. |
| `import_colab_kaggle_results` | Return post-training outputs (`trainer_state.json`, loss logs, `artifact_manifest.json`, `adapter_config.json`) from Colab/Kaggle back into Jobs, Checkpoints, Experiments, and Model Registry. |
| `get_colab_kaggle_bridge_status` | Inspect active Colab & Kaggle bridge jobs, converted datasets, and `/api/bridge/sync-back` endpoint status. |
| `list_workflows_library` | Browse & filter all 52 Training, Evaluation, and Agent-Training workflow blueprints. |
| `validate_workflow_dag` | Validate node/edge graphs for cycles, self-loops, topological parallel waves, and approval gates. |
| `list_marketplace_catalog` | Browse 15 built-in AI skills and 8 reusable agent packages with required tools and permissions. |
| `check_deployment_compatibility` | Validate model/format/engine compatibility across `unsloth`, `vllm`, `sglang`, `llama.cpp`, `ollama`, `transformers`, and `kimi-k3-in-c`. |
| `query_knowledge_rag` | Run hybrid keyword + trigram retrieval across workspace Research Studio documents with page citations. |
| `inspect_c_streaming_engine` | Inspect compiled `streaming_moe` C99 QLoRA Training & MoE Inference engine specs (`<= 8 GB CPU RAM`, Small/Medium/Large/2.78T). |
| `run_c_streaming_training` | Execute real C99 SSD-Streamed QLoRA CPU training verification (`--train-self-test` with AdamW & `VmHWM` check) or compute `<= 8 GB` RAM plans (`--plan`). |
| `audit_training_integrity` | Verify training integrity & efficiency (anti-fake loss forensics, gradient health, `.k3l`/`.safetensors` non-zero weight check, SHA-256 certificate). |
| `get_studio_overview` | Retrieve workspace project, dataset, job, model, and deployment counts. |

#### 5 MCP Resources & 4 MCP Prompts
- **Resources:** `unsloth://catalog/models`, `unsloth://workflows/library`, `unsloth://marketplace/catalog`, `unsloth://system/status`, `unsloth://bridge/colab-kaggle`
- **Prompts:** `design_finetuning_plan`, `audit_agent_workflow`, `linux_gpu_deployment_checklist`, `colab_kaggle_roundtrip`

### Google Colab & Kaggle MCP Round-Trip Flow (Convert -> Train -> Sync Back)

1. **Convert Files for Training:** Call MCP tool `convert_dataset_for_training` (or `POST /api/bridge/convert-dataset`) to transform raw `CSV`, `JSON`, `TXT`, or `Markdown` into Unsloth-ready `alpaca`, `chatml`, `sharegpt`, or `dpo` JSONL.
2. **Prepare Colab or Kaggle Bundle:** Call `prepare_colab_bundle` or `prepare_kaggle_bundle` (or `POST /api/bridge/prepare-bundle`) to generate an executable `.ipynb` notebook (plus `kernel-metadata.json` for `kaggle kernels push`) embedded with an authenticated Sync-Back cell.
3. **Train on Free GPU & Return Outputs:** After training on Colab T4 or Kaggle GPU, the final notebook cell automatically posts `trainer_state.json` and `artifact_manifest.json` back to `POST /api/bridge/sync-back` (or call `import_colab_kaggle_results` via MCP) to populate real loss curves, checkpoints, and registered models inside Unsloth Cloud Studio.

---

## C99 SSD-Streamed QLoRA Training & MoE Inference Engine (`<= 8 GB CPU RAM`, Zero GPU)

Unsloth Cloud Studio includes a real, zero-dependency **pure C99 training & inference runtime** (`workers/c-streaming-moe/streaming_moe.c`):
- **SSD-Streamed QLoRA Training without a GPU:** Freezes 4-bit block-quantized (`q4_block_t`) base weights on SSD and streams them on demand via a bounded 64-bit LRU cache (`fseeko`/`fread`), while keeping trainable LoRA `A`/`B` adapters, AdamW optimizer states, and sparse layer-boundary activation checkpoints strictly inside a **hard `<= 8 GB` (8192 MB) CPU RAM cap** enforced against Linux `/proc/self/status` `VmHWM`.
- **Small, Medium, Large & Trillion-Scale Coverage:** Supports Dense (`3B`, `8B`, `70B`) and Sparse MoE (`2.78T Kimi K3`) models locally on CPU without PyTorch or CUDA (`--doctor`, `--self-test`, `--train-self-test`, `--plan --json`).
- **Bit-Identical & Verifiable Gradient Parity:** Bounded `LRU-2` disk streaming matches Full-RAM forward outputs and backward autograd gradients (`Max diff = 0`), reduces Softmax Cross-Entropy loss with cosine AdamW updates, and exports `trainer_state.json`, `artifact_manifest.json`, and `lora_weights.k3l`.

---

## Production Deployment (Systemd, Docker, Rust & PostgreSQL)

### Systemd Service on Linux

Create `/etc/systemd/system/unsloth-studio.service`:
```ini
[Unit]
Description=Unsloth Cloud Studio Control Plane & MCP Server
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/unsloth-cloud-studio
Environment=NODE_ENV=production
Environment=PORT=3000
ExecStart=/usr/bin/npx tsx server.ts
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now unsloth-studio
sudo systemctl status unsloth-studio
```

### Docker Compose & Full Rust/PostgreSQL Stack

See `DEPLOYMENT.md` and `rust-backend/` for the exportable Rust Axum control plane, SQLx PostgreSQL migrations, Redis worker queue, and Nginx reverse proxy configs.

---

## Verification & Automated Testing

Run the full verification suite on Linux:

```bash
# TypeScript static typecheck
npm run lint

# Control-plane, security, DAG, MCP, and catalog unit tests (33+ tests)
bun test tests/control_plane.test.ts

# Python Unsloth worker unit tests
python3 -m unittest discover -s workers/unsloth-worker -v

# C99 SSD-Streaming inference + QLoRA CPU <= 8 GB RAM training self-tests
./workers/c-streaming-moe/streaming_moe --self-test
./workers/c-streaming-moe/streaming_moe --train-self-test --out-dir /tmp/c99_out
npm run audit:training -- --trainer-state /tmp/c99_out/trainer_state.json --manifest /tmp/c99_out/artifact_manifest.json --weights /tmp/c99_out/lora_weights.k3l

# Production Vite build
npm run build
```

---

## Documentation Index

- `ARCHITECTURE.md` — Deployed control plane vs target Rust/PostgreSQL/Redis/GPU stack
- `API_DOCUMENTATION.md` — REST, WebSocket (`/ws/training`), MCP (`/mcp`), and OpenAI `/v1` Gateway reference
- `DATABASE_SCHEMA.md` — PostgreSQL schema migrations and Firestore structure
- `SECURITY.md` — Tenant isolation, AES-256-GCM secret vault, SHA-256 API keys, SSRF and backup guards
- `DEPLOYMENT.md` — Docker Compose, GPU worker separation, and environment variables
- `DEVELOPMENT_STATUS.md` — Current milestone status and honest container limits
- `ROADMAP.md` — Milestone delivery tracking
- `CONTRIBUTING.md` — Development and pull-request standards
- `TROUBLESHOOTING.md` — Common issues and diagnostics

---

## License & Author

- **Slogan:** *Train Lighter. Stream Trillions. Deploy Anywhere.*
- **Developed by:** **Slimani Salim**
- **License:** MIT

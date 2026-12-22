# Unsloth Cloud Studio

A free-first, trilingual (**EN / AR RTL / FR**), dark/light SaaS control plane for AI model fine-tuning (Unsloth QLoRA / LoRA / SFT / DPO / ORPO / GRPO), NotebookLM-style AI Research, Dataset Engineering, Agent Factory, Skills Marketplace, Inference Playground, OpenAI-Compatible API Gateway, and Multi-Tenant Platform Operations.

## Key Capabilities

- **Model Discovery & Training Builder**: Live Hugging Face Hub proxy, 10-step Visual Training Builder, intelligent VRAM Estimator & Optimizer, and valid `nbformat 4.5` Unsloth `.ipynb` / `.py` generator for Google Colab and Kaggle.
- **Research Studio & Knowledge Bases**: 3-panel NotebookLM-style workspace supporting PDF, DOCX, XLSX, CSV, JSON, HTML, TXT, Markdown, and SSRF-safe URLs with hybrid RAG citations and traceable Doc-to-Dataset generation.
- **Agent Studio, Multi-Agent Tree & Skills Marketplace**: 16 Agent Factory templates, 15 built-in reusable skills, 8 agent packages, compatibility checks, security scanner, and credential-scrubbed `ucs.package/v1` export/import.
- **Model Hosting, Inference Playground & API Gateway**: 6 isolated engine contracts (`unsloth`, `vllm`, `sglang`, `llama.cpp`, `ollama`, `transformers`), 10-state deployment lifecycle requiring real HTTP health checks, and SHA-256 authenticated `/v1/*` OpenAI-compatible gateway.
- **Platform Operations & Admin Console**: Multi-tenant organizations, 5-role RBAC (`Owner`, `Administrator`, `Developer`, `Researcher`, `Viewer`), honest compute provider capabilities, configurable plan quotas without hardcoded prices, versioned storage metadata, async job queue with exponential backoff/DLQ/idempotency, verified SHA-256 backups, and redacted audit logs.

## Local Development (No GPU Required)

```bash
bun install
npm run dev
```

Open `http://localhost:3000`. All core workflows run locally without paid API keys or a GPU. For real QLoRA GPU training, export the generated `.ipynb` notebook to Google Colab or Kaggle and import `trainer_state.json` and `artifact_manifest.json` back into the studio.

## Verification

```bash
npm run lint
bun test tests/control_plane.test.ts
python3 -m unittest discover -s workers/unsloth-worker -v
npm run build
```

## Documentation Index

- `ARCHITECTURE.md` — Deployed control plane vs target Rust/PostgreSQL/Redis/GPU stack
- `DEVELOPMENT_STATUS.md` — Current milestone status and honest container limits
- `ROADMAP.md` — Milestone delivery tracking
- `API_DOCUMENTATION.md` — REST, WebSocket, and OpenAI-compatible Gateway reference
- `DATABASE_SCHEMA.md` — PostgreSQL schema migrations and Firestore structure
- `SECURITY.md` — Tenant isolation, secret vault, SHA-256 API keys, SSRF and backup guards
- `DEPLOYMENT.md` — Docker Compose, GPU worker separation, and environment variables
- `CONTRIBUTING.md` — Development and pull-request standards
- `TROUBLESHOOTING.md` — Common issues and diagnostics

# Architecture — Unsloth Cloud Studio

This document records the **actual deployed architecture** and cleanly separates what runs live inside this environment from what targets external Rust/PostgreSQL/GPU hosts.

## 1. Environment Reality (Inspected 2026-12-22)

| Capability | Status in Current Container | Impact |
| --- | --- | --- |
| Node.js `v22.24.0` / Bun `1.4.5` | Available | Powers live Express API, React 19 UI, and `bun test` |
| Python `3.11.2` (stdlib) | Available | Validates generated `.ipynb` notebooks, Python worker AST, and JSONL datasets |
| Outbound HTTPS to `huggingface.co` | Available | Live Hugging Face Hub model & dataset discovery works |
| `rustc` / `cargo` | Not installed | Rust workspace is materialized in `rust-backend/` with tests for local/Docker build |
| `postgres` / `psql` | Not installed | PostgreSQL migrations live in `rust-backend/migrations/` + `docker-compose.yml` |
| `nvidia-smi` / CUDA GPU | Not available (CPU-only gVisor, 2 cores, 4 GB RAM) | Real Unsloth QLoRA training executes externally on authorized Google Colab/Kaggle/CUDA GPU runtimes |

## 2. Live Control Plane (Currently Running on Port 3000)

```text
React 19 + Vite 8 + Tailwind v4 (EN/AR RTL, Dark/Light)
        │
        ▼
Express Control Plane (server.ts, TypeScript)
  ├── Versioned REST API (/api/v1/*, server/v1Router.ts, 120 req/min/IP rate limiter)
  ├── Research & Agent Factory API (/api/research/*, server/researchRouter.ts)
  │     ├── Document Intelligence Engine (server/documentEngine.ts: PDF/DOCX/XLSX/CSV/JSON/HTML/URL + Hybrid RAG)
  │     ├── Doc-to-Dataset Generator (server/datasetFromDocs.ts: dedup, PII scan, source traceability)
  │     └── 16 Editable Agent Factory Templates (server/agentTemplates.ts), Memory CRUD & Adapter Compatibility
  ├── AI Skills Marketplace & Agent Library (/api/marketplace/*, server/marketplaceRouter.ts)
  │     └── 15 Built-in Skills, 8 Agent Packages, Compatibility Engine, Security Scanner & ucs.package/v1 Export
  ├── Model Hosting & Inference Control Plane (/api/hosting/*, server/hostingRouter.ts)
  │     └── 6 Isolated Engine Specs, 7-Verdict Compatibility, Real OS Telemetry, HF Inspector & Temp Inference .ipynb
  ├── Deployments Lifecycle API (/api/v1/deployments/*, mounted before /api/v1)
  │     └── 10-State Deployment Machine (READY requires passing HTTP /v1/models health probe)
  ├── OpenAI-Compatible API Gateway (/v1/*, server/gatewayRouter.ts)
  │     └── SHA-256 Bearer Key Auth (timingSafeEqual), RPM Limits, Model ACLs & Real Upstream Forwarding
  ├── Platform Operations & Multi-Tenant Admin (/api/ops/*, /health, /ready, /api/v1/system/status, server/opsRouter.ts)
  │     └── Tenant RBAC, Honest Compute Providers, Storage Objects, Async Job Queue/DLQ, Quotas & Verified Backups
  ├── Strict 12-State Training Lifecycle Machine (server/stateMachine.ts) & path-traversal guard
  ├── Live WebSocket Hub (/ws/training, server/wsHub.ts) broadcasting job lifecycle events
  ├── Live Hugging Face Hub proxy (/api/hf/models, /api/hf/datasets)
  ├── Dataset Studio upload, schema validation & deduplication (/api/datasets)
  ├── GPU Memory Estimator & 3-profile Optimizer (/api/training/estimate)
  ├── Unsloth Notebook Generator (/api/notebooks/generate -> .ipynb + .py + artifact_manifest.json)
  ├── Metrics Importer (/api/jobs/:id/import-metrics -> parses trainer_state.json)
  ├── Real Artifact Importer (/api/models/import-artifact -> verifies manifest / adapter_config.json)
  ├── Post-Training Inference Tester (/api/models/:id/test-inference -> live OpenAI-compat endpoint or CLI)
  ├── Encrypted Secrets Vault (AES-256-GCM at rest; stripped from all client responses)
  └── Persistent File Store (.data/studio-db.json) + Firebase Auth / Cloud Firestore
```

## 3. Target Production Stack (On Disk in Repository)

- **`rust-backend/`**: Cargo workspace with:
  - `apps/api-server`: Axum HTTP API (`sqlx` PostgreSQL pool, migrations, `/api/health`, `/api/datasets/validate`, `/api/notebooks/generate`, `/api/models/import-artifact`).
  - `crates/dataset-engine`: JSONL validation engine with `#[cfg(test)]` unit tests.
  - `crates/notebook-generator`: Jupyter `nbformat 4.5` Unsloth QLoRA notebook generator with `#[cfg(test)]` unit tests.
  - `crates/training-state-machine`: Strict 12-state `LifecycleState` enum with `can_transition_to()` and unit tests.
  - `migrations/0001_init.sql`, `0002_acceptance_milestone.sql` & `0003_part3_spec.sql`: PostgreSQL schema for workspaces, users, projects, datasets, models, experiments, training jobs (with lifecycle state check constraint), metrics, checkpoints, model artifacts, inference tests, agents, agent executions, connections, and audit logs.
  - `docker-compose.yml` & `Dockerfile`: Brings up PostgreSQL 16, Rust API, and optional CUDA `unsloth-worker` profile.
- **`workers/unsloth-worker/`**: Isolated official Unsloth Python worker:
  - `train.py`: QLoRA/LoRA/SFT/DPO/GRPO trainer producing `lora_adapter/`, `trainer_state.json`, and `artifact_manifest.json` (SHA-256 checksums), plus `--dry-run-validate` mode.
  - `export.py`: LoRA adapter, merged 16-bit, safetensors, and GGUF Q4_K_M export.
  - `inference.py`: Loads the fine-tuned adapter for real post-training prompt verification on CUDA.
  - `validate_pipeline.py`: Pure-stdlib AST validator for Python scripts and `.ipynb` cells.
  - `test_worker.py`: Runnable `unittest` suite verified in this container.

## 4. Security Boundaries

- **Zero fake training**: Generated notebooks and reference baseline charts are clearly labeled. Only uploaded `trainer_state.json` or `artifact_manifest.json` records carry `Imported Real Metrics` / `Imported Real Artifact` provenance.
- **Read-only terminal**: Browser log viewer displays stored logs only; no host OS shell execution exists.
- **Secret isolation**: `secretsVault` uses AES-256-GCM server-side and is never returned in API responses or admin overviews.
- **SSRF guard on inference test**: Rejects non-HTTP(S) schemes and cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`).

# Roadmap — Unsloth Cloud Studio

Ordered implementation tracking against the 12-step delivery sequence.

| # | Milestone | Status | Notes |
| --- | --- | --- | --- |
| 1 | Rust backend (`rust-backend/`) | Source + Unit Tests Created | Includes `crates/training-state-machine` (12-state lifecycle enum). Cannot compile inside this sandbox (`cargo`/`rustc` absent); run `cargo test` & `docker compose up` on a Rust-enabled host. |
| 2 | PostgreSQL database & migrations | Migrations Created (`0001_init.sql`, `0002_acceptance_milestone.sql`, `0003_part3_spec.sql`) | Adds `workspaces`, `models`, `experiments`, `model_artifacts`, `agent_executions`, and lifecycle check constraint. `psql` not installed in container; live app persists to `.data/studio-db.json` + Cloud Firestore. |
| 3 | Frontend & Authentication | **Verified Live** | Bilingual EN/AR RTL, Dark/Light UI running on port 3000 with Google Sign-In (`firebase/auth`) and hardened Firestore rules deployed. |
| 4 | Hugging Face model discovery | **Verified Live** | `/api/hf/models` and `/api/hf/datasets` connect live to `huggingface.co/api`. |
| 5 | Dataset upload & validation | **Verified Live** | Supports JSONL/JSON/CSV/TXT upload, malformed line & duplicate detection, cleaning, versioning, plus Rust validator crate. |
| 6 | Official Unsloth worker | Source + CPU Tests Verified | `workers/unsloth-worker/` created and validated via `python3 -m unittest`; GPU execution requires authorized CUDA host. |
| 7 | Valid Google Colab & Kaggle notebooks | **Verified Live** | Generates valid `nbformat 4.5` `.ipynb` exporting `trainer_state.json`, `artifact_manifest.json` (SHA-256), and `unsloth_artifact.zip`. |
| 8 | Real QLoRA training workflow test | **Awaiting Authorized GPU Run** | Container is CPU-only (`nvidia-smi` absent). User must run the exported `.ipynb` on free Colab T4 / Kaggle T4 x2, then import outputs. |
| 9 | Artifact import & export | **Implemented Live** | `POST /api/models/import-artifact` imports `artifact_manifest.json` or PEFT `adapter_config.json`; `export.py` supports LoRA, merged 16-bit, GGUF Q4_K_M. |
| 10 | Experiment tracking & evaluation | **Implemented Live** | Multi-run curves, hyperparameter comparison, duplicate/reproduce, JSON/CSV report export, real `trainer_state.json` import, and live WebSocket `/ws/training` events. |
| 11 | Agent Studio | **Implemented Live** | Agent builder, Agent Training Data Generator (SFT/DPO), and Agent Performance Lab (execution traces + ratings). |
| 12 | Multi-agent systems & Part 3 Spec | **Implemented Live** | Hierarchical **Agent Tree** workspace + Graph Canvas (`@xyflow/react`), `/api/v1/*`, strict 12-state training lifecycle, WebSocket `/ws/training`. |
| 13 | Research Studio & Agent Factory (Part 4) | **Verified Live** | 3-panel NotebookLM-style workspace, hybrid RAG, Doc-to-Dataset, 16 Agent Factory templates, Agent Memory CRUD. |
| 14 | AI Skills Marketplace & Library (Part 6) | **Verified Live** | 15 built-in skills, 8 agent packages, compatibility engine, security scanner, `ucs.package/v1` export/import. |
| 15 | Model Hosting & API Gateway (Part 7) | **Verified Live** | 6 isolated engines, 10-state deployment lifecycle, SHA-256 `/v1/*` OpenAI-compatible gateway, temp Colab/Kaggle inference `.ipynb`. |
| 16 | Cloud Infrastructure & Admin Ops (Part 8) | **Verified Live** | Multi-tenant RBAC, 6 honest compute providers, storage objects, async job queue/DLQ, configurable quotas, verified SHA-256 backups, `0004` RLS migration, Redis/MinIO Compose, CI/CD & full docs. |

## First Acceptance Milestone Checklist

- [x] Select model from Hugging Face (live API verified)
- [x] Upload & validate dataset
- [x] Configure QLoRA hyperparameters + VRAM estimator
- [x] Generate valid Unsloth Colab/Kaggle `.ipynb` notebook (AST-verified)
- [ ] Execute QLoRA training on an authorized free GPU (Colab T4 / Kaggle GPU) — *requires user GPU session*
- [x] Artifact import endpoint & UI (`artifact_manifest.json` / `adapter_config.json`) ready
- [x] Post-training model test UI (live OpenAI-compatible endpoint + copyable `inference.py` command) ready

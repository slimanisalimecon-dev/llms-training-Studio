# Deployment & Infrastructure Guide

## Mode 1: Local / Cloud Preview Development (No GPU Required)
```bash
bun install
npm run dev
```
Environment variables are listed in `.env.example` (`GEMINI_API_KEY`, `APP_URL`, optional `HUGGINGFACE_TOKEN`, `STUDIO_SECRET_KEY`).

## Mode 2: Full Stack with Docker Compose (`rust-backend/`)
Starts PostgreSQL 16, Redis 7, and the isolated Rust API server:
```bash
cd rust-backend
docker compose up --build postgres redis api-server
```

Enable optional S3-compatible object storage (MinIO):
```bash
docker compose --profile storage up --build
```

Enable the isolated CUDA Unsloth Python training worker on GPU hosts:
```bash
docker compose --profile gpu up --build unsloth-worker
```

## GPU & Unsloth Notebook Workflow
When no local GPU is available, export the generated `nbformat 4.5` `.ipynb` notebook from **Notebook Generator** or **Playground & Gateway** to Google Colab or Kaggle, run on available free GPU quota, then import `trainer_state.json` and `artifact_manifest.json` back into the platform.

## Backup & Disaster Recovery
1. Create a verified snapshot via **Team & Admin → Backups & Comms** (`POST /api/ops/backups`).
2. Confirm `verified: true` (SHA-256 re-read integrity check).
3. For PostgreSQL production, run `pg_dump -Fc` and store encrypted dumps alongside MinIO bucket versioning.
4. Test recovery on an isolated staging database before relying on any backup schedule.

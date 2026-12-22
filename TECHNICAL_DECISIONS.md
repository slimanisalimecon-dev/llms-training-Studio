# Technical Decisions (ADR Log) — Unsloth Cloud Studio

Recorded as part of Part 9 Master Execution Plan repository inspection (2026-12-22).

## ADR-001: Dual-Layer Architecture (Live Control Plane + Target Rust Workspace)
- **Context**: The current execution container provides Node.js `v22.24.0`, Bun `1.4.5`, and Python `3.11.2`, but does **not** have `rustc`, `cargo`, `psql`, `redis-cli`, `docker`, or an NVIDIA GPU (`nvidia-smi`).
- **Decision**: Run a real, zero-mock TypeScript/Express control plane (`server.ts`, `server/*.ts`) on port 3000 for immediate end-to-end usability, while maintaining the production Rust Cargo workspace (`rust-backend/`), PostgreSQL migrations (`0001`–`0004`), Docker Compose (`postgres`, `redis`, `minio`, `gpu` worker profile), and isolated Python Unsloth worker (`workers/unsloth-worker/`) on disk ready for GPU/Rust hosts.
- **Consequence**: Users can test model discovery, dataset validation, notebook generation, RAG, agents, workflow DAG validation, hosting contracts, gateway security, and ops/admin immediately without paid infrastructure.

## ADR-002: Free-First Compute & Honest Telemetry
- **Context**: No local CUDA GPU exists in the container, and free-tier Colab/Kaggle GPUs are ephemeral.
- **Decision**: Never simulate GPU metrics, training loss curves, or inference completions. Report GPU metrics honestly as `"Not available"`, keep deployment readiness gated behind real HTTP health probes, and treat Colab/Kaggle `.ipynb` generation + artifact import (`trainer_state.json`, `artifact_manifest.json`) as the first-class training workflow.

## ADR-003: Auth & Persistence Strategy
- **Context**: Hosted PostgreSQL is unavailable inside this preview sandbox.
- **Decision**: Use Firebase Authentication (Google Sign-In) + Cloud Firestore (`firestore.rules` validated and deployed) alongside local `.data/studio-db.json` for fast local control-plane state, while keeping PostgreSQL migrations `0001`–`0004` (including RLS on `storage_objects` and `job_queue`) ready for Docker/production deployments.

## ADR-004: Zero Trust Secrets & Gateway Keys
- **Decision**: API connection secrets are encrypted at rest with AES-256-GCM (`secretsVault`) and stripped from all client responses and backups. Gateway API keys (`ucs_live_...`) are stored strictly as SHA-256 hashes and verified via `crypto.timingSafeEqual`. Logs and audit entries pass through `redactObservabilitySecrets()`.

## ADR-005: Graph-Validated Multi-Agent Workflows
- **Decision**: Enforce DAG acyclicity, node-existence checks, self-loop rejection, parallel execution wave computation, and `maxIterations` ceilings server-side via `server/workflowEngine.ts` before saving any workflow mutation.

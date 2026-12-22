# API Documentation

## Health & Observability
- `GET /health` — Lightweight liveness check.
- `GET /ready` — Readiness probe verifying local control-plane store availability.
- `GET /api/v1/system/status` — Redacted service status, host CPU/RAM telemetry, honest `"Not available"` GPU reporting, queue summary.

## Platform Operations & Admin (`/api/ops/*`)
- `GET /api/ops/overview` — Admin KPIs, service status, redacted audit log.
- `GET /api/ops/organizations` / `POST /api/ops/organizations` / `PATCH /api/ops/organizations/:id` — Multi-tenant organization management.
- `POST /api/ops/tenant-check` — Verify tenant isolation and RBAC permission decision.
- `PATCH /api/ops/members/:id/suspend` / `PATCH /api/ops/members/:id/role` — Audited member suspension and RBAC role updates.
- `GET /api/ops/providers` — Compute provider catalog with honest `ComputeCapabilities`.
- `GET /api/ops/storage-objects` / `POST /api/ops/storage-objects` / `DELETE /api/ops/storage-objects/:id` — Versioned storage metadata with SHA-256 checksums and quota checks.
- `GET /api/ops/queue` / `POST /api/ops/queue` / `POST /api/ops/queue/:id/cancel` / `POST /api/ops/queue/:id/fail-test` — Async job queue with idempotency keys, exponential backoff, and dead-letter tracking.
- `GET /api/ops/quotas` / `PATCH /api/ops/quotas/:planId` — Configurable plan quotas (no hardcoded commercial prices).
- `GET /api/ops/backups` / `POST /api/ops/backups` / `POST /api/ops/backups/:id/verify` — Verified SHA-256 backup snapshots.
- `GET /api/ops/announcements` / `POST /api/ops/announcements` / `DELETE /api/ops/announcements/:id` — Platform announcements.
- `GET /api/ops/notification-prefs` / `PATCH /api/ops/notification-prefs` — Notification preferences.

## OpenAI-Compatible API Gateway (`/v1/*`)
Requires `Authorization: Bearer ucs_live_<key>` (SHA-256 verified server-side, per-key RPM rate limit, model-level ACL):
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/completions`

## Deployments & Hosting
- `GET / POST /api/v1/deployments`
- `GET /api/v1/deployments/:id`, `/:id/health`, `/:id/start`, `/:id/stop`, `/:id/logs`
- `GET /api/hosting/engines`, `GET /api/hosting/resources`, `POST /api/hosting/hf/inspect`, `POST /api/hosting/compatibility`, `POST /api/hosting/inference-notebook`, `POST /api/hosting/playground/chat`, `GET / POST /api/hosting/api-keys`

## Core Studio, Research & Marketplace
- `/api/hf/models`, `/api/hf/datasets` — Live Hugging Face Hub proxy.
- `/api/datasets`, `/api/notebooks/generate`, `/api/jobs/:id/import-metrics`, `/api/models/import-artifact`.
- `/api/research/*` — Document Intelligence, Hybrid RAG, Doc-to-Dataset, 16 Agent Templates.
- `/api/marketplace/*` — 15 built-in skills, 8 agent packages, compatibility engine, security scanner, `ucs.package/v1` export/import.
- WebSocket `/ws/training` — Live training lifecycle updates.
- OpenAPI 3.1 schema: `GET /api/openapi.json`.

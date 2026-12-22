# Troubleshooting

## GPU Telemetry Shows `Not available`
This is expected in CPU-only containers without `nvidia-smi` / CUDA. Run exported `.ipynb` notebooks on Google Colab or Kaggle free GPU runtimes, or connect a verified user-managed GPU server.

## Gateway Returns `401 Unauthorized` or `503 Service Unavailable`
- **`401`**: Missing, invalid, or revoked Bearer `ucs_live_...` key. Create a new key in **Playground & Gateway → API Gateway**.
- **`503`**: No hosted deployment is in verified `READY` state with a passing HTTP health probe. Check endpoint reachability via `POST /api/v1/deployments/:id/health`.

## PostgreSQL / Redis Show `not_available` in `/api/v1/system/status`
In local dev without Docker, the app uses `.data/studio-db.json` and Firestore. To run PostgreSQL 16 and Redis 7, start `rust-backend/docker-compose.yml`.

## Job Stays in `RETRYING` or `DEAD_LETTER`
Inspect the `diagnosticError` field in **Team & Admin → Job Queue & DLQ**. Non-idempotent jobs (`training_orchestration`, `model_download`) never auto-retry without explicit safeguards.

## Backup Verification Fails
Do not restore an unverified snapshot. Create a fresh snapshot and check disk availability and file permissions in `.data/backups/`.

# Security Policy & Architecture

## Multi-Tenant Isolation & RBAC
- Five enforced roles: `Owner`, `Administrator`, `Developer`, `Researcher`, `Viewer`.
- `checkTenantAccess()` denies access to any private resource belonging to another organization unless explicitly authorized.
- Suspended accounts and organizations are blocked across operations.
- PostgreSQL migration `0004_part8_multitenant_ops.sql` enables Row-Level Security on tenant tables (`storage_objects`, `job_queue`).

## Credentials & Secrets
- **API Connections Vault**: Encrypted at rest with AES-256-GCM (`secretsVault`). Never sent to the browser or included in backups.
- **Gateway API Keys**: Generated as `ucs_live_...`, hashed with SHA-256, verified with `crypto.timingSafeEqual`. Plaintext keys are displayed once and never persisted.
- **Observability Redaction**: `redactObservabilitySecrets()` strips `sk-*`, `hf_*`, `ucs_live_*`, Bearer tokens, and inline secrets from logs, job diagnostics, and audit entries.

## Execution & Network Safety
- **SSRF Protection**: External URL ingestion and inference probes reject non-HTTP(S) schemes and cloud metadata hosts (`169.254.169.254`, `metadata.google.internal`).
- **Path Traversal Guard**: Artifact imports and backup verifiers enforce safe relative filenames and reject `..`, absolute paths, and drive letters.
- **Marketplace Static Scanner**: Blocks dangerous execution patterns and strips secrets from `ucs.package/v1` exports.
- **Zero Untrusted Execution**: Arbitrary user or model repository code is never executed inside the main API process.

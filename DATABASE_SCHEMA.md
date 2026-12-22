# Database Schema

## PostgreSQL Migrations (`rust-backend/migrations/`)

1. **`0001_init.sql`**: Core users, projects, datasets, training jobs, checkpoints, registered models, evaluations, agents, connections, and audit logs.
2. **`0002_acceptance_milestone.sql`**: Acceptance milestone fields for real artifact import metadata, checksums, and inference tests.
3. **`0003_part3_spec.sql`**: `workspaces`, `models`, `experiments`, `model_artifacts`, `agent_executions`, and strict 12-state training lifecycle check constraint.
4. **`0004_part8_multitenant_ops.sql`**:
   - `organizations` (`plan`: `Free | Individual | Pro | Team | Enterprise`, `status`: `Active | Suspended`)
   - `organization_members` (`role`: `Owner | Administrator | Developer | Researcher | Viewer`, `suspended`)
   - `storage_objects` (versioned metadata, `backend`, `checksum_sha256`, `download_permission`) — RLS enabled
   - `job_queue` (`idempotency_key` unique per org, `idempotent`, `attempts`, `max_retries`, `backoff_ms`, `state` incl. `DEAD_LETTER`) — RLS enabled
   - `plan_quotas` (configurable limits without hardcoded commercial prices)
   - `backup_snapshots` (`checksum_sha256`, `verified`, `verified_at`)
   - `platform_announcements`

## Live Development Store & Cloud Firestore

- During local/preview development without PostgreSQL, the control plane persists state to `.data/studio-db.json` (gitignored, encrypted `secretsVault` stripped from all client responses).
- User authentication uses Firebase Authentication (Google Sign-In) with hardened security rules deployed in `firestore.rules` (validated with `npx eslint firestore.rules`).

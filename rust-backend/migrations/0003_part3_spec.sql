-- Part 3 Specification Alignment: workspaces, experiments, model_artifacts, agent_executions, strict job lifecycle states

CREATE TABLE IF NOT EXISTS workspaces (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS models (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    provider TEXT NOT NULL,
    source_model_id TEXT NOT NULL,
    architecture TEXT NOT NULL,
    parameter_size TEXT NOT NULL,
    quantization TEXT NOT NULL,
    model_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS experiments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    training_job_id UUID REFERENCES training_jobs(id) ON DELETE SET NULL,
    experiment_name TEXT NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    evaluation_results JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_artifacts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    training_job_id UUID REFERENCES training_jobs(id) ON DELETE CASCADE,
    artifact_type TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    file_size BIGINT NOT NULL DEFAULT 0,
    checksum TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_executions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    input TEXT NOT NULL,
    output TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    duration_ms INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE training_jobs
    DROP CONSTRAINT IF EXISTS chk_training_jobs_lifecycle_state;

ALTER TABLE training_jobs
    ADD CONSTRAINT chk_training_jobs_lifecycle_state
    CHECK (status IN (
        'DRAFT',
        'VALIDATING',
        'READY',
        'QUEUED',
        'GENERATING_NOTEBOOK',
        'WAITING_FOR_COMPUTE',
        'RUNNING',
        'CHECKPOINTING',
        'EVALUATING',
        'COMPLETED',
        'FAILED',
        'CANCELLED',
        'Draft',
        'Configured',
        'Notebook Exported',
        'Externally Running',
        'Imported Metrics',
        'Completed',
        'Failed',
        'Cancelled',
        'Interrupted'
    ));

CREATE TABLE IF NOT EXISTS artifact_imports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    job_id UUID REFERENCES training_jobs(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    base_model_id TEXT NOT NULL,
    method TEXT NOT NULL,
    lora_rank INT,
    lora_alpha INT,
    export_format TEXT NOT NULL DEFAULT 'lora_adapter',
    storage_uri TEXT NOT NULL,
    sha256_checksum TEXT,
    provenance TEXT NOT NULL DEFAULT 'Imported Real Artifact',
    manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS inference_tests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    artifact_id UUID NOT NULL REFERENCES artifact_imports(id) ON DELETE CASCADE,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    latency_ms INT,
    execution_mode TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

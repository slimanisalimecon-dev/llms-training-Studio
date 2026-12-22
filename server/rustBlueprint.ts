export interface BlueprintFile {
  path: string;
  language: string;
  description: string;
  content: string;
}

export const RUST_MONOREPO_FILES: BlueprintFile[] = [
  {
    path: 'Cargo.toml',
    language: 'toml',
    description: 'Rust workspace manifest orchestrating API server, scheduler, and domain crates',
    content: `[workspace]
resolver = "2"
members = [
    "apps/api-server",
    "apps/scheduler",
    "apps/worker-manager",
    "crates/auth",
    "crates/database",
    "crates/model-registry",
    "crates/huggingface-client",
    "crates/dataset-engine",
    "crates/notebook-generator",
    "crates/training-orchestrator",
    "crates/gpu-manager",
    "crates/checkpoint-manager",
    "crates/experiment-tracker",
    "crates/agent-engine",
    "crates/secrets-manager",
]

[workspace.dependencies]
axum = { version = "0.7", features = ["ws", "multipart"] }
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
sqlx = { version = "0.8", features = ["runtime-tokio-rustls", "postgres", "uuid", "chrono", "json"] }
tower = "0.5"
tower-http = { version = "0.6", features = ["cors", "trace"] }
tracing = "0.1"
tracing-subscriber = "0.3"
reqwest = { version = "0.12", features = ["json", "rustls-tls"] }
uuid = { version = "1", features = ["v4", "serde"] }
chrono = { version = "0.4", features = ["serde"] }
aes-gcm = "0.10"
`,
  },
  {
    path: 'apps/api-server/src/main.rs',
    language: 'rust',
    description: 'Axum HTTP & WebSocket server entrypoint managing projects, Unsloth jobs, and notebook exports',
    content: `use axum::{routing::{get, post}, Json, Router, extract::State};
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use std::net::SocketAddr;
use tower_http::trace::TraceLayer;

#[derive(Clone)]
struct AppState {
    pool: sqlx::PgPool,
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "engine": "unsloth-cloud-studio-rust" }))
}

async fn list_projects(State(_state): State<AppState>) -> Json<Value> {
    Json(json!({ "projects": [] }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let db_url = std::env::var("DATABASE_URL")?;
    let pool = PgPoolOptions::new().max_connections(16).connect(&db_url).await?;
    sqlx::migrate!("../../migrations").run(&pool).await?;

    let state = AppState { pool };
    let app = Router::new()
        .route("/health", get(health))
        .route("/api/projects", get(list_projects))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    tracing::info!("Unsloth Cloud Studio Rust API listening on {addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
`,
  },
  {
    path: 'migrations/0001_init.sql',
    language: 'sql',
    description: 'PostgreSQL schema covering users, projects, datasets, training jobs, checkpoints, agents, and deployments',
    content: `CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT,
    tags TEXT[] DEFAULT '{}',
    archived BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE datasets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    format TEXT NOT NULL,
    template_type TEXT NOT NULL,
    row_count INT NOT NULL DEFAULT 0,
    size_bytes BIGINT NOT NULL DEFAULT 0,
    storage_uri TEXT NOT NULL,
    validation_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE training_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    method TEXT NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    config JSONB NOT NULL,
    provenance TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE training_metrics (
    id BIGSERIAL PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
    step INT NOT NULL,
    train_loss DOUBLE PRECISION,
    val_loss DOUBLE PRECISION,
    learning_rate DOUBLE PRECISION,
    grad_norm DOUBLE PRECISION,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_training_metrics_job_step ON training_metrics(job_id, step);

CREATE TABLE checkpoints (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
    step INT NOT NULL,
    format TEXT NOT NULL,
    size_mb DOUBLE PRECISION NOT NULL,
    storage_uri TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    model_id TEXT NOT NULL,
    system_prompt TEXT NOT NULL,
    tools JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE api_connections (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    label TEXT NOT NULL,
    encrypted_secret BYTEA NOT NULL,
    nonce BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
`,
  },
  {
    path: 'workers/unsloth-worker/requirements.txt',
    language: 'text',
    description: 'Isolated Python Unsloth worker dependencies',
    content: `torch>=2.4.0
unsloth>=2025.1
trl>=0.12.0
peft>=0.13.0
accelerate>=1.0.0
bitsandbytes>=0.44.0
datasets>=3.0.0
safetensors>=0.4.5
huggingface_hub>=0.26.0
`,
  },
  {
    path: 'workers/unsloth-worker/Dockerfile',
    language: 'dockerfile',
    description: 'CUDA container for isolated Unsloth training execution',
    content: `FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
WORKDIR /worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py evaluate.py export.py ./
ENTRYPOINT ["python3", "train.py"]
`,
  },
  {
    path: 'docker-compose.yml',
    language: 'yaml',
    description: 'Local PostgreSQL + Redis + Rust API development stack',
    content: `services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_DB: unsloth_studio
      POSTGRES_USER: studio
      POSTGRES_PASSWORD: \${POSTGRES_PASSWORD:-changeme}
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  api-server:
    build: .
    environment:
      DATABASE_URL: postgres://studio:\${POSTGRES_PASSWORD:-changeme}@postgres:5432/unsloth_studio
      REDIS_URL: redis://redis:6379
    ports:
      - "8080:8080"
    depends_on:
      - postgres
      - redis

volumes:
  pgdata:
`,
  },
];

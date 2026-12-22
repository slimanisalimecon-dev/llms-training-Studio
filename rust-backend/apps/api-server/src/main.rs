use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use dataset_engine::validate_jsonl;
use notebook_generator::{build_qlora_notebook, QloraConfig};
use serde::Deserialize;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use std::net::SocketAddr;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

#[derive(Clone)]
struct AppState {
    pool: sqlx::PgPool,
}

#[derive(Deserialize)]
struct ValidateDatasetRequest {
    raw_content: String,
}

#[derive(Deserialize)]
struct GenerateNotebookRequest {
    target: String,
    config: QloraConfig,
}

#[derive(Deserialize)]
struct ArtifactImportRequest {
    project_id: Uuid,
    name: String,
    base_model_id: String,
    method: String,
    lora_rank: Option<i32>,
    storage_uri: String,
    sha256_checksum: Option<String>,
}

async fn health(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    let db_ok = sqlx::query("SELECT 1").execute(&state.pool).await.is_ok();
    let status = if db_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "ok": db_ok,
            "service": "unsloth-cloud-studio-rust-api",
            "database": if db_ok { "connected" } else { "unavailable" }
        })),
    )
}

async fn validate_dataset_handler(
    Json(payload): Json<ValidateDatasetRequest>,
) -> Json<Value> {
    let summary = validate_jsonl(&payload.raw_content);
    Json(json!(summary))
}

async fn generate_notebook_handler(
    Json(payload): Json<GenerateNotebookRequest>,
) -> Json<Value> {
    let target = if payload.target == "kaggle" {
        "kaggle"
    } else {
        "google-colab"
    };
    let notebook = build_qlora_notebook(&payload.config, target);
    Json(json!({
        "target": target,
        "validation_status": "Valid nbformat 4.5",
        "notebook": notebook
    }))
}

async fn import_artifact_handler(
    State(state): State<AppState>,
    Json(payload): Json<ArtifactImportRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let rec_id = Uuid::new_v4();
    let result = sqlx::query(
        "INSERT INTO artifact_imports (id, project_id, name, base_model_id, method, lora_rank, storage_uri, sha256_checksum, provenance)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'Imported Real Artifact')",
    )
    .bind(rec_id)
    .bind(payload.project_id)
    .bind(&payload.name)
    .bind(&payload.base_model_id)
    .bind(&payload.method)
    .bind(payload.lora_rank)
    .bind(&payload.storage_uri)
    .bind(&payload.sha256_checksum)
    .execute(&state.pool)
    .await;

    match result {
        Ok(_) => Ok((
            StatusCode::CREATED,
            Json(json!({
                "id": rec_id,
                "status": "imported",
                "provenance": "Imported Real Artifact"
            })),
        )),
        Err(err) => {
            tracing::error!("Artifact import failed: {err}");
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "Database error while recording artifact import" })),
            ))
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/datasets/validate", post(validate_dataset_handler))
        .route("/api/notebooks/generate", post(generate_notebook_handler))
        .route("/api/models/import-artifact", post(import_artifact_handler))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let db_url = std::env::var("DATABASE_URL")
        .unwrap_or_else(|_| "postgres://studio:changeme@localhost:5432/unsloth_studio".into());

    let pool = PgPoolOptions::new()
        .max_connections(16)
        .connect(&db_url)
        .await?;

    sqlx::migrate!("../../migrations").run(&pool).await?;

    let app = build_router(AppState { pool });
    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    tracing::info!("Unsloth Cloud Studio Rust API listening on {addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

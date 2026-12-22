export const OPENAPI_SPEC = {
  openapi: '3.1.0',
  info: {
    title: 'Unsloth Cloud Studio API',
    version: '1.1.0',
    description:
      'REST API powering Unsloth Cloud Studio — model discovery, dataset validation, GPU memory estimation, executable Colab/Kaggle notebook generation, experiment tracking, agent data/eval labs, and workspace management.',
  },
  servers: [{ url: '/api', description: 'Active Studio API Server (v1 compatible)' }],
  paths: {
    '/workspace': { get: { summary: 'Load workspace state (secrets excluded)', responses: { '200': { description: 'OK' } } } },
    '/hf/models': { get: { summary: 'Search Hugging Face Hub models with Unsloth compatibility', responses: { '200': { description: 'OK' } } } },
    '/datasets': { post: { summary: 'Upload, parse, and validate JSONL/JSON/CSV/TXT dataset', responses: { '201': { description: 'Created' } } } },
    '/datasets/{id}/clean': { post: { summary: 'Deduplicate and remove invalid rows', responses: { '200': { description: 'OK' } } } },
    '/training/estimate': { post: { summary: 'Estimate itemized GPU VRAM and return 3 optimizer profiles', responses: { '200': { description: 'OK' } } } },
    '/notebooks/generate': { post: { summary: 'Generate valid executable Colab/Kaggle .ipynb and training job', responses: { '201': { description: 'Created' } } } },
    '/jobs/{id}/import-metrics': { post: { summary: 'Parse Hugging Face trainer_state.json or raw training logs', responses: { '200': { description: 'OK' } } } },
    '/jobs/{id}/duplicate': { post: { summary: 'Duplicate experiment snapshot for reproduction', responses: { '201': { description: 'Created' } } } },
    '/jobs/{id}/retry': { post: { summary: 'Queue retry of an interrupted or failed job', responses: { '200': { description: 'OK' } } } },
    '/agent-data': { post: { summary: 'Create structured agent training sample', responses: { '201': { description: 'Created' } } } },
    '/agent-data/synthetic': { post: { summary: 'Generate synthetic agent data via optional server-side LLM', responses: { '201': { description: 'Created' } } } },
    '/agent-evals': { post: { summary: 'Log agent execution trace & performance evaluation', responses: { '201': { description: 'Created' } } } },
    '/knowledge/retrieve': { post: { summary: 'Query indexed knowledge chunks with source citations', responses: { '200': { description: 'OK' } } } },
    '/deployments': { post: { summary: 'Create vLLM / llama.cpp / Transformers deployment recipe', responses: { '201': { description: 'Created' } } } },
    '/notifications': { get: { summary: 'List workspace event notifications', responses: { '200': { description: 'OK' } } } },
    '/storage/summary': { get: { summary: 'Compute storage footprint across workspace categories', responses: { '200': { description: 'OK' } } } },
    '/admin/overview': { get: { summary: 'Redacted administrative health & audit overview (no secrets)', responses: { '200': { description: 'OK' } } } },
    '/rust-blueprint': { get: { summary: 'Download Rust Axum + PostgreSQL monorepo & Unsloth worker files', responses: { '200': { description: 'OK' } } } },
  },
};

export const RELEASE_READINESS_GATES = [
  { gate: 'Frontend & API communication', status: 'Completed', note: 'Live React 19 + Express REST API serving all 24 workspace views.' },
  { gate: 'Hugging Face model discovery', status: 'Completed', note: 'Server-side proxy with offline Unsloth catalog fallback.' },
  { gate: 'Dataset upload, clean & split', status: 'Completed', note: 'Real JSONL/JSON/CSV/TXT parsing, deduplication & validation.' },
  { gate: 'GPU memory estimator & 3-profile optimizer', status: 'Completed', note: 'Itemized weights, adapter, optimizer, activation, and overhead math.' },
  { gate: 'Executable Colab/Kaggle .ipynb export', status: 'Completed', note: 'Valid Jupyter v4.5 JSON using official Unsloth FastLanguageModel APIs.' },
  { gate: 'Real training log / trainer_state import', status: 'Completed', note: 'Parses JSON history and regex step/loss logs into Recharts curves.' },
  { gate: 'Agent data gen & performance traces', status: 'Completed', note: 'Structured tool-calling builder + trace evaluator + dataset converter.' },
  { gate: 'Secrets encryption & terminal isolation', status: 'Completed', note: 'AES-256-GCM vault at rest; read-only log viewer (zero OS shell).' },
  { gate: 'Live Rust Axum + PostgreSQL runtime', status: 'Blueprint Exported', note: 'Complete Cargo workspace & SQLx migrations downloadable in Settings.' },
  { gate: 'Managed cloud GPU runtime execution', status: 'External Free-First', note: 'Executes in user-authorized Colab/Kaggle sessions per provider quotas.' },
  { gate: 'Email notification SMTP relay', status: 'In-App Active', note: 'In-app event notifications live; external SMTP relay optional.' },
];

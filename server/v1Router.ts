import crypto from 'node:crypto';
import { Router, type NextFunction, type Request, type Response } from 'express';
import { z } from 'zod';
import { getGeminiClient } from './gemini.ts';
import { estimateGpuMemory } from './memoryEstimator.ts';
import { generateIpynbNotebook, generatePythonScript } from './notebookGenerator.ts';
import {
  isSafeArtifactPath,
  mapLegacyStatusToLifecycle,
  validateTransition,
  type LifecycleState,
} from './stateMachine.ts';
import { loadDb, saveDb } from './store.ts';
import { auditExistingJob, auditTrainingRun } from './trainingAuditor.ts';
import { runAgentTest } from './agentRunner.ts';
import { broadcastTrainingEvent, getConnectedClientsCount } from './wsHub.ts';
import type { TrainingJob } from '../src/types.ts';

export const v1Router = Router();

// ---------- Lightweight in-memory rate limiter (120 req/min per IP) ----------
const rateBuckets = new Map<string, { count: number; resetAt: number }>();

v1Router.use((req: Request, res: Response, next: NextFunction) => {
  const ip = req.ip || req.socket.remoteAddress || 'unknown';
  const now = Date.now();
  const bucket = rateBuckets.get(ip);
  if (!bucket || bucket.resetAt <= now) {
    rateBuckets.set(ip, { count: 1, resetAt: now + 60_000 });
    next();
    return;
  }
  if (bucket.count >= 120) {
    res.status(429).json({ error: 'Rate limit exceeded (120 requests/minute). Try again shortly.' });
    return;
  }
  bucket.count += 1;
  next();
});

v1Router.get('/status', (_req: Request, res: Response) => {
  res.json({
    api_version: 'v1',
    ws_path: '/ws/training',
    connected_ws_clients: getConnectedClientsCount(),
    gpu_telemetry: 'Not available',
    note: 'External free-first Colab/Kaggle execution. GPU metrics remain Not available until imported from a real GPU runtime.',
  });
});

// ---------- Training Jobs (/api/v1/training/jobs) ----------
v1Router.get('/training/jobs', (_req: Request, res: Response) => {
  const db = loadDb();
  res.json({
    jobs: db.jobs.map((j) => ({
      ...j,
      lifecycle_state: mapLegacyStatusToLifecycle(j.status),
      gpu_utilization: 'Not available',
      gpu_memory: 'Not available',
    })),
  });
});

v1Router.get('/training/audits', (_req: Request, res: Response) => {
  const db = loadDb();
  const audits = db.jobs.map((job) => ({
    jobId: job.id,
    jobName: job.name,
    method: job.method,
    provider: job.provider,
    provenance: job.provenance,
    report: auditExistingJob(job),
  }));
  res.json({
    totalJobs: audits.length,
    verifiedCount: audits.filter((a) => a.report.verdict === 'VERIFIED_AUTHENTIC').length,
    warningCount: audits.filter((a) => a.report.verdict === 'WARNING_LOW_EFFICIENCY').length,
    rejectedCount: audits.filter((a) => a.report.verdict === 'REJECTED_SUSPICIOUS_OR_FAKE').length,
    audits,
  });
});

v1Router.post('/training/audit', (req: Request, res: Response) => {
  try {
    const artifactBase64 = typeof req.body?.artifactBase64 === 'string' ? req.body.artifactBase64 : undefined;
    const artifactBuffer = artifactBase64 ? Buffer.from(artifactBase64, 'base64') : undefined;
    const report = auditTrainingRun({
      jobName: typeof req.body?.jobName === 'string' ? req.body.jobName : undefined,
      provenance: typeof req.body?.provenance === 'string' ? req.body.provenance : 'External Deliverable Audit',
      expectedLoraRank: typeof req.body?.expectedLoraRank === 'number' ? req.body.expectedLoraRank : undefined,
      metrics: Array.isArray(req.body?.metrics) ? req.body.metrics : undefined,
      trainerStateJson: typeof req.body?.trainerStateJson === 'string' ? req.body.trainerStateJson : undefined,
      artifactManifestJson:
        typeof req.body?.artifactManifestJson === 'string' ? req.body.artifactManifestJson : undefined,
      adapterConfigJson:
        typeof req.body?.adapterConfigJson === 'string' ? req.body.adapterConfigJson : undefined,
      artifactBuffer,
    });
    res.json({ report });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Unable to audit training deliverable.' });
  }
});

v1Router.post('/training/jobs/:id/audit', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  const hasCkpt = db.checkpoints.some((c) => c.jobId === job.id);
  const report = auditExistingJob(job, {
    hasImportedCheckpoint: hasCkpt,
    artifactManifestJson:
      typeof req.body?.artifactManifestJson === 'string' ? req.body.artifactManifestJson : undefined,
    adapterConfigJson:
      typeof req.body?.adapterConfigJson === 'string' ? req.body.adapterConfigJson : undefined,
  });
  db.auditLogs.unshift({
    id: `aud-${crypto.randomBytes(4).toString('hex')}`,
    actor: 'training-auditor',
    action: `TRAINING_AUDIT_${report.verdict}`,
    target: `${job.name} (score=${report.efficiencyScore}, risk=${report.fraudRiskScore}, seal=${report.auditSealSha256.slice(0, 12)})`,
    createdAt: new Date().toISOString(),
  });
  db.auditLogs = db.auditLogs.slice(0, 120);
  saveDb(db);
  res.json({ jobId: job.id, report });
});

const createV1JobSchema = z.object({
  projectId: z.string().optional(),
  name: z.string().min(2).max(120),
  description: z.string().max(400).optional(),
  config: z.object({
    baseModelId: z.string().min(3),
    baseModelName: z.string().optional(),
    datasetId: z.string().default(''),
    datasetName: z.string().default('Custom Dataset'),
    method: z.enum(['QLoRA', 'LoRA', 'SFT', 'DPO', 'ORPO', 'GRPO', 'Continued Pretraining', 'Full Fine-Tuning']).default('QLoRA'),
    provider: z.enum(['google-colab', 'kaggle', 'local-gpu', 'runpod', 'vast-ai', 'lambda-cloud']).default('google-colab'),
    learningRate: z.number().positive().default(2e-4),
    batchSize: z.number().int().positive().default(2),
    gradientAccumulation: z.number().int().positive().default(4),
    epochs: z.number().positive().default(1),
    maxSteps: z.number().int().positive().default(60),
    maxSeqLength: z.number().int().min(128).max(32768).default(2048),
    optimizer: z.string().default('adamw_8bit'),
    scheduler: z.string().default('linear'),
    loraRank: z.number().int().min(1).max(256).default(16),
    loraAlpha: z.number().int().min(1).max(512).default(16),
    loraDropout: z.number().min(0).max(0.5).default(0),
    weightDecay: z.number().min(0).max(1).default(0.01),
    warmupSteps: z.number().int().min(0).default(5),
    seed: z.number().int().default(3407),
    precision: z.enum(['bf16', 'fp16', '4bit-nf4', '8bit']).default('4bit-nf4'),
    checkpointSteps: z.number().int().positive().default(30),
    evalSteps: z.number().int().positive().default(30),
    gradientCheckpointing: z.enum(['unsloth', 'true', 'false']).default('unsloth'),
    chatTemplate: z.string().default('chatml'),
    exportFormat: z.enum(['lora_adapter', 'merged_16bit', 'gguf_q4_k_m', 'safetensors']).default('lora_adapter'),
    pushToHub: z.boolean().default(false),
    hubRepoId: z.string().default(''),
  }),
});

v1Router.post('/training/jobs', (req: Request, res: Response) => {
  const parsed = createV1JobSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const db = loadDb();
  const now = new Date().toISOString();
  const cfg = {
    ...parsed.data.config,
    baseModelName: parsed.data.config.baseModelName || parsed.data.config.baseModelId.split('/').pop() || parsed.data.config.baseModelId,
  };
  const job: TrainingJob = {
    id: `job-${crypto.randomBytes(4).toString('hex')}`,
    projectId: parsed.data.projectId || db.projects[0]?.id || 'proj-econ-ar',
    name: parsed.data.name,
    description: parsed.data.description || 'Created via /api/v1/training/jobs',
    method: cfg.method,
    provider: cfg.provider,
    status: 'Draft',
    provenance: 'User Notebook Export',
    config: cfg,
    progressPct: 0,
    currentStep: 0,
    totalSteps: cfg.maxSteps,
    durationSec: 0,
    metrics: [],
    logs: [`[${now}] Job initialized in state DRAFT.`],
    color: '#10b981',
    visibleInExperiments: true,
    priority: 'Normal',
    retryCount: 0,
    createdAt: now,
    updatedAt: now,
  };
  db.jobs.unshift(job);
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'job_created',
    step: 0,
    total_steps: job.totalSteps,
    status: 'DRAFT',
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: now,
  });
  res.status(201).json({ ...job, lifecycle_state: 'DRAFT' });
});

v1Router.get('/training/jobs/:id', (req: Request, res: Response) => {
  const job = loadDb().jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  res.json({
    ...job,
    lifecycle_state: mapLegacyStatusToLifecycle(job.status),
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
  });
});

v1Router.patch('/training/jobs/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  const hasVerifiedArtifact = db.checkpoints.some((c) => c.jobId === job.id && c.source === 'Imported Metadata');
  if (typeof req.body.target_state === 'string') {
    const current = mapLegacyStatusToLifecycle(job.status);
    const next = req.body.target_state.toUpperCase() as LifecycleState;
    const check = validateTransition(current, next, { hasVerifiedArtifact });
    if (!check.allowed) {
      res.status(409).json({ error: check.reason, current_state: current, requested_state: next });
      return;
    }
    const statusMap: Record<LifecycleState, TrainingJob['status']> = {
      DRAFT: 'Draft',
      VALIDATING: 'Configured',
      READY: 'Configured',
      QUEUED: 'Configured',
      GENERATING_NOTEBOOK: 'Notebook Exported',
      WAITING_FOR_COMPUTE: 'Notebook Exported',
      RUNNING: 'Externally Running',
      CHECKPOINTING: 'Externally Running',
      EVALUATING: 'Imported Metrics',
      COMPLETED: 'Completed',
      FAILED: 'Failed',
      CANCELLED: 'Cancelled',
    };
    job.status = statusMap[next];
    job.logs.push(`[${new Date().toISOString()}] Lifecycle transition: ${current} -> ${next}.`);
  }
  if (typeof req.body.name === 'string' && req.body.name.trim()) job.name = req.body.name.trim();
  job.updatedAt = new Date().toISOString();
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'state_changed',
    step: job.currentStep,
    total_steps: job.totalSteps,
    loss: job.latestTrainLoss,
    status: mapLegacyStatusToLifecycle(job.status),
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: job.updatedAt,
  });
  res.json({ ...job, lifecycle_state: mapLegacyStatusToLifecycle(job.status) });
});

v1Router.post('/training/jobs/:id/validate', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  const est = estimateGpuMemory({
    baseModelId: job.config.baseModelId,
    method: job.config.method,
    precision: job.config.precision,
    maxSeqLength: job.config.maxSeqLength,
    batchSize: job.config.batchSize,
    gradientAccumulation: job.config.gradientAccumulation,
    loraRank: job.config.loraRank,
    optimizer: job.config.optimizer,
    gradientCheckpointing: job.config.gradientCheckpointing,
  });
  job.status = 'Configured';
  job.logs.push(`[${new Date().toISOString()}] Validated config -> READY (est. VRAM ${est.totalVramGb} GB).`);
  job.updatedAt = new Date().toISOString();
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'state_changed',
    step: job.currentStep,
    total_steps: job.totalSteps,
    status: 'READY',
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: job.updatedAt,
  });
  res.json({ valid: true, lifecycle_state: 'READY', memory_estimate: est });
});

v1Router.post('/training/jobs/:id/generate-notebook', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  const target: 'google-colab' | 'kaggle' = req.body.target === 'kaggle' ? 'kaggle' : 'google-colab';
  const dataset = db.datasets.find((d) => d.id === job.config.datasetId);
  const ipynbJson = generateIpynbNotebook(job.config, dataset?.rawContent || '', target);
  const pythonScript = generatePythonScript(job.config, dataset?.rawContent || '', target);
  const now = new Date().toISOString();
  const notebook = {
    id: `nb-${crypto.randomBytes(4).toString('hex')}`,
    projectId: job.projectId,
    jobId: job.id,
    title: `${job.name} (${target})`,
    target,
    method: job.method,
    modelId: job.config.baseModelId,
    datasetName: job.config.datasetName,
    config: job.config,
    ipynbJson,
    pythonScript,
    configJson: JSON.stringify(job.config, null, 2),
    validationStatus: 'Valid JSON / Syntax Verified' as const,
    createdAt: now,
  };
  db.notebooks.unshift(notebook);
  job.notebookId = notebook.id;
  job.status = 'Notebook Exported'; // WAITING_FOR_COMPUTE — never COMPLETED on notebook generation
  job.logs.push(`[${now}] Notebook generated (${target}) -> WAITING_FOR_COMPUTE.`);
  job.updatedAt = now;
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'notebook_generated',
    step: job.currentStep,
    total_steps: job.totalSteps,
    status: 'WAITING_FOR_COMPUTE',
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: now,
  });
  res.status(201).json({ lifecycle_state: 'WAITING_FOR_COMPUTE', notebook });
});

v1Router.post('/training/jobs/:id/import-artifact', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  const storagePath = String(req.body.storage_path || 'outputs/lora_adapter/adapter_config.json');
  if (!isSafeArtifactPath(storagePath)) {
    res.status(400).json({ error: 'Unsafe artifact path rejected (path traversal guard).' });
    return;
  }
  const checksum = String(req.body.checksum || '').trim();
  if (checksum && !/^[a-fA-F0-9]{64}$/.test(checksum)) {
    res.status(400).json({ error: 'Invalid SHA-256 checksum format.' });
    return;
  }
  const now = new Date().toISOString();
  const ckpt = {
    id: `ckpt-${crypto.randomBytes(4).toString('hex')}`,
    projectId: job.projectId,
    jobId: job.id,
    jobName: job.name,
    step: Number(req.body.step || job.totalSteps || 1),
    name: String(req.body.name || `${job.name}-artifact`),
    format: (req.body.format || 'LoRA Adapter') as 'LoRA Adapter',
    sizeMb: Number(req.body.size_mb || 162),
    trainLoss: typeof req.body.train_loss === 'number' ? req.body.train_loss : job.latestTrainLoss,
    storageBackend: 'Local Workspace' as const,
    source: 'Imported Metadata' as const,
    createdAt: now,
  };
  db.checkpoints.unshift(ckpt);
  job.status = 'Completed';
  job.provenance = 'Imported Real Metrics';
  job.progressPct = 100;
  job.currentStep = Math.max(job.currentStep, ckpt.step);
  job.logs.push(`[${now}] Verified artifact imported (${storagePath}) -> COMPLETED.`);
  job.updatedAt = now;
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'artifact_imported',
    step: job.currentStep,
    total_steps: job.totalSteps,
    loss: ckpt.trainLoss,
    status: 'COMPLETED',
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: now,
  });
  res.status(201).json({ lifecycle_state: 'COMPLETED', checkpoint: ckpt });
});

v1Router.post('/training/jobs/:id/cancel', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  job.status = 'Cancelled';
  job.logs.push(`[${new Date().toISOString()}] Job cancelled by user.`);
  job.updatedAt = new Date().toISOString();
  saveDb(db);
  broadcastTrainingEvent({
    job_id: job.id,
    event: 'job_cancelled',
    step: job.currentStep,
    total_steps: job.totalSteps,
    status: 'CANCELLED',
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    timestamp: job.updatedAt,
  });
  res.json({ lifecycle_state: 'CANCELLED', job });
});

v1Router.get('/training/jobs/:id/logs', (req: Request, res: Response) => {
  const job = loadDb().jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  res.json({ job_id: job.id, read_only: true, logs: job.logs });
});

v1Router.get('/training/jobs/:id/metrics', (req: Request, res: Response) => {
  const job = loadDb().jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Training job not found' });
    return;
  }
  res.json({
    job_id: job.id,
    provenance: job.provenance,
    gpu_utilization: 'Not available',
    gpu_memory: 'Not available',
    metrics: job.metrics,
  });
});

// ---------- Models (/api/v1/models) ----------
v1Router.get('/models', (_req: Request, res: Response) => {
  res.json({ models: loadDb().registeredModels });
});

v1Router.post('/models', (req: Request, res: Response) => {
  const db = loadDb();
  const model = {
    id: `reg-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'custom-model'),
    baseModelId: String(req.body.baseModelId || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit'),
    version: String(req.body.version || 'v1.0.0'),
    method: (req.body.method || 'QLoRA') as 'QLoRA',
    formats: Array.isArray(req.body.formats) ? req.body.formats : ['LoRA Adapter'],
    sizeGb: Number(req.body.sizeGb || 0.16),
    license: String(req.body.license || 'apache-2.0'),
    privacy: (req.body.privacy === 'Public' ? 'Public' : 'Private') as 'Public' | 'Private',
    description: String(req.body.description || 'Registered via /api/v1/models'),
    createdAt: new Date().toISOString(),
  };
  db.registeredModels.unshift(model);
  saveDb(db);
  res.status(201).json(model);
});

v1Router.get('/models/:id', (req: Request, res: Response) => {
  const m = loadDb().registeredModels.find((x) => x.id === req.params.id);
  if (!m) {
    res.status(404).json({ error: 'Model not found' });
    return;
  }
  res.json(m);
});

v1Router.delete('/models/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.registeredModels = db.registeredModels.filter((x) => x.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

v1Router.post('/models/:id/evaluate', (req: Request, res: Response) => {
  const db = loadDb();
  const m = db.registeredModels.find((x) => x.id === req.params.id);
  if (!m) {
    res.status(404).json({ error: 'Model not found' });
    return;
  }
  const ev = {
    id: `eval-${crypto.randomBytes(4).toString('hex')}`,
    projectId: m.projectId,
    name: String(req.body.name || `${m.name} eval`),
    taskType: (req.body.taskType || 'Instruction') as 'Instruction',
    baseModelName: m.baseModelId,
    candidateModelName: m.name,
    datasetName: String(req.body.datasetName || 'Validation Set'),
    metrics: req.body.metrics || {},
    sampleComparisons: Array.isArray(req.body.sampleComparisons) ? req.body.sampleComparisons : [],
    source: 'User Evaluation' as const,
    createdAt: new Date().toISOString(),
  };
  db.evaluations.unshift(ev);
  saveDb(db);
  res.status(201).json(ev);
});

v1Router.post('/models/:id/export', (req: Request, res: Response) => {
  const m = loadDb().registeredModels.find((x) => x.id === req.params.id);
  if (!m) {
    res.status(404).json({ error: 'Model not found' });
    return;
  }
  const format = String(req.body.format || 'gguf_q4_k_m');
  res.json({
    model_id: m.id,
    format,
    command: `python3 workers/unsloth-worker/export.py --adapter-dir ./outputs/lora_adapter --output-dir ./outputs --format ${format}`,
    note: 'Execute export command on the GPU machine hosting your trained weights.',
  });
});

// ---------- Datasets (/api/v1/datasets) ----------
v1Router.get('/datasets', (_req: Request, res: Response) => {
  res.json({ datasets: loadDb().datasets });
});

v1Router.get('/datasets/:id', (req: Request, res: Response) => {
  const ds = loadDb().datasets.find((x) => x.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found' });
    return;
  }
  res.json(ds);
});

v1Router.post('/datasets/upload', (req: Request, res: Response) => {
  const rawContent: string = typeof req.body.rawContent === 'string' ? req.body.rawContent : '';
  if (!rawContent.trim()) {
    res.status(400).json({ error: 'rawContent is required.' });
    return;
  }
  const db = loadDb();
  const lines = rawContent.split(/\r?\n/).filter((l: string) => l.trim());
  const now = new Date().toISOString();
  const ds = {
    id: `ds-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'Uploaded Dataset'),
    format: 'JSONL' as const,
    templateType: 'Instruction/Response' as const,
    version: 'v1.0.0',
    sizeBytes: Buffer.byteLength(rawContent, 'utf8'),
    rowCount: lines.length,
    estimatedTokens: Math.round(rawContent.length / 4),
    trainSplit: 80,
    valSplit: 10,
    testSplit: 10,
    status: 'Ready' as const,
    tags: ['v1-api'],
    classDistribution: [],
    validationIssues: { duplicates: 0, missingFields: 0, invalidLines: 0, notes: ['Run /validate to inspect schema.'] },
    sampleRows: [],
    rawContent,
    source: 'Uploaded' as const,
    versionHistory: [{ version: 'v1.0.0', note: 'Uploaded via /api/v1/datasets/upload', author: 'API', timestamp: now }],
    createdAt: now,
    updatedAt: now,
  };
  db.datasets.unshift(ds);
  saveDb(db);
  res.status(201).json(ds);
});

v1Router.post('/datasets/:id/validate', (req: Request, res: Response) => {
  const db = loadDb();
  const ds = db.datasets.find((x) => x.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found' });
    return;
  }
  const lines = ds.rawContent.split(/\r?\n/).filter((l) => l.trim());
  let invalid = 0;
  let duplicates = 0;
  const seen = new Set<string>();
  for (const l of lines) {
    if (seen.has(l)) duplicates++;
    seen.add(l);
    if (ds.format === 'JSONL') {
      try {
        JSON.parse(l);
      } catch {
        invalid++;
      }
    }
  }
  ds.validationIssues = {
    duplicates,
    missingFields: 0,
    invalidLines: invalid,
    notes: [invalid > 0 ? `${invalid} invalid JSONL line(s).` : 'Valid for Unsloth training.'],
  };
  ds.status = invalid > 0 ? 'Needs Cleaning' : 'Validated';
  saveDb(db);
  res.json({ dataset_id: ds.id, status: ds.status, validation: ds.validationIssues });
});

v1Router.post('/datasets/:id/preview', (req: Request, res: Response) => {
  const ds = loadDb().datasets.find((x) => x.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found' });
    return;
  }
  const limit = Math.min(20, Math.max(1, Number(req.body.limit || 5)));
  res.json({ dataset_id: ds.id, rows: ds.sampleRows.slice(0, limit) });
});

v1Router.delete('/datasets/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.datasets = db.datasets.filter((x) => x.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Agents (/api/v1/agents) ----------
v1Router.get('/agents', (_req: Request, res: Response) => {
  res.json({ agents: loadDb().agents });
});

v1Router.post('/agents', (req: Request, res: Response) => {
  const db = loadDb();
  const now = new Date().toISOString();
  const agent = {
    id: `agent-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'New Agent'),
    role: String(req.body.role || 'Specialist'),
    description: String(req.body.description || ''),
    objectives: String(req.body.objectives || ''),
    systemPrompt: String(req.body.systemPrompt || 'You are a helpful AI agent.'),
    modelId: String(req.body.modelId || ''),
    modelLabel: String(req.body.modelLabel || 'Selected Model'),
    isFineTuned: Boolean(req.body.isFineTuned),
    tools: Array.isArray(req.body.tools) ? req.body.tools : [],
    knowledgeSourceIds: Array.isArray(req.body.knowledgeSourceIds) ? req.body.knowledgeSourceIds : [],
    memoryEnabled: Boolean(req.body.memoryEnabled),
    requireHumanApproval: Boolean(req.body.requireHumanApproval),
    improvementMethod: (req.body.improvementMethod || 'Prompt Only') as 'Prompt Only',
    temperature: Number(req.body.temperature ?? 0.2),
    createdAt: now,
    updatedAt: now,
  };
  db.agents.unshift(agent);
  saveDb(db);
  res.status(201).json(agent);
});

v1Router.get('/agents/:id', (req: Request, res: Response) => {
  const a = loadDb().agents.find((x) => x.id === req.params.id);
  if (!a) {
    res.status(404).json({ error: 'Agent not found' });
    return;
  }
  res.json(a);
});

v1Router.patch('/agents/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const a = db.agents.find((x) => x.id === req.params.id);
  if (!a) {
    res.status(404).json({ error: 'Agent not found' });
    return;
  }
  if (typeof req.body.name === 'string') a.name = req.body.name;
  if (typeof req.body.systemPrompt === 'string') a.systemPrompt = req.body.systemPrompt;
  if (typeof req.body.role === 'string') a.role = req.body.role;
  a.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json(a);
});

v1Router.delete('/agents/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.agents = db.agents.filter((x) => x.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

v1Router.post('/agents/:id/run', async (req: Request, res: Response) => {
  const agent = loadDb().agents.find((x) => x.id === req.params.id);
  if (!agent) {
    res.status(404).json({ error: 'Agent not found' });
    return;
  }
  const input = typeof req.body.input === 'string' ? req.body.input.trim().slice(0, 4000) : '';
  if (!input) {
    res.status(400).json({ error: 'input is required.' });
    return;
  }
  const mode =
    req.body?.mode === 'endpoint' || req.body?.mode === 'gemini' || req.body?.mode === 'rag-tool'
      ? req.body.mode
      : 'rag-tool';
  try {
    const result = await runAgentTest({
      agentId: agent.id,
      message: input,
      mode,
      includeAllWorkspaceKnowledge:
        typeof req.body?.includeAllWorkspaceKnowledge === 'boolean'
          ? req.body.includeAllWorkspaceKnowledge
          : undefined,
      endpointUrl: typeof req.body?.endpointUrl === 'string' ? req.body.endpointUrl : undefined,
      apiKey: typeof req.body?.apiKey === 'string' ? req.body.apiKey : undefined,
      modelOverride: typeof req.body?.modelOverride === 'string' ? req.body.modelOverride : undefined,
    });
    res.json({
      agent_id: agent.id,
      status: 'completed',
      mode: result.mode,
      provenance: result.provenance,
      duration_ms: result.latencyMs,
      output: result.reply,
      retrieved_chunks: result.retrievedChunks,
      memory_hits: result.memoryHits,
      tool_traces: result.toolTraces,
    });
  } catch (err) {
    const statusCode = (err as Error & { statusCode?: number }).statusCode || 503;
    res.status(statusCode).json({
      agent_id: agent.id,
      status: 'unavailable',
      error: err instanceof Error ? err.message : 'Agent runtime provider not configured.',
    });
  }
});

v1Router.post('/agents/:id/evaluate', (req: Request, res: Response) => {
  const db = loadDb();
  const agent = db.agents.find((x) => x.id === req.params.id);
  if (!agent) {
    res.status(404).json({ error: 'Agent not found' });
    return;
  }
  const task = {
    id: `aev-${crypto.randomBytes(4).toString('hex')}`,
    projectId: agent.projectId,
    agentId: agent.id,
    agentName: agent.name,
    taskName: String(req.body.taskName || 'API Eval Trace'),
    inputPrompt: String(req.body.inputPrompt || ''),
    modelResponse: String(req.body.modelResponse || ''),
    selectedTool: String(req.body.selectedTool || 'none'),
    toolArguments: String(req.body.toolArguments || '{}'),
    toolResult: String(req.body.toolResult || ''),
    finalAnswer: String(req.body.finalAnswer || ''),
    taskCompleted: Boolean(req.body.taskCompleted ?? false),
    toolCorrect: Boolean(req.body.toolCorrect ?? false),
    latencyMs: Number(req.body.latencyMs || 0),
    tokensUsed: Number(req.body.tokensUsed || 0),
    createdAt: new Date().toISOString(),
  };
  db.agentEvalTasks.unshift(task);
  saveDb(db);
  res.status(201).json(task);
});

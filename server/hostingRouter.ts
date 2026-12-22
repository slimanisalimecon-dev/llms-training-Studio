import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { Router, type Request, type Response } from 'express';
import { z } from 'zod';
import {
  checkModelHostingCompatibility,
  generateGatewayApiKey,
  generateInferenceNotebook,
  getHostResourceSnapshot,
  INFERENCE_ENGINES,
  validateDeploymentTransition,
} from './hostingEngine.ts';
import {
  getCEnginePaths,
  runCEnginePlan,
  runCEngineTrainingVerification,
} from './cEngineRunner.ts';
import { loadDb, saveDb } from './store.ts';
import type { HostedDeployment, HostingMode, InferenceEngineId } from '../src/types.ts';

export const hostingRouter = Router();
export const deploymentsV1Router = Router();

function ensureHostingState(db: ReturnType<typeof loadDb>) {
  if (!Array.isArray(db.hostedDeployments)) db.hostedDeployments = [];
  if (!Array.isArray(db.gatewayApiKeys)) db.gatewayApiKeys = [];
}

function isSafeEndpointUrl(urlStr: string): boolean {
  try {
    const u = new URL(urlStr);
    if (u.protocol !== 'https:' && u.protocol !== 'http:') return false;
    const host = u.hostname.toLowerCase();
    // Block cloud metadata service IPs; localhost is allowed ONLY for explicit user local inference checks
    if (host === '169.254.169.254' || host === 'metadata.google.internal') return false;
    return true;
  } catch {
    return false;
  }
}

function pushAudit(db: ReturnType<typeof loadDb>, action: string, target: string) {
  db.auditLogs.unshift({
    id: `aud-${crypto.randomBytes(4).toString('hex')}`,
    actor: 'workspace',
    action,
    target,
    createdAt: new Date().toISOString(),
  });
  db.auditLogs = db.auditLogs.slice(0, 120);
}

// ---------- Engines & Host Resources ----------
hostingRouter.get('/engines', (_req: Request, res: Response) => {
  res.json({ engines: INFERENCE_ENGINES });
});

hostingRouter.get('/c-engine', (_req: Request, res: Response) => {
  const { srcPath, makefilePath, binPath } = getCEnginePaths();

  const sourceCode = fs.existsSync(srcPath) ? fs.readFileSync(srcPath, 'utf8') : '';
  const makefile = fs.existsSync(makefilePath) ? fs.readFileSync(makefilePath, 'utf8') : '';
  const binExists = fs.existsSync(binPath);
  const binBytes = binExists ? fs.statSync(binPath).size : null;

  res.json({
    available: sourceCode.length > 0,
    mode: 'SSD-Streamed QLoRA Training + Sparse/Dense Inference (<= 8 GB CPU RAM, No GPU)',
    ramCeilingGb: 8.0,
    ramCeilingMb: 8192,
    capabilities: [
      '4-bit Q4_0 SSD streaming via bounded LRU RAM cache (<= 8 GB CPU RAM)',
      'Exact analytical autograd + AdamW + activation checkpointing for QLoRA fine-tuning',
      'Supports Small (1B-3B), Medium (7B-32B), Large (70B), and Trillion MoE (2.78T) checkpoints',
      'Exports trainer_state.json, artifact_manifest.json, and binary lora_weights.k3l',
    ],
    sourceBytes: Buffer.byteLength(sourceCode, 'utf8'),
    binaryCompiled: binExists,
    binaryBytes: binBytes,
    officialRepoUrl: 'https://github.com/FareedKhan-dev/kimi-k3-in-c',
    kimiRequirements: {
      maxCpuRamGb: 8.0,
      freeNvmeTb: 1.7,
      checkpointSizeTb: 1.56,
      typicalSpeed: 'NVMe SSD bandwidth bound (~26-30+ s/token inference on 8 GB RAM)',
    },
    sourceCode,
    makefile,
  });
});

hostingRouter.post('/c-engine/plan', async (req: Request, res: Response) => {
  try {
    const plan = await runCEnginePlan({
      paramsBillion: req.body?.paramsBillion,
      layers: req.body?.layers,
      dim: req.body?.dim,
      hiddenDim: req.body?.hiddenDim,
      experts: req.body?.experts,
      topK: req.body?.topK,
      loraRank: req.body?.loraRank,
      ramBudgetMb: req.body?.ramBudgetMb,
    });
    res.json({ plan });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'C99 memory planner failed.' });
  }
});

hostingRouter.post('/c-engine/train-test', async (req: Request, res: Response) => {
  try {
    const result = await runCEngineTrainingVerification({
      steps: req.body?.steps,
      loraRank: req.body?.loraRank,
      learningRate: req.body?.learningRate,
      ramBudgetMb: req.body?.ramBudgetMb,
      saveToWorkspace: Boolean(req.body?.saveToWorkspace),
      modelName: typeof req.body?.modelName === 'string' ? req.body.modelName : undefined,
    });
    res.json(result);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'C99 QLoRA training execution failed.' });
  }
});

hostingRouter.get('/resources', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  res.json({
    ...getHostResourceSnapshot(),
    activeDeploymentsReady: db.hostedDeployments!.filter((d) => d.lifecycleState === 'READY').length,
    totalDeployments: db.hostedDeployments!.length,
    activeApiKeys: db.gatewayApiKeys!.filter((k) => !k.revoked).length,
  });
});

// ---------- Live Hugging Face Hub Model Inspector (Real Metadata + Gated Check) ----------
hostingRouter.post('/hf/inspect', async (req: Request, res: Response) => {
  const modelId = typeof req.body.modelId === 'string' ? req.body.modelId.trim() : '';
  if (!modelId || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(modelId)) {
    res.status(400).json({ error: 'Provide a valid Hugging Face repo id (e.g. unsloth/Qwen2.5-7B-Instruct-bnb-4bit).' });
    return;
  }
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);
    const upstream = await fetch(`https://huggingface.co/api/models/${modelId}`, {
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!upstream.ok) {
      res.status(upstream.status === 404 ? 404 : 502).json({
        error: `Hugging Face Hub returned HTTP ${upstream.status} for "${modelId}".`,
      });
      return;
    }
    const data = (await upstream.json()) as {
      id: string;
      author?: string;
      gated?: boolean | string;
      private?: boolean;
      downloads?: number;
      likes?: number;
      pipeline_tag?: string;
      tags?: string[];
      cardData?: { license?: string; language?: string | string[] };
      siblings?: Array<{ rfilename: string }>;
      lastModified?: string;
    };
    res.json({
      id: data.id,
      author: data.author || modelId.split('/')[0],
      gated: Boolean(data.gated),
      private: Boolean(data.private),
      downloads: typeof data.downloads === 'number' ? data.downloads : null,
      likes: typeof data.likes === 'number' ? data.likes : null,
      pipelineTag: data.pipeline_tag || null,
      license: data.cardData?.license || null,
      languages: data.cardData?.language || null,
      tags: Array.isArray(data.tags) ? data.tags.slice(0, 12) : [],
      fileCount: Array.isArray(data.siblings) ? data.siblings.length : null,
      filesPreview: Array.isArray(data.siblings) ? data.siblings.slice(0, 12).map((f) => f.rfilename) : [],
      lastModified: data.lastModified || null,
      repoUrl: `https://huggingface.co/${data.id}`,
      source: 'Live Hugging Face Hub API',
    });
  } catch (err) {
    res.status(502).json({ error: err instanceof Error ? err.message : 'Unable to reach Hugging Face Hub.' });
  }
});

// ---------- 7-Verdict Model Compatibility Engine ----------
hostingRouter.post('/compatibility', (req: Request, res: Response) => {
  const report = checkModelHostingCompatibility({
    modelId: String(req.body.modelId || ''),
    architecture: typeof req.body.architecture === 'string' ? req.body.architecture : undefined,
    paramsBillion: Number(req.body.paramsBillion || 7),
    format: String(req.body.format || 'LoRA Adapter'),
    engine: (req.body.engine || 'unsloth') as InferenceEngineId,
    availableVramGb: Number(req.body.availableVramGb ?? 0),
    gated: Boolean(req.body.gated),
    hasHfToken: Boolean(process.env.HUGGINGFACE_TOKEN),
    license: typeof req.body.license === 'string' ? req.body.license : undefined,
  });
  res.json({ report });
});

// ---------- Temporary Colab / Kaggle Inference Notebook ----------
hostingRouter.post('/inference-notebook', (req: Request, res: Response) => {
  const modelId = String(req.body.modelId || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit').trim();
  const target: 'google-colab' | 'kaggle' = req.body.target === 'kaggle' ? 'kaggle' : 'google-colab';
  const ipynb = generateInferenceNotebook({
    modelId,
    target,
    maxSeqLength: Number(req.body.maxSeqLength || 2048),
  });
  res.json({
    filename: `${modelId.split('/').pop() || 'model'}_${target}_inference.ipynb`,
    target,
    temporaryNotice: 'Temporary notebook sessions disconnect and do not provide persistent 24/7 hosting.',
    ipynbJson: ipynb,
  });
});

// ---------- Real Inference Playground Proxy (Zero Fake Model Responses) ----------
hostingRouter.post('/playground/chat', async (req: Request, res: Response) => {
  const endpointUrl = typeof req.body.endpointUrl === 'string' ? req.body.endpointUrl.trim() : '';
  const modelName = String(req.body.model || 'default');
  const messages = Array.isArray(req.body.messages) ? req.body.messages : [];
  if (!endpointUrl) {
    res.status(400).json({
      error: 'Provide a live OpenAI-compatible inference endpoint URL (e.g. your vLLM, llama-server, Ollama, or Colab tunnel). We never fabricate model outputs.',
    });
    return;
  }
  if (!isSafeEndpointUrl(endpointUrl)) {
    res.status(400).json({ error: 'Invalid or blocked endpoint URL.' });
    return;
  }

  const target = endpointUrl.endsWith('/chat/completions')
    ? endpointUrl
    : `${endpointUrl.replace(/\/$/, '')}/v1/chat/completions`;
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (typeof req.body.apiKey === 'string' && req.body.apiKey.trim()) {
    headers.Authorization = `Bearer ${req.body.apiKey.trim()}`;
  }

  const bodyPayload: Record<string, unknown> = {
    model: modelName,
    messages,
    temperature: Number(req.body.temperature ?? 0.3),
    max_tokens: Math.min(4096, Math.max(16, Number(req.body.maxTokens ?? 512))),
    top_p: Number(req.body.topP ?? 0.95),
  };
  if (typeof req.body.seed === 'number') bodyPayload.seed = req.body.seed;
  if (typeof req.body.repetitionPenalty === 'number') {
    bodyPayload.repetition_penalty = req.body.repetitionPenalty;
  }
  if (Array.isArray(req.body.stop) && req.body.stop.length) bodyPayload.stop = req.body.stop;

  const start = Date.now();
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);
    const upstream = await fetch(target, {
      method: 'POST',
      headers,
      body: JSON.stringify(bodyPayload),
      signal: controller.signal,
    });
    clearTimeout(timer);
    const totalMs = Date.now() - start;
    if (!upstream.ok) {
      res.status(502).json({ error: `Upstream inference server returned HTTP ${upstream.status}.`, totalMs });
      return;
    }
    const data = (await upstream.json()) as {
      choices?: Array<{ message?: { content?: string }; text?: string }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    const reply = data.choices?.[0]?.message?.content || data.choices?.[0]?.text || '';
    const completionTokens = data.usage?.completion_tokens ?? null;
    const promptTokens = data.usage?.prompt_tokens ?? null;
    const tokensPerSec =
      completionTokens && totalMs > 0 ? Number(((completionTokens / totalMs) * 1000).toFixed(1)) : null;

    res.json({
      reply,
      metrics: {
        totalMs,
        promptTokens,
        completionTokens,
        tokensPerSec,
        ttftMs: null, // Non-streaming proxy; report honestly as unavailable
        provenance: 'Measured from live endpoint',
      },
    });
  } catch (err) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Unable to reach inference endpoint.',
    });
  }
});

// ---------- API Gateway Keys (SHA-256 Hashed, Plaintext Shown ONCE) ----------
hostingRouter.get('/api-keys', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  // Never expose keyHash or plaintext
  const keys = db.gatewayApiKeys!.map(({ keyHash: _omit, ...safe }) => safe);
  res.json({ keys });
});

hostingRouter.post('/api-keys', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const name = String(req.body.name || 'Gateway API Key').trim().slice(0, 80);
  const rateLimitRpm = Math.min(600, Math.max(5, Number(req.body.rateLimitRpm || 60)));
  const allowedModelIds = Array.isArray(req.body.allowedModelIds) ? req.body.allowedModelIds.map(String) : [];

  const generated = generateGatewayApiKey();
  const entry = {
    id: `key-${crypto.randomBytes(4).toString('hex')}`,
    name,
    keyPrefix: generated.keyPrefix,
    keyHash: generated.keyHash,
    allowedModelIds,
    rateLimitRpm,
    revoked: false,
    requestsCount: 0,
    createdAt: new Date().toISOString(),
  };
  db.gatewayApiKeys!.unshift(entry);
  pushAudit(db, 'GATEWAY_API_KEY_CREATED', `${entry.name} (${entry.keyPrefix})`);
  saveDb(db);
  const { keyHash: _omit, ...safe } = entry;
  res.status(201).json({
    apiKey: safe,
    plaintextKeyOnce: generated.plaintext,
    notice: 'Save this key now — it is hashed with SHA-256 and cannot be retrieved again.',
  });
});

hostingRouter.post('/api-keys/:id/revoke', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const k = db.gatewayApiKeys!.find((x) => x.id === req.params.id);
  if (!k) {
    res.status(404).json({ error: 'API key not found' });
    return;
  }
  k.revoked = true;
  pushAudit(db, 'GATEWAY_API_KEY_REVOKED', k.name);
  saveDb(db);
  res.json({ ok: true });
});

hostingRouter.post('/api-keys/:id/rotate', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const k = db.gatewayApiKeys!.find((x) => x.id === req.params.id);
  if (!k) {
    res.status(404).json({ error: 'API key not found' });
    return;
  }
  const next = generateGatewayApiKey();
  k.keyPrefix = next.keyPrefix;
  k.keyHash = next.keyHash;
  k.revoked = false;
  pushAudit(db, 'GATEWAY_API_KEY_ROTATED', k.name);
  saveDb(db);
  const { keyHash: _omit, ...safe } = k;
  res.json({
    apiKey: safe,
    plaintextKeyOnce: next.plaintext,
    notice: 'Previous key immediately invalidated. Store the new key securely.',
  });
});

// ---------- Deployments REST API (/api/v1/deployments) ----------
const createDeploymentSchema = z.object({
  projectId: z.string().optional(),
  name: z.string().min(2).max(120),
  modelId: z.string().min(1),
  modelName: z.string().optional(),
  engine: z.enum(['unsloth', 'vllm', 'sglang', 'llama.cpp', 'ollama', 'transformers']).default('llama.cpp'),
  runtimeVersion: z.string().max(40).default('latest'),
  mode: z.enum(['Local', 'Temporary', 'User-Managed', 'External', 'Managed']).default('External'),
  endpointUrl: z.string().min(8),
  quantization: z.string().default('4-bit / GGUF Q4_K_M'),
  contextLength: z.number().int().min(256).max(131072).default(4096),
  maxConcurrency: z.number().int().min(1).max(128).default(4),
});

deploymentsV1Router.get('/', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  res.json({ deployments: db.hostedDeployments });
});

deploymentsV1Router.post('/', (req: Request, res: Response) => {
  const parsed = createDeploymentSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  if (!isSafeEndpointUrl(parsed.data.endpointUrl)) {
    res.status(400).json({ error: 'Invalid or blocked endpoint URL.' });
    return;
  }
  const db = loadDb();
  ensureHostingState(db);
  const now = new Date().toISOString();
  const model = db.registeredModels.find((m) => m.id === parsed.data.modelId);
  const dep: HostedDeployment = {
    id: `hdep-${crypto.randomBytes(4).toString('hex')}`,
    projectId: parsed.data.projectId || db.projects[0]?.id || 'proj-econ-ar',
    name: parsed.data.name,
    modelId: parsed.data.modelId,
    modelName: parsed.data.modelName || model?.name || parsed.data.modelId,
    engine: parsed.data.engine,
    runtimeVersion: parsed.data.runtimeVersion,
    mode: parsed.data.mode as HostingMode,
    endpointUrl: parsed.data.endpointUrl,
    quantization: parsed.data.quantization,
    contextLength: parsed.data.contextLength,
    maxConcurrency: parsed.data.maxConcurrency,
    lifecycleState: 'CREATED',
    lastHealthOk: false,
    apiCallsCount: 0,
    logs: [`[${now}] Deployment created in CREATED state. Run health check before marking READY.`],
    createdAt: now,
    updatedAt: now,
  };
  db.hostedDeployments!.unshift(dep);
  pushAudit(db, 'DEPLOYMENT_CREATED', `${dep.name} (${dep.engine}, ${dep.mode})`);
  saveDb(db);
  res.status(201).json({ deployment: dep });
});

deploymentsV1Router.get('/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const dep = db.hostedDeployments!.find((d) => d.id === req.params.id);
  if (!dep) {
    res.status(404).json({ error: 'Deployment not found' });
    return;
  }
  res.json({ deployment: dep });
});

async function executeRealHealthCheck(dep: HostedDeployment): Promise<{ ok: boolean; detail: string }> {
  const base = dep.endpointUrl.replace(/\/chat\/completions$/, '').replace(/\/$/, '');
  const probeUrl = base.endsWith('/v1') ? `${base}/models` : `${base}/v1/models`;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(probeUrl, { signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) return { ok: true, detail: `HTTP ${resp.status} from ${probeUrl}` };
    return { ok: false, detail: `Endpoint returned HTTP ${resp.status} at ${probeUrl}` };
  } catch (err) {
    return {
      ok: false,
      detail: err instanceof Error ? err.message : `Unreachable: ${probeUrl}`,
    };
  }
}

deploymentsV1Router.get('/:id/health', async (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const dep = db.hostedDeployments!.find((d) => d.id === req.params.id);
  if (!dep) {
    res.status(404).json({ error: 'Deployment not found' });
    return;
  }
  const now = new Date().toISOString();
  const result = await executeRealHealthCheck(dep);
  dep.lastHealthOk = result.ok;
  dep.lastHealthCheckAt = now;
  dep.lastHealthDetail = result.detail;
  dep.lifecycleState = result.ok ? 'READY' : dep.lifecycleState === 'READY' ? 'DEGRADED' : 'FAILED';
  dep.logs.push(`[${now}] Health check -> ${result.ok ? 'PASS (READY)' : 'FAIL'}: ${result.detail}`);
  dep.updatedAt = now;
  saveDb(db);
  res.json({ deploymentId: dep.id, ok: result.ok, state: dep.lifecycleState, detail: result.detail });
});

deploymentsV1Router.post('/:id/start', async (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const dep = db.hostedDeployments!.find((d) => d.id === req.params.id);
  if (!dep) {
    res.status(404).json({ error: 'Deployment not found' });
    return;
  }
  const now = new Date().toISOString();
  const health = await executeRealHealthCheck(dep);
  dep.lastHealthOk = health.ok;
  dep.lastHealthCheckAt = now;
  dep.lastHealthDetail = health.detail;
  const check = validateDeploymentTransition('HEALTH_CHECK', 'READY', { healthCheckPassed: health.ok });
  dep.lifecycleState = check.allowed ? 'READY' : 'FAILED';
  dep.logs.push(
    `[${now}] Start requested -> real health check ${health.ok ? 'succeeded (READY)' : 'failed (stays FAILED)'}: ${health.detail}`
  );
  dep.updatedAt = now;
  saveDb(db);
  res.json({ deployment: dep, health });
});

deploymentsV1Router.post('/:id/stop', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const dep = db.hostedDeployments!.find((d) => d.id === req.params.id);
  if (!dep) {
    res.status(404).json({ error: 'Deployment not found' });
    return;
  }
  const now = new Date().toISOString();
  dep.lifecycleState = 'STOPPED';
  dep.lastHealthOk = false;
  dep.logs.push(`[${now}] Deployment stopped.`);
  dep.updatedAt = now;
  pushAudit(db, 'DEPLOYMENT_STOPPED', dep.name);
  saveDb(db);
  res.json({ deployment: dep });
});

deploymentsV1Router.get('/:id/logs', (req: Request, res: Response) => {
  const db = loadDb();
  ensureHostingState(db);
  const dep = db.hostedDeployments!.find((d) => d.id === req.params.id);
  if (!dep) {
    res.status(404).json({ error: 'Deployment not found' });
    return;
  }
  res.json({ deploymentId: dep.id, state: dep.lifecycleState, logs: dep.logs });
});

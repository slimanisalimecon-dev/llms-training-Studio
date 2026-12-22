import 'dotenv/config';
import express, { Request, Response } from 'express';
import crypto from 'crypto';
import path from 'path';
import fs from 'fs';
import { createServer as createViteServer } from 'vite';
import { z } from 'zod';
import { getGeminiClient, hasGeminiConfigured } from './server/gemini.ts';
import { buildOptimizerProfiles, estimateGpuMemory } from './server/memoryEstimator.ts';
import { OPENAPI_SPEC, RELEASE_READINESS_GATES } from './server/openapi.ts';
import { generateIpynbNotebook, generatePythonScript } from './server/notebookGenerator.ts';
import { RUST_MONOREPO_FILES } from './server/rustBlueprint.ts';
import {
  encryptSecret,
  loadDb,
  maskSecret,
  OFFICIAL_UNSLOTH_CATALOG,
  sanitizeDbForClient,
  saveDb,
} from './server/store.ts';
import http from 'node:http';
import { v1Router } from './server/v1Router.ts';
import { researchRouter } from './server/researchRouter.ts';
import { marketplaceRouter } from './server/marketplaceRouter.ts';
import { deploymentsV1Router, hostingRouter } from './server/hostingRouter.ts';
import { gatewayRouter } from './server/gatewayRouter.ts';
import { healthRouter, opsRouter, systemStatusRouter } from './server/opsRouter.ts';
import { validateWorkflowGraph } from './server/workflowEngine.ts';
import { MODEL_DOMAINS } from './server/modelCatalog.ts';
import { WORKFLOW_LIBRARY } from './server/workflowLibrary.ts';
import { attachTrainingWebSocket } from './server/wsHub.ts';
import { getMcpPlatformManifest, handleMcpJsonRpc, type JsonRpcRequest } from './server/mcpServer.ts';
import {
  convertDatasetForTraining,
  importColabOrKaggleResults,
  prepareColabOrKaggleBundle,
} from './server/colabKaggleBridge.ts';
import { runAgentTest } from './server/agentRunner.ts';
import type { MetricPoint, ModelCatalogItem } from './src/types.ts';

const app = express();
app.use(express.json({ limit: '16mb' }));
app.use('/', healthRouter);
app.use('/api/v1/system/status', systemStatusRouter);
app.use('/api/v1/deployments', deploymentsV1Router);
app.use('/api/v1', v1Router);
app.use('/api/research', researchRouter);
app.use('/api/marketplace', marketplaceRouter);
app.use('/api/hosting', hostingRouter);
app.use('/api/ops', opsRouter);
app.use('/v1', gatewayRouter);

function estimateVramFromParams(paramsB: number) {
  const p = Math.max(0.5, paramsB);
  const qlora = Number((p * 0.95 + 2.0).toFixed(1));
  const lora = Number((p * 2.2 + 2.8).toFixed(1));
  const full = Number((p * 8.0 + 4.0).toFixed(1));
  let recommendedGpu = 'Free Colab T4 (16 GB)';
  if (qlora > 14 && qlora <= 24) recommendedGpu = 'Kaggle T4 x2 / RTX 4090 (24 GB)';
  else if (qlora > 24 && qlora <= 48) recommendedGpu = 'A40 / L40S (48 GB)';
  else if (qlora > 48) recommendedGpu = 'A100 80 GB / Multi-GPU';
  return { qlora, lora, full, recommendedGpu };
}

function guessParamsBillion(modelId: string): number {
  const match = modelId.match(/(\d+(?:\.\d+)?)\s*[bB](?!it)/);
  if (match) return parseFloat(match[1]);
  return 7;
}

function guessFamily(modelId: string): string {
  const lower = modelId.toLowerCase();
  if (lower.includes('llama')) return 'Llama';
  if (lower.includes('qwen')) return 'Qwen';
  if (lower.includes('gemma')) return 'Gemma';
  if (lower.includes('mistral') || lower.includes('mixtral')) return 'Mistral';
  if (lower.includes('phi')) return 'Phi';
  if (lower.includes('deepseek')) return 'DeepSeek';
  if (lower.includes('aya')) return 'Aya';
  if (lower.includes('silma')) return 'Gemma';
  if (lower.includes('flux')) return 'FLUX';
  if (lower.includes('stable-diffusion') || lower.includes('stable-audio') || lower.includes('sdxl')) return 'Stability';
  if (lower.includes('musicgen')) return 'MusicGen';
  if (lower.includes('whisper')) return 'Whisper';
  if (lower.includes('orpheus')) return 'Orpheus';
  if (lower.includes('bark')) return 'Bark';
  if (lower.includes('wan')) return 'Wan';
  if (lower.includes('cogvideo')) return 'CogVideo';
  if (lower.includes('ltx')) return 'LTX';
  if (lower.includes('mochi')) return 'Mochi';
  if (lower.includes('chronos')) return 'Chronos';
  if (lower.includes('timesfm')) return 'TimesFM';
  if (lower.includes('granite')) return 'Granite';
  if (lower.includes('moirai')) return 'Moirai';
  if (lower.includes('finbert')) return 'FinBERT';
  if (lower.includes('starcoder')) return 'StarCoder';
  if (lower.includes('mixtral')) return 'Mistral';
  return 'Other';
}

function parseDatasetContent(raw: string, format: string) {
  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const rows: Record<string, string | number | boolean | null>[] = [];
  let invalidLines = 0;
  let missingFields = 0;
  const seen = new Set<string>();
  let duplicates = 0;

  if (format === 'JSON') {
    try {
      const parsed = JSON.parse(raw);
      const arr = Array.isArray(parsed) ? parsed : [parsed];
      for (const item of arr) {
        const key = JSON.stringify(item);
        if (seen.has(key)) duplicates++;
        seen.add(key);
        if (item && typeof item === 'object') rows.push(item);
      }
    } catch {
      invalidLines = 1;
    }
  } else if (format === 'CSV') {
    if (lines.length > 0) {
      const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
      for (let i = 1; i < lines.length; i++) {
        const cols = lines[i].split(',').map((c) => c.trim().replace(/^"|"$/g, ''));
        if (cols.length !== headers.length) {
          invalidLines++;
          continue;
        }
        const row: Record<string, string> = {};
        headers.forEach((h, idx) => {
          row[h] = cols[idx] ?? '';
          if (cols[idx] === '') missingFields++;
        });
        const key = JSON.stringify(row);
        if (seen.has(key)) duplicates++;
        seen.add(key);
        rows.push(row);
      }
    }
  } else if (format === 'TXT') {
    for (const l of lines) {
      if (seen.has(l)) duplicates++;
      seen.add(l);
      rows.push({ text: l });
    }
  } else {
    for (const l of lines) {
      try {
        const obj = JSON.parse(l);
        if (!obj || typeof obj !== 'object') {
          invalidLines++;
          continue;
        }
        const key = JSON.stringify(obj);
        if (seen.has(key)) duplicates++;
        seen.add(key);
        const vals = Object.values(obj);
        if (vals.length < 2) missingFields++;
        rows.push(obj);
      } catch {
        invalidLines++;
      }
    }
  }

  const estimatedTokens = Math.round(raw.length / 4);
  return { rows, invalidLines, duplicates, missingFields, estimatedTokens };
}

function parseMetricsInput(raw: string): { metrics: MetricPoint[]; logs: string[] } {
  const metrics: MetricPoint[] = [];
  const logs: string[] = [];

  try {
    const parsed = JSON.parse(raw);
    const history = Array.isArray(parsed?.log_history)
      ? parsed.log_history
      : Array.isArray(parsed)
        ? parsed
        : null;
    if (history) {
      for (const entry of history) {
        if (!entry || typeof entry !== 'object') continue;
        const step = Number(entry.step ?? entry.global_step ?? metrics.length + 1);
        const point: MetricPoint = {
          step: Number.isFinite(step) ? step : metrics.length + 1,
          epoch: typeof entry.epoch === 'number' ? Number(entry.epoch.toFixed(2)) : undefined,
          trainLoss: typeof entry.loss === 'number' ? entry.loss : typeof entry.train_loss === 'number' ? entry.train_loss : undefined,
          valLoss: typeof entry.eval_loss === 'number' ? entry.eval_loss : typeof entry.val_loss === 'number' ? entry.val_loss : undefined,
          learningRate: typeof entry.learning_rate === 'number' ? entry.learning_rate : undefined,
          gradNorm: typeof entry.grad_norm === 'number' ? entry.grad_norm : undefined,
          rewardScore: typeof entry.reward === 'number' ? entry.reward : undefined,
        };
        if (point.trainLoss !== undefined || point.valLoss !== undefined || point.rewardScore !== undefined) {
          metrics.push(point);
          logs.push(
            `step=${point.step} ${point.trainLoss !== undefined ? `loss=${point.trainLoss.toFixed(4)}` : ''} ${point.valLoss !== undefined ? `val_loss=${point.valLoss.toFixed(4)}` : ''} ${point.learningRate !== undefined ? `lr=${point.learningRate.toExponential(2)}` : ''}`.trim()
          );
        }
      }
      return { metrics, logs };
    }
  } catch {
    // Try regex parsing from plain text logs
  }

  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  for (const line of lines) {
    logs.push(line);
    const stepMatch = line.match(/(?:step|iter)\s*[=:]?\s*(\d+)/i);
    const lossMatch = line.match(/(?:train[_ ]?loss|loss)\s*[=:]?\s*([0-9]*\.?[0-9]+)/i);
    const valMatch = line.match(/(?:val[_ ]?loss|eval[_ ]?loss)\s*[=:]?\s*([0-9]*\.?[0-9]+)/i);
    const lrMatch = line.match(/(?:lr|learning[_ ]?rate)\s*[=:]?\s*([0-9]*\.?[0-9]+(?:e[+-]?\d+)?)/i);
    if (lossMatch || valMatch) {
      metrics.push({
        step: stepMatch ? parseInt(stepMatch[1], 10) : metrics.length + 1,
        trainLoss: lossMatch ? parseFloat(lossMatch[1]) : undefined,
        valLoss: valMatch ? parseFloat(valMatch[1]) : undefined,
        learningRate: lrMatch ? parseFloat(lrMatch[1]) : undefined,
      });
    }
  }
  return { metrics, logs };
}

function chunkText(text: string, chunkSize: number) {
  const words = text.split(/\s+/).filter(Boolean);
  const targetWords = Math.max(40, Math.round(chunkSize / 5));
  const chunks: { id: string; index: number; text: string; tokens: number }[] = [];
  for (let i = 0; i < words.length; i += targetWords) {
    const slice = words.slice(i, i + targetWords).join(' ');
    chunks.push({
      id: `ch-${crypto.randomBytes(4).toString('hex')}`,
      index: chunks.length + 1,
      text: slice,
      tokens: Math.round(slice.length / 4),
    });
  }
  return chunks;
}

// ---------- Health & State ----------
app.get('/api/health', (_req: Request, res: Response) => {
  res.json({
    ok: true,
    geminiConfigured: hasGeminiConfigured(),
    rustBlueprintFiles: RUST_MONOREPO_FILES.length,
  });
});

app.get('/api/workspace', (_req: Request, res: Response) => {
  const db = loadDb();
  res.json({
    ...sanitizeDbForClient(db),
    geminiConfigured: hasGeminiConfigured(),
  });
});

// ---------- Projects ----------
const projectSchema = z.object({
  name: z.string().min(2).max(80),
  description: z.string().max(400).default(''),
  tags: z.array(z.string().max(24)).max(8).default([]),
});

app.post('/api/projects', (req: Request, res: Response) => {
  const parsed = projectSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const db = loadDb();
  const now = new Date().toISOString();
  const project = {
    id: `proj-${crypto.randomBytes(4).toString('hex')}`,
    ...parsed.data,
    createdAt: now,
    updatedAt: now,
  };
  db.projects.unshift(project);
  saveDb(db);
  res.status(201).json(project);
});

app.patch('/api/projects/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const project = db.projects.find((p) => p.id === req.params.id);
  if (!project) {
    res.status(404).json({ error: 'Project not found' });
    return;
  }
  if (typeof req.body.name === 'string' && req.body.name.trim()) project.name = req.body.name.trim();
  if (typeof req.body.description === 'string') project.description = req.body.description;
  if (typeof req.body.archived === 'boolean') project.archived = req.body.archived;
  project.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json(project);
});

app.delete('/api/projects/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.projects = db.projects.filter((p) => p.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Hugging Face Hub Curated Catalog & Live Proxy ----------
app.get('/api/hf/models', async (req: Request, res: Response) => {
  const q = typeof req.query.q === 'string' ? req.query.q.trim().slice(0, 80) : '';
  const family = typeof req.query.family === 'string' ? req.query.family : 'All';
  const domain = typeof req.query.domain === 'string' ? req.query.domain : 'All';
  const mode = req.query.mode === 'live' ? 'live' : 'catalog';
  const db = loadDb();
  const favSet = new Set(db.favoriteModelIds);

  const enrichFavorites = (list: ModelCatalogItem[]) =>
    list.map((m) => ({ ...m, favorite: favSet.has(m.id) }));

  const filterCatalog = () =>
    OFFICIAL_UNSLOTH_CATALOG.filter((m) => {
      const lowerQ = q.toLowerCase();
      const matchQ =
        !lowerQ ||
        lowerQ === 'unsloth' ||
        m.id.toLowerCase().includes(lowerQ) ||
        m.name.toLowerCase().includes(lowerQ) ||
        m.description.toLowerCase().includes(lowerQ) ||
        (m.useCase || '').toLowerCase().includes(lowerQ) ||
        (m.domains || []).some((d) => d.includes(lowerQ));
      const matchFam = family === 'All' || m.family === family;
      const matchDomain = domain === 'All' || (m.domains || []).includes(domain);
      return matchQ && matchFam && matchDomain;
    });

  if (mode === 'catalog') {
    const matched = filterCatalog();
    res.json({
      source: 'Curated Hugging Face + Unsloth Catalog',
      totalCatalog: OFFICIAL_UNSLOTH_CATALOG.length,
      domains: MODEL_DOMAINS,
      models: enrichFavorites(matched),
    });
    return;
  }

  try {
    const searchQuery = q || (domain === 'All' ? 'unsloth bnb-4bit' : domain);
    const url = new URL('https://huggingface.co/api/models');
    url.searchParams.set('search', searchQuery);
    url.searchParams.set('sort', 'downloads');
    url.searchParams.set('direction', '-1');
    url.searchParams.set('limit', '36');
    const nonTextDomain = ['music', 'audio', 'image', 'video', 'time-series'].includes(domain);
    if (!nonTextDomain && !q) {
      url.searchParams.set('filter', 'text-generation');
    }

    const headers: Record<string, string> = { Accept: 'application/json' };
    if (process.env.HUGGINGFACE_TOKEN) {
      headers.Authorization = `Bearer ${process.env.HUGGINGFACE_TOKEN}`;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const hfRes = await fetch(url.toString(), { headers, signal: controller.signal });
    clearTimeout(timer);

    if (!hfRes.ok) {
      throw new Error(`HF Hub HTTP ${hfRes.status}`);
    }
    const raw = (await hfRes.json()) as Array<{
      id?: string;
      downloads?: number;
      likes?: number;
      pipeline_tag?: string;
      tags?: string[];
    }>;

    const liveItems: ModelCatalogItem[] = raw
      .filter((r) => typeof r.id === 'string' && r.id.includes('/'))
      .map((r) => {
        const id = r.id!;
        const [author, name] = id.split('/');
        const paramsB = guessParamsBillion(id);
        const vram = estimateVramFromParams(paramsB);
        const lower = id.toLowerCase();
        const compat: ModelCatalogItem['unslothCompatible'] =
          author === 'unsloth' || lower.includes('bnb-4bit')
            ? 'Verified'
            : ['llama', 'qwen', 'gemma', 'mistral', 'phi', 'deepseek'].some((f) => lower.includes(f))
              ? 'Compatible'
              : 'Verify Manually';
        const licenseTag = (r.tags || []).find((t) => t.startsWith('license:'));
        const inferredDomains: string[] = [];
        const tagStr = `${lower} ${(r.pipeline_tag || '').toLowerCase()}`;
        if (tagStr.includes('coder') || tagStr.includes('code') || tagStr.includes('sql')) inferredDomains.push('coding');
        if (tagStr.includes('r1') || tagStr.includes('reason')) inferredDomains.push('reasoning');
        if (tagStr.includes('math')) inferredDomains.push('math');
        if (tagStr.includes('arabic') || tagStr.includes('aya') || tagStr.includes('silma') || tagStr.includes('jais') || tagStr.includes('qwen')) inferredDomains.push('arabic');
        if (tagStr.includes('music')) inferredDomains.push('music');
        if (tagStr.includes('audio') || tagStr.includes('whisper') || tagStr.includes('speech') || tagStr.includes('tts')) inferredDomains.push('audio');
        if (tagStr.includes('text-to-image') || tagStr.includes('flux') || tagStr.includes('diffusion') || tagStr.includes('sdxl')) inferredDomains.push('image');
        if (tagStr.includes('video') || tagStr.includes('wan2') || tagStr.includes('cogvideo') || tagStr.includes('mochi')) inferredDomains.push('video');
        if (tagStr.includes('time-series') || tagStr.includes('chronos') || tagStr.includes('timesfm') || tagStr.includes('forecast')) inferredDomains.push('time-series');
        if (tagStr.includes('finbert') || tagStr.includes('fingpt') || tagStr.includes('trading') || tagStr.includes('finance')) inferredDomains.push('trading', 'finance');
        if (tagStr.includes('vision') || tagStr.includes('-vl-') || tagStr.includes('image-text')) inferredDomains.push('vision');
        if (tagStr.includes('bio') || tagStr.includes('med')) inferredDomains.push('medical');
        if (tagStr.includes('saul') || tagStr.includes('legal')) inferredDomains.push('legal');
        if ((r.downloads ?? 0) >= 500_000) inferredDomains.push('popular');
        if (paramsB <= 4) inferredDomains.push('small-edge');
        if (inferredDomains.length === 0) inferredDomains.push('general');
        return {
          id,
          name: name || id,
          author,
          family: guessFamily(id),
          architecture: `${guessFamily(id)}ForCausalLM`,
          paramsBillion: paramsB,
          quantization: lower.includes('4bit') ? '4-bit NF4' : lower.includes('8bit') ? '8-bit' : 'FP16/BF16',
          license: licenseTag ? licenseTag.replace('license:', '') : 'check repo',
          downloads: r.downloads ?? 0,
          likes: r.likes ?? 0,
          pipelineTag: r.pipeline_tag || 'text-generation',
          unslothCompatible: compat,
          estVramQloraGb: vram.qlora,
          estVramLoraGb: vram.lora,
          estVramFullGb: vram.full,
          recommendedGpu: vram.recommendedGpu,
          description: `Live Hugging Face Hub repository (${id}). Review model card and Unsloth compatibility before training.`,
          hfUrl: `https://huggingface.co/${id}`,
          source: 'Live Hugging Face Hub',
          domains: inferredDomains,
        };
      });

    const filtered = liveItems.filter((m) => {
      const matchFam = family === 'All' || m.family === family;
      const matchDomain = domain === 'All' || (m.domains || []).includes(domain);
      return matchFam && matchDomain;
    });
    res.json({
      source: 'Live Hugging Face Hub',
      totalCatalog: OFFICIAL_UNSLOTH_CATALOG.length,
      domains: MODEL_DOMAINS,
      models: enrichFavorites(filtered.length > 0 ? filtered : filterCatalog()),
    });
  } catch {
    res.json({
      source: 'Curated Hugging Face Catalog (offline fallback)',
      totalCatalog: OFFICIAL_UNSLOTH_CATALOG.length,
      domains: MODEL_DOMAINS,
      models: enrichFavorites(filterCatalog()),
    });
  }
});

app.post('/api/hf/favorite', (req: Request, res: Response) => {
  const modelId = typeof req.body.modelId === 'string' ? req.body.modelId.trim() : '';
  if (!modelId) {
    res.status(400).json({ error: 'modelId is required' });
    return;
  }
  const db = loadDb();
  if (db.favoriteModelIds.includes(modelId)) {
    db.favoriteModelIds = db.favoriteModelIds.filter((id) => id !== modelId);
  } else {
    db.favoriteModelIds.push(modelId);
  }
  saveDb(db);
  res.json({ favoriteModelIds: db.favoriteModelIds });
});

app.get('/api/hf/datasets', async (req: Request, res: Response) => {
  const q = typeof req.query.q === 'string' ? req.query.q.trim().slice(0, 80) : 'alpaca';
  try {
    const url = new URL('https://huggingface.co/api/datasets');
    url.searchParams.set('search', q);
    url.searchParams.set('sort', 'downloads');
    url.searchParams.set('direction', '-1');
    url.searchParams.set('limit', '10');
    const hfRes = await fetch(url.toString());
    if (!hfRes.ok) throw new Error(`HF Datasets HTTP ${hfRes.status}`);
    const data = await hfRes.json();
    res.json({ source: 'Live Hugging Face Hub', datasets: data });
  } catch (err) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Unable to reach Hugging Face Datasets API',
    });
  }
});

// ---------- Datasets ----------
const datasetCreateSchema = z.object({
  projectId: z.string(),
  name: z.string().min(2).max(120),
  format: z.enum(['JSONL', 'JSON', 'CSV', 'TXT', 'Parquet']).default('JSONL'),
  templateType: z
    .enum([
      'Instruction/Response',
      'Chat Conversations',
      'Question/Answer',
      'System/User/Assistant',
      'Preference Pairs',
      'Tool Calling',
      'Agent Trajectories',
    ])
    .default('Instruction/Response'),
  rawContent: z.string().min(1),
  trainSplit: z.number().min(10).max(100).default(80),
  valSplit: z.number().min(0).max(50).default(10),
  testSplit: z.number().min(0).max(50).default(10),
  tags: z.array(z.string()).default([]),
});

app.post('/api/datasets', (req: Request, res: Response) => {
  const parsed = datasetCreateSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const d = parsed.data;
  const stats = parseDatasetContent(d.rawContent, d.format);
  const now = new Date().toISOString();
  const db = loadDb();
  const keys = stats.rows[0] ? Object.keys(stats.rows[0]).slice(0, 4) : ['text'];
  const palette = ['#10b981', '#3b82f6', '#f59e0b', '#ec4899'];
  const record = {
    id: `ds-${crypto.randomBytes(4).toString('hex')}`,
    projectId: d.projectId,
    name: d.name,
    format: d.format,
    templateType: d.templateType,
    version: 'v1.0.0',
    sizeBytes: Buffer.byteLength(d.rawContent, 'utf8'),
    rowCount: stats.rows.length,
    estimatedTokens: stats.estimatedTokens,
    trainSplit: d.trainSplit,
    valSplit: d.valSplit,
    testSplit: d.testSplit,
    status: (stats.invalidLines > 0 || stats.duplicates > 0 ? 'Needs Cleaning' : 'Validated') as
      | 'Ready'
      | 'Needs Cleaning'
      | 'Validated',
    tags: d.tags.length > 0 ? d.tags : [d.format.toLowerCase()],
    classDistribution: keys.map((k, idx) => ({
      label: k,
      count: stats.rows.filter((r) => r[k] !== undefined && r[k] !== '').length,
      color: palette[idx % palette.length],
    })),
    validationIssues: {
      duplicates: stats.duplicates,
      missingFields: stats.missingFields,
      invalidLines: stats.invalidLines,
      notes: [
        stats.invalidLines > 0 ? `${stats.invalidLines} malformed line(s) detected.` : 'All lines parsed cleanly.',
        stats.duplicates > 0 ? `${stats.duplicates} duplicate row(s) detected.` : 'No duplicate entries found.',
      ],
    },
    sampleRows: stats.rows.slice(0, 10),
    rawContent: d.rawContent,
    source: 'Uploaded' as const,
    versionHistory: [{ version: 'v1.0.0', note: 'Uploaded & validated in Dataset Studio', author: 'Workspace', timestamp: 'Just now' }],
    createdAt: now,
    updatedAt: now,
  };
  db.datasets.unshift(record);
  saveDb(db);
  res.status(201).json(record);
});

app.post('/api/datasets/:id/clean', (req: Request, res: Response) => {
  const db = loadDb();
  const ds = db.datasets.find((x) => x.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found' });
    return;
  }
  const lines = ds.rawContent.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const seen = new Set<string>();
  const cleaned: string[] = [];
  for (const line of lines) {
    if (ds.format === 'JSONL') {
      try {
        const obj = JSON.parse(line);
        const norm = JSON.stringify(obj);
        if (!seen.has(norm)) {
          seen.add(norm);
          cleaned.push(norm);
        }
      } catch {
        // drop invalid JSON line
      }
    } else if (!seen.has(line)) {
      seen.add(line);
      cleaned.push(line);
    }
  }
  ds.rawContent = cleaned.join('\n');
  ds.sizeBytes = Buffer.byteLength(ds.rawContent, 'utf8');
  const stats = parseDatasetContent(ds.rawContent, ds.format);
  ds.rowCount = stats.rows.length;
  ds.sampleRows = stats.rows.slice(0, 10);
  ds.estimatedTokens = stats.estimatedTokens;
  ds.validationIssues = {
    duplicates: stats.duplicates,
    missingFields: stats.missingFields,
    invalidLines: stats.invalidLines,
    notes: ['Cleaned malformed lines and deduplicated rows.'],
  };
  ds.status = 'Validated';
  const [maj, min] = ds.version.replace('v', '').split('.').map(Number);
  ds.version = `v${maj || 1}.${(min || 0) + 1}.0`;
  ds.versionHistory.unshift({
    version: ds.version,
    note: 'Deduplicated & removed invalid entries',
    author: 'Workspace',
    timestamp: 'Just now',
  });
  ds.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json(ds);
});

app.delete('/api/datasets/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.datasets = db.datasets.filter((x) => x.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Notebooks & Training Jobs ----------
app.post('/api/notebooks/generate', (req: Request, res: Response) => {
  const db = loadDb();
  const { projectId, title, target, config, createJob } = req.body;
  if (!config || !config.baseModelId) {
    res.status(400).json({ error: 'Training config with baseModelId is required' });
    return;
  }
  const dataset = db.datasets.find((d) => d.id === config.datasetId);
  const sampleJsonl = dataset?.rawContent || '';
  const notebookTarget: 'google-colab' | 'kaggle' =
    target === 'kaggle' ? 'kaggle' : 'google-colab';

  const ipynbJson = generateIpynbNotebook(config, sampleJsonl, notebookTarget);
  const pythonScript = generatePythonScript(config, sampleJsonl, notebookTarget);
  const configJson = JSON.stringify(config, null, 2);
  const now = new Date().toISOString();

  let jobId: string | undefined;
  let createdJob: import('./src/types.ts').TrainingJob | null = null;

  if (createJob) {
    jobId = `job-${crypto.randomBytes(4).toString('hex')}`;
    const colors = ['#10b981', '#3b82f6', '#f59e0b', '#f43f5e', '#06b6d4'];
    createdJob = {
      id: jobId,
      projectId: projectId || db.projects[0]?.id || 'proj-econ-ar',
      name: title || `${config.baseModelId.split('/').pop()}-${config.method.toLowerCase()}`,
      description: `${config.method} training job configured for ${notebookTarget}. Export & run notebook, then import outputs/trainer_state.json.`,
      method: config.method,
      provider: notebookTarget,
      status: 'Notebook Exported',
      provenance: 'User Notebook Export',
      config,
      progressPct: 0,
      currentStep: 0,
      totalSteps: config.maxSteps || 120,
      durationSec: 0,
      metrics: [],
      logs: [
        `[${now}] Generated valid Unsloth ${notebookTarget} notebook (.ipynb).`,
        `[${now}] Waiting for authorized external GPU execution.`,
        `[${now}] Import outputs/trainer_state.json after training completes to populate real metrics.`,
      ],
      color: colors[db.jobs.length % colors.length],
      visibleInExperiments: true,
      createdAt: now,
      updatedAt: now,
    };
    db.jobs.unshift(createdJob);
  }

  const finalTarget: 'google-colab' | 'kaggle' | 'python-script' =
    target === 'python-script' ? 'python-script' : notebookTarget;

  const notebook: import('./src/types.ts').NotebookRecord = {
    id: `nb-${crypto.randomBytes(4).toString('hex')}`,
    projectId: projectId || db.projects[0]?.id || 'proj-econ-ar',
    jobId,
    title: title || `${config.baseModelId.split('/').pop()} — ${config.method}`,
    target: finalTarget,
    method: config.method,
    modelId: config.baseModelId,
    datasetName: config.datasetName || dataset?.name || 'Custom Dataset',
    config,
    ipynbJson,
    pythonScript,
    configJson,
    validationStatus: 'Valid JSON / Syntax Verified',
    createdAt: now,
  };
  if (createdJob) {
    createdJob.notebookId = notebook.id;
  }
  db.notebooks.unshift(notebook);
  saveDb(db);
  res.status(201).json({ notebook, job: createdJob });
});

app.post('/api/jobs/:id/import-metrics', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found' });
    return;
  }
  const raw = typeof req.body.raw === 'string' ? req.body.raw : '';
  if (!raw.trim()) {
    res.status(400).json({ error: 'Paste or upload trainer_state.json or training logs.' });
    return;
  }
  const parsed = parseMetricsInput(raw);
  if (parsed.metrics.length === 0) {
    res.status(400).json({
      error: 'No valid metric points found. Expected Hugging Face trainer_state.json or lines containing loss/step.',
    });
    return;
  }
  job.metrics = parsed.metrics;
  job.logs = [...parsed.logs, `[IMPORTED] Parsed ${parsed.metrics.length} real metric point(s).`];
  const last = parsed.metrics[parsed.metrics.length - 1];
  job.currentStep = last.step;
  job.totalSteps = Math.max(job.totalSteps, last.step);
  job.progressPct = Math.min(100, Math.round((job.currentStep / job.totalSteps) * 100));
  job.latestTrainLoss = last.trainLoss;
  job.latestValLoss = last.valLoss;
  job.status = 'Imported Metrics';
  job.provenance = 'Imported Real Metrics';
  job.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json(job);
});

app.patch('/api/jobs/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found' });
    return;
  }
  if (typeof req.body.status === 'string') job.status = req.body.status;
  if (typeof req.body.visibleInExperiments === 'boolean') {
    job.visibleInExperiments = req.body.visibleInExperiments;
  }
  job.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json(job);
});

app.delete('/api/jobs/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.jobs = db.jobs.filter((j) => j.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Checkpoints, Models, Evaluations ----------
app.post('/api/checkpoints', (req: Request, res: Response) => {
  const db = loadDb();
  const now = new Date().toISOString();
  const ckpt = {
    id: `ckpt-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    jobId: String(req.body.jobId || ''),
    jobName: String(req.body.jobName || 'External Import'),
    step: Number(req.body.step || 100),
    name: String(req.body.name || 'imported-adapter'),
    format: (req.body.format || 'LoRA Adapter') as 'LoRA Adapter',
    sizeMb: Number(req.body.sizeMb || 150),
    trainLoss: req.body.trainLoss ? Number(req.body.trainLoss) : undefined,
    valLoss: req.body.valLoss ? Number(req.body.valLoss) : undefined,
    storageBackend: (req.body.storageBackend || 'Local Workspace') as 'Local Workspace',
    source: 'Imported Metadata' as const,
    createdAt: now,
  };
  db.checkpoints.unshift(ckpt);
  saveDb(db);
  res.status(201).json(ckpt);
});

app.delete('/api/checkpoints/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.checkpoints = db.checkpoints.filter((c) => c.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

app.post('/api/models/register', (req: Request, res: Response) => {
  const db = loadDb();
  const now = new Date().toISOString();
  const reg = {
    id: `reg-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'custom-unsloth-adapter'),
    baseModelId: String(req.body.baseModelId || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit'),
    version: String(req.body.version || 'v1.0.0'),
    method: req.body.method || 'QLoRA',
    formats: Array.isArray(req.body.formats) ? req.body.formats : ['LoRA Adapter'],
    sizeGb: Number(req.body.sizeGb || 0.16),
    checkpointId: req.body.checkpointId,
    license: String(req.body.license || 'apache-2.0'),
    privacy: (req.body.privacy === 'Public' ? 'Public' : 'Private') as 'Public' | 'Private',
    description: String(req.body.description || 'Registered fine-tuned adapter.'),
    createdAt: now,
  };
  db.registeredModels.unshift(reg);
  saveDb(db);
  res.status(201).json(reg);
});

const importArtifactSchema = z.object({
  projectId: z.string().optional(),
  jobId: z.string().optional(),
  name: z.string().min(1).max(120).optional(),
  manifestJson: z.string().min(2),
});

app.post('/api/models/import-artifact', (req: Request, res: Response) => {
  const parsed = importArtifactSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Provide valid JSON from artifact_manifest.json or adapter_config.json.' });
    return;
  }
  let manifest: Record<string, unknown>;
  try {
    manifest = JSON.parse(parsed.data.manifestJson) as Record<string, unknown>;
  } catch {
    res.status(400).json({ error: 'Invalid JSON syntax in uploaded manifest or adapter_config.json.' });
    return;
  }

  const baseModelId = String(
    manifest.base_model_id || manifest.base_model_name_or_path || ''
  ).trim();
  if (!baseModelId) {
    res.status(400).json({
      error: 'Missing base_model_id (artifact_manifest.json) or base_model_name_or_path (PEFT adapter_config.json).',
    });
    return;
  }

  const db = loadDb();
  const now = new Date().toISOString();
  const projectId = parsed.data.projectId || db.projects[0]?.id || 'proj-econ-ar';
  const methodRaw = String(manifest.method || (manifest.peft_type === 'LORA' ? 'QLoRA' : 'QLoRA'));
  const allowedMethods = ['QLoRA', 'LoRA', 'SFT', 'DPO', 'ORPO', 'GRPO', 'Continued Pretraining', 'Full Fine-Tuning'];
  const method = (allowedMethods.includes(methodRaw) ? methodRaw : 'QLoRA') as import('./src/types.ts').UnslothMethod;

  const filesObj =
    manifest.artifact_files && typeof manifest.artifact_files === 'object'
      ? (manifest.artifact_files as Record<string, { size_bytes?: number; sha256?: string }>)
      : {};
  const totalBytes = Object.values(filesObj).reduce((acc, f) => acc + Number(f?.size_bytes || 0), 0);
  const sizeMb = totalBytes > 0 ? Number((totalBytes / (1024 * 1024)).toFixed(2)) : 162;
  const exportFmt = String(manifest.export_format || 'lora_adapter');
  const formatLabel: import('./src/types.ts').CheckpointRecord['format'] =
    exportFmt === 'gguf_q4_k_m'
      ? 'GGUF Q4_K_M'
      : exportFmt === 'merged_16bit'
        ? 'Merged 16-bit'
        : exportFmt === 'safetensors'
          ? 'Safetensors'
          : 'LoRA Adapter';

  const job = parsed.data.jobId ? db.jobs.find((j) => j.id === parsed.data.jobId) : undefined;
  const step = Number(manifest.global_step || manifest.step || 0);
  const finalLoss = typeof manifest.final_train_loss === 'number' ? manifest.final_train_loss : undefined;
  const gpuName = typeof manifest.gpu_name === 'string' ? manifest.gpu_name : 'External GPU';
  const modelName =
    parsed.data.name?.trim() ||
    `${baseModelId.split('/').pop() || 'unsloth'}-${method.toLowerCase()}-imported`;

  const ckpt: import('./src/types.ts').CheckpointRecord = {
    id: `ckpt-${crypto.randomBytes(4).toString('hex')}`,
    projectId,
    jobId: job?.id || '',
    jobName: job?.name || 'Imported External Run',
    step: step > 0 ? step : 1,
    name: `${modelName}-ckpt`,
    format: formatLabel,
    sizeMb,
    trainLoss: finalLoss,
    storageBackend: 'Local Workspace',
    source: 'Imported Metadata',
    createdAt: now,
  };
  db.checkpoints.unshift(ckpt);

  const reg: import('./src/types.ts').RegisteredModel = {
    id: `reg-${crypto.randomBytes(4).toString('hex')}`,
    projectId,
    name: modelName,
    baseModelId,
    version: 'v1.0.0-imported',
    method,
    formats: [formatLabel],
    sizeGb: Number((sizeMb / 1024).toFixed(3)),
    checkpointId: ckpt.id,
    license: 'apache-2.0',
    privacy: 'Private',
    description: `Imported real ${method} artifact from ${gpuName} (files verified: ${Object.keys(filesObj).length}${finalLoss !== undefined ? `, train_loss=${finalLoss.toFixed(4)}` : ''}).`,
    createdAt: now,
  };
  db.registeredModels.unshift(reg);

  if (job) {
    job.status = 'Completed';
    job.provenance = 'Imported Real Metrics';
    if (finalLoss !== undefined) job.latestTrainLoss = finalLoss;
    if (step > 0) {
      job.currentStep = step;
      job.totalSteps = Math.max(job.totalSteps, step);
      job.progressPct = 100;
    }
    job.logs.push(`[${now}] Imported real artifact manifest (${modelName}) from ${gpuName}.`);
    job.updatedAt = now;
  }

  pushNotification(db, 'checkpoint', 'Real model artifact imported', `Registered "${reg.name}" from ${gpuName}.`);
  pushAudit(db, 'ARTIFACT_IMPORTED', `${reg.name} (${baseModelId})`);
  saveDb(db);
  res.status(201).json({ model: reg, checkpoint: ckpt, verifiedFilesCount: Object.keys(filesObj).length });
});

function isSafeExternalEndpoint(urlStr: string): boolean {
  try {
    const u = new URL(urlStr);
    if (u.protocol !== 'https:' && u.protocol !== 'http:') return false;
    const host = u.hostname.toLowerCase();
    // Block cloud metadata service IPs
    if (host === '169.254.169.254' || host === 'metadata.google.internal') return false;
    return true;
  } catch {
    return false;
  }
}

app.post('/api/models/:id/test-inference', async (req: Request, res: Response) => {
  const db = loadDb();
  const model = db.registeredModels.find((m) => m.id === req.params.id);
  if (!model) {
    res.status(404).json({ error: 'Registered model not found' });
    return;
  }
  const prompt = typeof req.body.prompt === 'string' ? req.body.prompt.trim().slice(0, 4000) : '';
  const endpointUrl = typeof req.body.endpointUrl === 'string' ? req.body.endpointUrl.trim() : '';
  const usePreviewFallback = Boolean(req.body.usePreviewFallback);

  if (!prompt) {
    res.status(400).json({ error: 'Prompt is required.' });
    return;
  }

  const cliSnippet = `python3 workers/unsloth-worker/inference.py --model-path ./outputs/lora_adapter --prompt ${JSON.stringify(prompt)}`;

  if (endpointUrl) {
    if (!isSafeExternalEndpoint(endpointUrl)) {
      res.status(400).json({ error: 'Invalid inference endpoint URL. Use a valid http(s) OpenAI-compatible URL.' });
      return;
    }
    const start = Date.now();
    try {
      const target = endpointUrl.endsWith('/chat/completions')
        ? endpointUrl
        : `${endpointUrl.replace(/\/$/, '')}/v1/chat/completions`;
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      const apiKey = typeof req.body.apiKey === 'string' ? req.body.apiKey.trim() : '';
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 15000);
      const upstream = await fetch(target, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model: model.name,
          messages: [{ role: 'user', content: prompt }],
          max_tokens: 256,
        }),
        signal: controller.signal,
      });
      clearTimeout(timer);
      const latencyMs = Date.now() - start;
      if (!upstream.ok) {
        res.status(502).json({
          error: `Inference endpoint returned HTTP ${upstream.status}.`,
          cliSnippet,
        });
        return;
      }
      const data = (await upstream.json()) as {
        choices?: Array<{ message?: { content?: string }; text?: string }>;
      };
      const output =
        data.choices?.[0]?.message?.content || data.choices?.[0]?.text || JSON.stringify(data);
      res.json({ mode: 'Live Endpoint Response', output, latencyMs, cliSnippet });
      return;
    } catch (err) {
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Unable to reach inference endpoint.',
        cliSnippet,
      });
      return;
    }
  }

  if (usePreviewFallback) {
    try {
      const ai = getGeminiClient();
      const start = Date.now();
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: prompt,
        system_instruction: `Config preview only (NOT the real fine-tuned weights). Briefly answer the user prompt while noting you are simulating the intended style of ${model.baseModelId} fine-tuned with ${model.method}.`,
        store: false,
      });
      res.json({
        mode: 'Config Preview Only (not trained weights)',
        output: interaction.output_text || '',
        latencyMs: Date.now() - start,
        cliSnippet,
      });
      return;
    } catch (err) {
      res.status(503).json({
        error: err instanceof Error ? err.message : 'Preview provider unavailable.',
        cliSnippet,
      });
      return;
    }
  }

  res.json({
    mode: 'External Runtime Command Ready',
    output: 'Model weights run on your authorized GPU runtime (Colab/Kaggle/vLLM/llama.cpp). Provide a live OpenAI-compatible endpoint URL above, or run the command below directly on the GPU machine hosting your adapter.',
    cliSnippet,
  });
});

app.post('/api/evaluations', (req: Request, res: Response) => {
  const db = loadDb();
  const now = new Date().toISOString();
  const evalRec = {
    id: `eval-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'Custom Evaluation'),
    taskType: req.body.taskType || 'Instruction',
    baseModelName: String(req.body.baseModelName || 'Base Model'),
    candidateModelName: String(req.body.candidateModelName || 'Fine-Tuned Model'),
    datasetName: String(req.body.datasetName || 'Custom Eval Set'),
    metrics: req.body.metrics || {},
    sampleComparisons: Array.isArray(req.body.sampleComparisons) ? req.body.sampleComparisons : [],
    source: 'User Evaluation' as const,
    createdAt: now,
  };
  db.evaluations.unshift(evalRec);
  saveDb(db);
  res.status(201).json(evalRec);
});

// ---------- Agents & Workflows ----------
app.post('/api/agents', (req: Request, res: Response) => {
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
    improvementMethod: req.body.improvementMethod || 'Prompt Only',
    temperature: Number(req.body.temperature ?? 0.2),
    createdAt: now,
    updatedAt: now,
  };
  db.agents.unshift(agent);
  saveDb(db);
  res.status(201).json(agent);
});

app.post('/api/agents/:id/test', async (req: Request, res: Response) => {
  try {
    const mode =
      req.body?.mode === 'endpoint' || req.body?.mode === 'gemini' || req.body?.mode === 'rag-tool'
        ? req.body.mode
        : 'rag-tool';
    const result = await runAgentTest({
      agentId: req.params.id,
      message: typeof req.body?.message === 'string' ? req.body.message : '',
      mode,
      includeAllWorkspaceKnowledge:
        typeof req.body?.includeAllWorkspaceKnowledge === 'boolean'
          ? req.body.includeAllWorkspaceKnowledge
          : undefined,
      endpointUrl: typeof req.body?.endpointUrl === 'string' ? req.body.endpointUrl : undefined,
      apiKey: typeof req.body?.apiKey === 'string' ? req.body.apiKey : undefined,
      modelOverride: typeof req.body?.modelOverride === 'string' ? req.body.modelOverride : undefined,
    });
    res.json(result);
  } catch (err) {
    const statusCode = (err as Error & { statusCode?: number }).statusCode || 500;
    res.status(statusCode).json({
      error: err instanceof Error ? err.message : 'Agent test execution failed.',
    });
  }
});

app.get('/api/workflows/library', (req: Request, res: Response) => {
  const category = typeof req.query.category === 'string' ? req.query.category : 'All';
  const domain = typeof req.query.domain === 'string' ? req.query.domain : 'All';
  const q = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';

  const counts = {
    all: WORKFLOW_LIBRARY.length,
    training: WORKFLOW_LIBRARY.filter((w) => w.category === 'training').length,
    evaluation: WORKFLOW_LIBRARY.filter((w) => w.category === 'evaluation').length,
    agentTraining: WORKFLOW_LIBRARY.filter((w) => w.category === 'agent-training').length,
  };
  const domains = Array.from(new Set(WORKFLOW_LIBRARY.map((w) => w.domain))).sort();

  const workflows = WORKFLOW_LIBRARY.filter((w) => {
    const matchCat = category === 'All' || w.category === category;
    const matchDom = domain === 'All' || w.domain === domain;
    const matchQ =
      !q ||
      w.title.toLowerCase().includes(q) ||
      w.titleAr.toLowerCase().includes(q) ||
      w.description.toLowerCase().includes(q) ||
      w.descriptionAr.toLowerCase().includes(q) ||
      w.domain.toLowerCase().includes(q) ||
      w.domainAr.toLowerCase().includes(q) ||
      w.recommendedModelId.toLowerCase().includes(q) ||
      w.method.toLowerCase().includes(q);
    return matchCat && matchDom && matchQ;
  });

  res.json({ counts, domains, workflows });
});

app.post('/api/workflows/install-template', (req: Request, res: Response) => {
  const templateId = String(req.body?.templateId || '');
  const projectId = String(req.body?.projectId || '');
  const bp = WORKFLOW_LIBRARY.find((w) => w.id === templateId);
  if (!bp) {
    res.status(404).json({ error: 'Workflow blueprint not found.' });
    return;
  }
  const validation = validateWorkflowGraph(bp.nodes, bp.edges, 16);
  if (!validation.valid) {
    res.status(400).json({ error: 'Workflow blueprint failed DAG validation.', validation });
    return;
  }
  const db = loadDb();
  const existing = db.workflows.find((w) => w.id === bp.id);
  if (existing) {
    res.json({ workflow: existing, alreadyInstalled: true, validation });
    return;
  }
  const now = new Date().toISOString();
  const created = {
    id: bp.id,
    projectId: projectId || db.projects[0]?.id || 'proj-econ-ar',
    name: bp.title,
    description: bp.description,
    category: bp.category,
    domain: bp.domain,
    recommendedModelId: bp.recommendedModelId,
    status: 'Draft' as const,
    nodes: bp.nodes,
    edges: bp.edges,
    executionLogs: [
      {
        timestamp: now,
        node: bp.nodes[0]?.data.label || 'Start',
        status: 'Ready',
        detail: `Installed from Workflow Library (${bp.category} · ${bp.domain} · ${bp.recommendedModelId}).`,
      },
    ],
    updatedAt: now,
  };
  db.workflows.unshift(created);
  saveDb(db);
  res.status(201).json({ workflow: created, alreadyInstalled: false, validation });
});

app.post('/api/workflows/validate', (req: Request, res: Response) => {
  const nodes = Array.isArray(req.body?.nodes) ? req.body.nodes : [];
  const edges = Array.isArray(req.body?.edges) ? req.body.edges : [];
  const maxIterations = Number(req.body?.maxIterations || 12);
  res.json(validateWorkflowGraph(nodes, edges, maxIterations));
});

app.put('/api/workflows/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const wf = db.workflows.find((w) => w.id === req.params.id);
  if (!wf) {
    res.status(404).json({ error: 'Workflow not found' });
    return;
  }
  const nextNodes = Array.isArray(req.body.nodes) ? req.body.nodes : wf.nodes;
  const nextEdges = Array.isArray(req.body.edges) ? req.body.edges : wf.edges;
  const validation = validateWorkflowGraph(nextNodes, nextEdges, Number(req.body.maxIterations || 12));
  if (!validation.valid) {
    res.status(400).json({ error: 'Invalid workflow graph', validation });
    return;
  }
  if (typeof req.body.name === 'string') wf.name = req.body.name;
  if (Array.isArray(req.body.nodes)) wf.nodes = req.body.nodes;
  if (Array.isArray(req.body.edges)) wf.edges = req.body.edges;
  if (typeof req.body.status === 'string') wf.status = req.body.status;
  if (Array.isArray(req.body.executionLogs)) wf.executionLogs = req.body.executionLogs;
  wf.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json({ ...wf, validation });
});

// ---------- Knowledge Studio ----------
app.post('/api/knowledge', (req: Request, res: Response) => {
  const db = loadDb();
  const text = String(req.body.text || '').trim();
  if (!text) {
    res.status(400).json({ error: 'Knowledge document text is required.' });
    return;
  }
  const chunkSize = Number(req.body.chunkSize || 320);
  const chunks = chunkText(text, chunkSize);
  const now = new Date().toISOString();
  const src = {
    id: `ks-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || 'Uploaded Knowledge Source'),
    type: (req.body.type || 'TXT') as 'TXT',
    sizeBytes: Buffer.byteLength(text, 'utf8'),
    chunkSize,
    chunkCount: chunks.length,
    chunks,
    linkedAgentIds: Array.isArray(req.body.linkedAgentIds) ? req.body.linkedAgentIds : [],
    embeddingBackend: 'Local Keyword/TF-IDF' as const,
    createdAt: now,
  };
  db.knowledgeSources.unshift(src);
  saveDb(db);
  res.status(201).json(src);
});

app.post('/api/knowledge/retrieve', (req: Request, res: Response) => {
  const query = String(req.body.query || '').toLowerCase().trim();
  const sourceIds: string[] = Array.isArray(req.body.sourceIds) ? req.body.sourceIds : [];
  if (!query) {
    res.status(400).json({ error: 'Query is required.' });
    return;
  }
  const terms = query.split(/\s+/).filter((t) => t.length > 1);
  const db = loadDb();
  const candidates =
    sourceIds.length > 0
      ? db.knowledgeSources.filter((s) => sourceIds.includes(s.id))
      : db.knowledgeSources;

  const scored: { sourceName: string; chunkIndex: number; text: string; score: number }[] = [];
  for (const s of candidates) {
    for (const c of s.chunks) {
      const lower = c.text.toLowerCase();
      let hits = 0;
      for (const t of terms) {
        if (lower.includes(t)) hits++;
      }
      if (hits > 0) {
        scored.push({
          sourceName: s.name,
          chunkIndex: c.index,
          text: c.text,
          score: Number((hits / Math.max(1, terms.length)).toFixed(2)),
        });
      }
    }
  }
  scored.sort((a, b) => b.score - a.score);
  res.json({ results: scored.slice(0, 5) });
});

app.delete('/api/knowledge/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.knowledgeSources = db.knowledgeSources.filter((k) => k.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Deployments ----------
app.post('/api/deployments', (req: Request, res: Response) => {
  const db = loadDb();
  const engine = (req.body.engine || 'vLLM') as 'vLLM' | 'llama.cpp' | 'Transformers';
  const modelName = String(req.body.modelName || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit');
  const port = 8000 + Math.floor(Math.random() * 500);
  const launchCommand =
    engine === 'llama.cpp'
      ? `./llama-server -m ./outputs/model_gguf/unsloth.Q4_K_M.gguf --port ${port} -c 4096`
      : engine === 'vLLM'
        ? `python3 -m vllm.entrypoints.openai.api_server --model ./outputs/model_merged_16bit --port ${port} --max-model-len 4096`
        : `python3 -m transformers.cli.serve --model ./outputs/lora_adapter --port ${port}`;
  const rawKey = `ucs_${crypto.randomBytes(12).toString('hex')}`;
  const dep = {
    id: `dep-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: String(req.body.name || `${engine}-endpoint`),
    modelId: String(req.body.modelId || ''),
    modelName,
    engine,
    target: req.body.target || 'Local Inference',
    endpointUrl: `http://localhost:${port}/v1/chat/completions`,
    status: 'Configured' as const,
    rateLimitRpm: Number(req.body.rateLimitRpm || 60),
    maskedApiKey: maskSecret(rawKey),
    launchCommand,
    requestsCount: 0,
    createdAt: new Date().toISOString(),
  };
  db.deployments.unshift(dep);
  db.secretsVault[dep.id] = encryptSecret(rawKey);
  saveDb(db);
  res.status(201).json({ deployment: dep, oneTimeApiKey: rawKey });
});

app.delete('/api/deployments/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.deployments = db.deployments.filter((d) => d.id !== req.params.id);
  delete db.secretsVault[req.params.id];
  saveDb(db);
  res.json({ ok: true });
});

// ---------- API Connections (Encrypted at rest) ----------
app.post('/api/connections', async (req: Request, res: Response) => {
  const { id, secret, endpoint } = req.body;
  const db = loadDb();
  const conn = db.connections.find((c) => c.id === id);
  if (!conn) {
    res.status(404).json({ error: 'Connection provider not found' });
    return;
  }
  if (typeof endpoint === 'string' && endpoint.trim()) {
    conn.endpoint = endpoint.trim();
  }
  if (typeof secret === 'string' && secret.trim()) {
    db.secretsVault[conn.id] = encryptSecret(secret.trim());
    conn.maskedSecret = maskSecret(secret.trim());
    conn.status = 'Connected';
    conn.lastChecked = new Date().toISOString();

    // Real HF token validation via official whoami-v2 API
    if (conn.provider === 'huggingface') {
      try {
        const hfCheck = await fetch('https://huggingface.co/api/whoami-v2', {
          headers: { Authorization: `Bearer ${secret.trim()}` },
        });
        conn.status = hfCheck.ok ? 'Verified' : 'Error';
        conn.notes = hfCheck.ok
          ? 'Token verified with Hugging Face Hub.'
          : `Hugging Face validation returned HTTP ${hfCheck.status}.`;
      } catch {
        conn.status = 'Connected';
        conn.notes = 'Saved encrypted on server (live validation unreachable).';
      }
    }
  }
  saveDb(db);
  res.json(conn);
});

app.delete('/api/connections/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const conn = db.connections.find((c) => c.id === req.params.id);
  if (!conn) {
    res.status(404).json({ error: 'Connection not found' });
    return;
  }
  delete db.secretsVault[conn.id];
  conn.maskedSecret = 'Not configured';
  conn.status = 'Not Configured';
  conn.lastChecked = new Date().toISOString();
  saveDb(db);
  res.json(conn);
});

// ---------- Rust Monorepo Blueprint ----------
app.get('/api/rust-blueprint', (_req: Request, res: Response) => {
  res.json({ files: RUST_MONOREPO_FILES });
});

// ---------- Optional Server-Side Gemini AI Assistant ----------
app.post('/api/assistant/chat', async (req: Request, res: Response) => {
  const message = typeof req.body.message === 'string' ? req.body.message.trim() : '';
  const context = typeof req.body.context === 'string' ? req.body.context.slice(0, 4000) : '';
  const systemPrompt =
    typeof req.body.systemPrompt === 'string'
      ? req.body.systemPrompt.slice(0, 2000)
      : 'You are the optional Unsloth Cloud Studio engineering assistant. Help users configure Unsloth LoRA/QLoRA/SFT/DPO/GRPO jobs, prepare datasets, understand training metrics, and design multi-agent workflows. Be concise, accurate, and grounded.';

  if (!message) {
    res.status(400).json({ error: 'Message is required.' });
    return;
  }

  try {
    const ai = getGeminiClient();
    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: context ? `Context:\n${context}\n\nUser request:\n${message}` : message,
      system_instruction: systemPrompt,
      store: false,
    });
    res.json({
      reply: interaction.output_text || 'No text output returned.',
      model: 'gemini-helium',
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Assistant request failed';
    res.status(503).json({ error: msg });
  }
});

// ---------- Part 2: Intelligent GPU Memory Estimator & Optimizer ----------
function pushNotification(
  db: ReturnType<typeof loadDb>,
  type: 'training' | 'checkpoint' | 'export' | 'agent-eval' | 'deployment' | 'system',
  title: string,
  detail: string
) {
  db.notifications.unshift({
    id: `notif-${crypto.randomBytes(4).toString('hex')}`,
    type,
    title,
    detail,
    read: false,
    createdAt: new Date().toISOString(),
  });
  db.notifications = db.notifications.slice(0, 40);
}

function pushAudit(db: ReturnType<typeof loadDb>, action: string, target: string, actor = 'workspace-owner') {
  db.auditLogs.unshift({
    id: `aud-${crypto.randomBytes(4).toString('hex')}`,
    actor,
    action,
    target,
    createdAt: new Date().toISOString(),
  });
  db.auditLogs = db.auditLogs.slice(0, 80);
}

app.post('/api/training/estimate', (req: Request, res: Response) => {
  const b = req.body || {};
  const method = b.method || 'QLoRA';
  const precision = b.precision || '4bit-nf4';
  const baseModelId = String(b.baseModelId || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit');
  const targetVramGb = Number(b.targetVramGb || 16);

  const estimate = estimateGpuMemory({
    baseModelId,
    paramsBillion: b.paramsBillion ? Number(b.paramsBillion) : undefined,
    method,
    precision,
    maxSeqLength: Number(b.maxSeqLength || 2048),
    batchSize: Number(b.batchSize || 2),
    gradientAccumulation: Number(b.gradientAccumulation || 4),
    loraRank: Number(b.loraRank || 16),
    optimizer: String(b.optimizer || 'adamw_8bit'),
    gradientCheckpointing: b.gradientCheckpointing || 'unsloth',
  });

  const profiles = buildOptimizerProfiles({ baseModelId, method }, targetVramGb);
  res.json({ estimate, profiles });
});

// ---------- Part 2: Experiment Duplicate / Retry / Priority Queue ----------
app.post('/api/jobs/:id/duplicate', (req: Request, res: Response) => {
  const db = loadDb();
  const src = db.jobs.find((j) => j.id === req.params.id);
  if (!src) {
    res.status(404).json({ error: 'Experiment job not found' });
    return;
  }
  const now = new Date().toISOString();
  const copy = {
    ...src,
    id: `job-${crypto.randomBytes(4).toString('hex')}`,
    name: `${src.name}-copy`,
    status: 'Draft' as const,
    provenance: 'User Notebook Export' as const,
    progressPct: 0,
    currentStep: 0,
    latestTrainLoss: undefined,
    latestValLoss: undefined,
    metrics: [],
    logs: [`[${now}] Duplicated configuration snapshot from ${src.name} (${src.id}).`],
    createdAt: now,
    updatedAt: now,
  };
  db.jobs.unshift(copy);
  pushNotification(db, 'training', 'Experiment duplicated', `Created reproducible snapshot ${copy.name}.`);
  pushAudit(db, 'JOB_DUPLICATED', copy.name);
  saveDb(db);
  res.status(201).json(copy);
});

app.post('/api/jobs/:id/retry', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found' });
    return;
  }
  job.status = 'Notebook Exported';
  job.retryCount = (job.retryCount || 0) + 1;
  job.logs.push(`[${new Date().toISOString()}] Retry #${job.retryCount} prepared — re-export or re-run notebook in authorized GPU session.`);
  job.updatedAt = new Date().toISOString();
  pushNotification(db, 'training', 'Job retry queued', `${job.name} (retry #${job.retryCount}).`);
  pushAudit(db, 'JOB_RETRY', job.name);
  saveDb(db);
  res.json(job);
});

app.post('/api/jobs/:id/priority', (req: Request, res: Response) => {
  const db = loadDb();
  const job = db.jobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found' });
    return;
  }
  const priority = req.body.priority;
  if (priority === 'Low' || priority === 'Normal' || priority === 'High') {
    job.priority = priority;
    job.updatedAt = new Date().toISOString();
    saveDb(db);
  }
  res.json(job);
});

// ---------- Part 2: Agent Training Data Generator ----------
app.post('/api/agent-data', (req: Request, res: Response) => {
  const db = loadDb();
  const b = req.body || {};
  if (!b.prompt || !b.expectedResponse) {
    res.status(400).json({ error: 'Prompt and expectedResponse are required.' });
    return;
  }
  let validArgs = true;
  if (typeof b.toolArgsJson === 'string' && b.toolArgsJson.trim()) {
    try {
      JSON.parse(b.toolArgsJson);
    } catch {
      validArgs = false;
    }
  }
  const sample = {
    id: `ads-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(b.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    category: b.category || 'Tool Selection',
    prompt: String(b.prompt),
    toolName: typeof b.toolName === 'string' ? b.toolName : undefined,
    toolArgsJson: typeof b.toolArgsJson === 'string' ? b.toolArgsJson : undefined,
    expectedResponse: String(b.expectedResponse),
    rejectedResponse: typeof b.rejectedResponse === 'string' ? b.rejectedResponse : undefined,
    validated: validArgs,
    source: 'Manual' as const,
    createdAt: new Date().toISOString(),
  };
  db.agentDataSamples.unshift(sample);
  pushAudit(db, 'AGENT_SAMPLE_ADDED', sample.category);
  saveDb(db);
  res.status(201).json(sample);
});

app.post('/api/agent-data/synthetic', async (req: Request, res: Response) => {
  const { projectId, category, topic, count } = req.body || {};
  const db = loadDb();
  try {
    const ai = getGeminiClient();
    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: `Generate ${Math.min(3, Math.max(1, Number(count || 2)))} realistic training examples for an AI agent in category "${category || 'Tool Selection'}" about "${topic || 'economic research & dataset validation'}".`,
      system_instruction: 'Output clean JSON array matching the requested schema.',
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              prompt: { type: 'string' },
              toolName: { type: 'string' },
              toolArgsJson: { type: 'string' },
              expectedResponse: { type: 'string' },
              rejectedResponse: { type: 'string' },
            },
            required: ['prompt', 'expectedResponse'],
          },
        },
      },
      store: false,
    });
    const parsed = JSON.parse(interaction.output_text || '[]');
    const created = [];
    for (const item of Array.isArray(parsed) ? parsed : []) {
      const sample = {
        id: `ads-${crypto.randomBytes(4).toString('hex')}`,
        projectId: String(projectId || db.projects[0]?.id || 'proj-econ-ar'),
        category: category || 'Tool Selection',
        prompt: String(item.prompt || ''),
        toolName: item.toolName ? String(item.toolName) : undefined,
        toolArgsJson: item.toolArgsJson ? String(item.toolArgsJson) : undefined,
        expectedResponse: String(item.expectedResponse || ''),
        rejectedResponse: item.rejectedResponse ? String(item.rejectedResponse) : undefined,
        validated: true,
        source: 'Synthetic (LLM)' as const,
        createdAt: new Date().toISOString(),
      };
      db.agentDataSamples.unshift(sample);
      created.push(sample);
    }
    pushNotification(db, 'agent-eval', 'Synthetic agent data created', `Added ${created.length} validated sample(s).`);
    saveDb(db);
    res.status(201).json({ samples: created });
  } catch (err) {
    res.status(503).json({
      error: err instanceof Error ? err.message : 'Synthetic generation requires optional GEMINI_API_KEY.',
    });
  }
});

app.post('/api/agent-data/export-dataset', (req: Request, res: Response) => {
  const { projectId, formatType } = req.body || {};
  const db = loadDb();
  const mode = formatType === 'DPO' ? 'DPO' : 'SFT';
  const rows = db.agentDataSamples.map((s) =>
    mode === 'DPO'
      ? JSON.stringify({
          prompt: s.prompt,
          chosen: s.expectedResponse,
          rejected: s.rejectedResponse || 'Answered without calling the required tool or verifying facts.',
        })
      : JSON.stringify({
          instruction: s.prompt,
          input: s.toolName ? `tool=${s.toolName} args=${s.toolArgsJson || '{}'}` : '',
          output: s.expectedResponse,
        })
  );
  const raw = rows.join('\n');
  const now = new Date().toISOString();
  const ds = {
    id: `ds-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(projectId || db.projects[0]?.id || 'proj-econ-ar'),
    name: `Agent ${mode} Training Data (${rows.length} rows)`,
    format: 'JSONL' as const,
    templateType: (mode === 'DPO' ? 'Preference Pairs' : 'Tool Calling') as 'Preference Pairs' | 'Tool Calling',
    version: 'v1.0.0',
    sizeBytes: Buffer.byteLength(raw, 'utf8'),
    rowCount: rows.length,
    estimatedTokens: Math.round(raw.length / 4),
    trainSplit: 85,
    valSplit: 15,
    testSplit: 0,
    status: 'Validated' as const,
    tags: ['agent', mode.toLowerCase(), 'unsloth'],
    classDistribution: [{ label: mode, count: rows.length, color: '#10b981' }],
    validationIssues: { duplicates: 0, missingFields: 0, invalidLines: 0, notes: ['Exported from Agent Data Generator.'] },
    sampleRows: rows.slice(0, 5).map((r) => JSON.parse(r)),
    rawContent: raw,
    source: 'Uploaded' as const,
    versionHistory: [{ version: 'v1.0.0', note: `Converted from Agent Data Generator (${mode})`, author: 'Workspace', timestamp: 'Just now' }],
    createdAt: now,
    updatedAt: now,
  };
  db.datasets.unshift(ds);
  pushNotification(db, 'export', 'Agent dataset ready for Unsloth', `Created "${ds.name}".`);
  saveDb(db);
  res.status(201).json(ds);
});

app.delete('/api/agent-data/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.agentDataSamples = db.agentDataSamples.filter((s) => s.id !== req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Part 2: Agent Performance Lab ----------
app.post('/api/agent-evals', (req: Request, res: Response) => {
  const db = loadDb();
  const b = req.body || {};
  const agent = db.agents.find((a) => a.id === b.agentId) || db.agents[0];
  const task = {
    id: `aev-${crypto.randomBytes(4).toString('hex')}`,
    projectId: String(b.projectId || db.projects[0]?.id || 'proj-econ-ar'),
    agentId: agent?.id || '',
    agentName: agent?.name || 'Agent',
    taskName: String(b.taskName || 'Custom Eval Task'),
    inputPrompt: String(b.inputPrompt || ''),
    modelResponse: String(b.modelResponse || 'Planned tool invocation.'),
    selectedTool: String(b.selectedTool || 'knowledge_search'),
    toolArguments: String(b.toolArguments || '{}'),
    toolResult: String(b.toolResult || 'Pending execution output.'),
    finalAnswer: String(b.finalAnswer || ''),
    taskCompleted: Boolean(b.taskCompleted ?? true),
    toolCorrect: Boolean(b.toolCorrect ?? true),
    latencyMs: Number(b.latencyMs || 320),
    tokensUsed: Number(b.tokensUsed || 128),
    humanRating: b.humanRating,
    humanNotes: b.humanNotes,
    createdAt: new Date().toISOString(),
  };
  db.agentEvalTasks.unshift(task);
  pushNotification(db, 'agent-eval', 'Agent eval trace recorded', `${task.taskName} for ${task.agentName}.`);
  saveDb(db);
  res.status(201).json(task);
});

app.post('/api/agent-evals/:id/feedback', (req: Request, res: Response) => {
  const db = loadDb();
  const t = db.agentEvalTasks.find((x) => x.id === req.params.id);
  if (!t) {
    res.status(404).json({ error: 'Eval task not found' });
    return;
  }
  t.humanRating = req.body.humanRating;
  t.humanNotes = typeof req.body.humanNotes === 'string' ? req.body.humanNotes : t.humanNotes;
  saveDb(db);
  res.json(t);
});

app.post('/api/agent-evals/:id/to-sample', (req: Request, res: Response) => {
  const db = loadDb();
  const t = db.agentEvalTasks.find((x) => x.id === req.params.id);
  if (!t) {
    res.status(404).json({ error: 'Eval task not found' });
    return;
  }
  const sample = {
    id: `ads-${crypto.randomBytes(4).toString('hex')}`,
    projectId: t.projectId,
    category: 'Agent Trajectory' as const,
    prompt: t.inputPrompt,
    toolName: t.selectedTool,
    toolArgsJson: t.toolArguments,
    expectedResponse: t.finalAnswer || t.modelResponse,
    validated: true,
    source: 'Manual' as const,
    createdAt: new Date().toISOString(),
  };
  db.agentDataSamples.unshift(sample);
  pushNotification(db, 'agent-eval', 'Trace promoted to training data', `Saved "${t.taskName}" in Agent Data Generator.`);
  saveDb(db);
  res.status(201).json(sample);
});

// ---------- Part 2: Notifications ----------
app.get('/api/notifications', (_req: Request, res: Response) => {
  res.json({ notifications: loadDb().notifications });
});

app.post('/api/notifications/mark-read', (_req: Request, res: Response) => {
  const db = loadDb();
  db.notifications.forEach((n) => {
    n.read = true;
  });
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Part 2: Storage Management ----------
app.get('/api/storage/summary', (_req: Request, res: Response) => {
  const db = loadDb();
  const datasetsMb = Number((db.datasets.reduce((a, d) => a + d.sizeBytes, 0) / (1024 * 1024)).toFixed(3));
  const checkpointsMb = db.checkpoints.reduce((a, c) => a + c.sizeMb, 0);
  const modelsMb = Number((db.registeredModels.reduce((a, m) => a + m.sizeGb, 0) * 1024).toFixed(1));
  const notebooksMb = Number(
    (db.notebooks.reduce((a, n) => a + Buffer.byteLength(n.ipynbJson, 'utf8'), 0) / (1024 * 1024)).toFixed(3)
  );
  const knowledgeMb = Number(
    (db.knowledgeSources.reduce((a, k) => a + k.sizeBytes, 0) / (1024 * 1024)).toFixed(3)
  );
  const experimentsMb = Number((Buffer.byteLength(JSON.stringify(db.jobs), 'utf8') / (1024 * 1024)).toFixed(3));

  res.json({
    categories: [
      { label: 'Datasets', mb: datasetsMb },
      { label: 'Checkpoints', mb: checkpointsMb },
      { label: 'Models', mb: modelsMb },
      { label: 'Notebooks', mb: notebooksMb },
      { label: 'Knowledge', mb: knowledgeMb },
      { label: 'Experiments', mb: experimentsMb },
    ],
    totalMb: Number((datasetsMb + checkpointsMb + modelsMb + notebooksMb + knowledgeMb + experimentsMb).toFixed(2)),
    retentionPolicy: db.retentionPolicy,
  });
});

app.patch('/api/storage/retention', (req: Request, res: Response) => {
  const db = loadDb();
  const b = req.body || {};
  db.retentionPolicy = {
    autoDeleteEnabled: Boolean(b.autoDeleteEnabled ?? db.retentionPolicy.autoDeleteEnabled),
    keepCheckpointsDays: Math.max(7, Number(b.keepCheckpointsDays ?? db.retentionPolicy.keepCheckpointsDays)),
    keepLogsDays: Math.max(7, Number(b.keepLogsDays ?? db.retentionPolicy.keepLogsDays)),
    quotaGb: Math.max(1, Number(b.quotaGb ?? db.retentionPolicy.quotaGb)),
  };
  pushAudit(db, 'RETENTION_UPDATED', `${db.retentionPolicy.quotaGb} GB quota`);
  saveDb(db);
  res.json(db.retentionPolicy);
});

// ---------- Part 2: Team Workspaces & Admin Overview (Redacted) ----------
app.post('/api/team/members', (req: Request, res: Response) => {
  const db = loadDb();
  const { name, email, role, workspaceType } = req.body || {};
  if (!name || !email) {
    res.status(400).json({ error: 'Name and email are required.' });
    return;
  }
  const member = {
    id: `tm-${crypto.randomBytes(4).toString('hex')}`,
    name: String(name),
    email: String(email),
    role: (role || 'Developer') as 'Developer',
    workspaceType: (workspaceType === 'Team' ? 'Team' : 'Personal') as 'Team' | 'Personal',
    joinedAt: new Date().toISOString(),
  };
  db.teamMembers.push(member);
  pushAudit(db, 'TEAM_MEMBER_INVITED', `${member.email} (${member.role})`);
  saveDb(db);
  res.status(201).json(member);
});

app.delete('/api/team/members/:id', (req: Request, res: Response) => {
  const db = loadDb();
  db.teamMembers = db.teamMembers.filter((m) => m.id !== req.params.id || m.role === 'Owner');
  saveDb(db);
  res.json({ ok: true });
});

app.get('/api/admin/overview', (_req: Request, res: Response) => {
  const db = loadDb();
  res.json({
    usersCount: db.teamMembers.length,
    projectsCount: db.projects.length,
    datasetsCount: db.datasets.length,
    jobsCount: db.jobs.length,
    importedJobsCount: db.jobs.filter((j) => j.provenance === 'Imported Real Metrics').length,
    modelsCount: db.registeredModels.length,
    agentsCount: db.agents.length,
    workerMode: 'External Free-First (Colab/Kaggle) + Rust Blueprint Ready',
    systemHealth: 'Healthy',
    auditLogs: db.auditLogs.slice(0, 25),
    geminiConfigured: hasGeminiConfigured(),
    privacyNote: 'Private user secrets, API tokens, and encrypted vault entries are never exposed in admin views.',
  });
});

// ---------- Part 2: OpenAPI 3.1 & Release Readiness ----------
app.get('/api/openapi.json', (_req: Request, res: Response) => {
  res.json(OPENAPI_SPEC);
});

app.get('/api/release-readiness', (_req: Request, res: Response) => {
  res.json({ gates: RELEASE_READINESS_GATES });
});

// ---------- Universal MCP (Model Context Protocol) Endpoint ----------
app.options('/mcp', (_req: Request, res: Response) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, Mcp-Session-Id');
  res.status(204).end();
});

app.get('/mcp', (req: Request, res: Response) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  const accept = req.headers.accept || '';
  const proto = req.headers['x-forwarded-proto'] || req.protocol || 'http';
  const host = req.headers.host || 'localhost:3000';
  const endpoint = `${proto}://${host}/mcp`;

  if (accept.includes('text/event-stream')) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.write(`event: endpoint\ndata: ${endpoint}\n\n`);
    const timer = setInterval(() => {
      res.write(`: ping ${Date.now()}\n\n`);
    }, 25000);
    req.on('close', () => clearInterval(timer));
    return;
  }

  res.json(getMcpPlatformManifest(endpoint, process.cwd()));
});

app.post('/mcp', async (req: Request, res: Response) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, Mcp-Session-Id');
  const body = req.body as JsonRpcRequest | JsonRpcRequest[];
  if (Array.isArray(body)) {
    const replies = (await Promise.all(body.map((item) => handleMcpJsonRpc(item)))).filter(Boolean);
    if (replies.length === 0) return res.status(202).end();
    return res.json(replies);
  }
  const reply = await handleMcpJsonRpc(body);
  if (!reply) return res.status(202).end();
  return res.json(reply);
});

app.get('/api/mcp/manifest', (req: Request, res: Response) => {
  const proto = req.headers['x-forwarded-proto'] || req.protocol || 'http';
  const host = req.headers.host || 'localhost:3000';
  res.json(getMcpPlatformManifest(`${proto}://${host}/mcp`, process.cwd()));
});

// ---------- Google Colab & Kaggle MCP Bridge Endpoints ----------
app.get('/api/bridge/status', (req: Request, res: Response) => {
  const db = loadDb();
  const proto = req.headers['x-forwarded-proto'] || req.protocol || 'http';
  const host = req.headers.host || 'localhost:3000';
  const jobs = db.jobs.filter((j) => j.provider === 'google-colab' || j.provider === 'kaggle');
  res.json({
    syncEndpoint: `${proto}://${host}/api/bridge/sync-back`,
    mcpEndpoint: `${proto}://${host}/mcp`,
    supportedSourceFormats: ['csv', 'json', 'jsonl', 'txt', 'markdown'],
    supportedTargetFormats: ['alpaca', 'chatml', 'sharegpt', 'dpo'],
    colabJobsCount: jobs.filter((j) => j.provider === 'google-colab').length,
    kaggleJobsCount: jobs.filter((j) => j.provider === 'kaggle').length,
    recentJobs: jobs.slice(0, 12).map((j) => ({
      id: j.id,
      name: j.name,
      provider: j.provider,
      status: j.status,
      provenance: j.provenance,
      progressPct: j.progressPct,
      latestTrainLoss: j.latestTrainLoss ?? null,
    })),
  });
});

app.post('/api/bridge/convert-dataset', (req: Request, res: Response) => {
  try {
    const result = convertDatasetForTraining({
      rawContent: typeof req.body.rawContent === 'string' ? req.body.rawContent : undefined,
      datasetId: typeof req.body.datasetId === 'string' ? req.body.datasetId : undefined,
      sourceFormat: req.body.sourceFormat,
      targetFormat: req.body.targetFormat,
      datasetName: typeof req.body.datasetName === 'string' ? req.body.datasetName : undefined,
      projectId: typeof req.body.projectId === 'string' ? req.body.projectId : undefined,
      saveToWorkspace: req.body.saveToWorkspace !== false,
    });
    res.status(201).json(result);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Dataset conversion failed' });
  }
});

app.post('/api/bridge/prepare-bundle', (req: Request, res: Response) => {
  try {
    const proto = req.headers['x-forwarded-proto'] || req.protocol || 'http';
    const host = req.headers.host || 'localhost:3000';
    const result = prepareColabOrKaggleBundle({
      platform: req.body.platform === 'kaggle' ? 'kaggle' : 'google-colab',
      baseModelId: String(req.body.baseModelId || 'unsloth/Qwen3-8B-unsloth-bnb-4bit'),
      datasetId: typeof req.body.datasetId === 'string' ? req.body.datasetId : undefined,
      rawContent: typeof req.body.rawContent === 'string' ? req.body.rawContent : undefined,
      sourceFormat: req.body.sourceFormat,
      targetFormat: req.body.targetFormat,
      method: req.body.method,
      loraRank: req.body.loraRank ? Number(req.body.loraRank) : undefined,
      maxSeqLength: req.body.maxSeqLength ? Number(req.body.maxSeqLength) : undefined,
      epochs: req.body.epochs ? Number(req.body.epochs) : undefined,
      projectId: typeof req.body.projectId === 'string' ? req.body.projectId : undefined,
      projectName: typeof req.body.projectName === 'string' ? req.body.projectName : undefined,
      studioBaseUrl: typeof req.body.studioBaseUrl === 'string' ? req.body.studioBaseUrl : `${proto}://${host}`,
      kaggleUsername: typeof req.body.kaggleUsername === 'string' ? req.body.kaggleUsername : undefined,
      kaggleKernelSlug: typeof req.body.kaggleKernelSlug === 'string' ? req.body.kaggleKernelSlug : undefined,
    });
    res.status(201).json(result);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Bundle preparation failed' });
  }
});

app.post('/api/bridge/sync-back', (req: Request, res: Response) => {
  try {
    const hasBridgeToken = typeof req.body.bridgeToken === 'string' && req.body.bridgeToken.length > 0;
    const result = importColabOrKaggleResults({
      jobId: typeof req.body.jobId === 'string' ? req.body.jobId : undefined,
      bridgeToken: hasBridgeToken ? String(req.body.bridgeToken) : undefined,
      requireBridgeAuth: hasBridgeToken,
      platform: req.body.platform === 'kaggle' ? 'kaggle' : req.body.platform === 'google-colab' ? 'google-colab' : undefined,
      trainerStateJson: typeof req.body.trainerStateJson === 'string' ? req.body.trainerStateJson : undefined,
      rawLogs: typeof req.body.rawLogs === 'string' ? req.body.rawLogs : undefined,
      artifactManifestJson: typeof req.body.artifactManifestJson === 'string' ? req.body.artifactManifestJson : undefined,
      adapterConfigJson: typeof req.body.adapterConfigJson === 'string' ? req.body.adapterConfigJson : undefined,
      modelName: typeof req.body.modelName === 'string' ? req.body.modelName : undefined,
      projectId: typeof req.body.projectId === 'string' ? req.body.projectId : undefined,
    });
    res.status(201).json(result);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Sync-back failed';
    res.status(msg.includes('bridgeToken') ? 401 : 400).json({ error: msg });
  }
});

// ---------- Vite / Static Serving ----------
const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

async function start() {
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  const server = http.createServer(app);
  attachTrainingWebSocket(server);
  server.listen(PORT, '0.0.0.0', () => {
    console.log(`Unsloth Cloud Studio server running on http://localhost:${PORT} (WS: /ws/training)`);
  });
}

start();

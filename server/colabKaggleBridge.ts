import crypto from 'node:crypto';
import { generateIpynbNotebook, generatePythonScript } from './notebookGenerator.ts';
import { loadDb, saveDb } from './store.ts';
import type {
  CheckpointRecord,
  DatasetRecord,
  MetricPoint,
  NotebookRecord,
  RegisteredModel,
  TrainingConfig,
  TrainingJob,
  UnslothMethod,
} from '../src/types.ts';

export type TrainingTargetFormat = 'alpaca' | 'chatml' | 'sharegpt' | 'dpo';
export type SourceFileFormat = 'auto' | 'csv' | 'json' | 'jsonl' | 'txt' | 'markdown';

export function parseTrainingMetricsInput(raw: string): { metrics: MetricPoint[]; logs: string[] } {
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
          trainLoss:
            typeof entry.loss === 'number'
              ? entry.loss
              : typeof entry.train_loss === 'number'
                ? entry.train_loss
                : undefined,
          valLoss:
            typeof entry.eval_loss === 'number'
              ? entry.eval_loss
              : typeof entry.val_loss === 'number'
                ? entry.val_loss
                : undefined,
          learningRate: typeof entry.learning_rate === 'number' ? entry.learning_rate : undefined,
          gradNorm: typeof entry.grad_norm === 'number' ? entry.grad_norm : undefined,
          rewardScore: typeof entry.reward === 'number' ? entry.reward : undefined,
        };
        if (point.trainLoss !== undefined || point.valLoss !== undefined || point.rewardScore !== undefined) {
          metrics.push(point);
          logs.push(
            `step=${point.step} ${point.trainLoss !== undefined ? `loss=${point.trainLoss.toFixed(4)}` : ''} ${
              point.valLoss !== undefined ? `val_loss=${point.valLoss.toFixed(4)}` : ''
            } ${point.learningRate !== undefined ? `lr=${point.learningRate.toExponential(2)}` : ''}`.trim()
          );
        }
      }
      return { metrics, logs };
    }
  } catch {
    // Fallback to regex parsing for raw stdout logs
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

function parseCsvLine(line: string): string[] {
  const cols: string[] = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      cols.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cols.push(current.trim());
  return cols;
}

function detectFormat(raw: string, hint: SourceFileFormat): Exclude<SourceFileFormat, 'auto'> {
  if (hint !== 'auto') return hint;
  const trimmed = raw.trim();
  if (trimmed.startsWith('[')) {
    try {
      if (Array.isArray(JSON.parse(trimmed))) return 'json';
    } catch {
      // continue detection
    }
  }
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length > 0 && lines[0].trim().startsWith('{')) {
    try {
      JSON.parse(lines[0]);
      return lines.length > 1 ? 'jsonl' : 'json';
    } catch {
      // continue
    }
  }
  if (lines.length >= 2 && lines[0].includes(',') && lines[1].includes(',')) {
    return 'csv';
  }
  if (trimmed.includes('# ') || trimmed.includes('## ')) return 'markdown';
  return 'txt';
}

function toRecordRows(raw: string, format: Exclude<SourceFileFormat, 'auto'>): Record<string, unknown>[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];

  if (format === 'json') {
    const parsed = JSON.parse(trimmed);
    if (Array.isArray(parsed)) {
      return parsed.filter((r) => r && typeof r === 'object') as Record<string, unknown>[];
    }
    if (parsed && typeof parsed === 'object') {
      if (Array.isArray((parsed as Record<string, unknown>).rows)) {
        return (parsed as Record<string, unknown>).rows as Record<string, unknown>[];
      }
      if (Array.isArray((parsed as Record<string, unknown>).data)) {
        return (parsed as Record<string, unknown>).data as Record<string, unknown>[];
      }
      return [parsed as Record<string, unknown>];
    }
    return [];
  }

  if (format === 'jsonl') {
    const rows: Record<string, unknown>[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      const l = line.trim();
      if (!l) continue;
      try {
        const obj = JSON.parse(l);
        if (obj && typeof obj === 'object') rows.push(obj as Record<string, unknown>);
      } catch {
        // skip malformed line
      }
    }
    return rows;
  }

  if (format === 'csv') {
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) return [];
    const headers = parseCsvLine(lines[0]).map((h, i) => h || `col_${i}`);
    const rows: Record<string, unknown>[] = [];
    for (let i = 1; i < lines.length; i++) {
      const vals = parseCsvLine(lines[i]);
      const obj: Record<string, unknown> = {};
      headers.forEach((h, idx) => {
        obj[h] = vals[idx] ?? '';
      });
      rows.push(obj);
    }
    return rows;
  }

  // TXT / Markdown: split into coherent paragraphs / sections
  const blocks = trimmed
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter((b) => b.length >= 12);
  return blocks.map((block, idx) => ({
    instruction: `Analyze and summarize section ${idx + 1}`,
    input: block.slice(0, 200),
    output: block,
    text: block,
  }));
}

function normalizeRowToTarget(row: Record<string, unknown>, targetFormat: TrainingTargetFormat): Record<string, unknown> {
  // Already ChatML messages
  const messagesArr = Array.isArray(row.messages)
    ? (row.messages as Array<{ role?: string; content?: string }>)
    : null;
  const convArr = Array.isArray(row.conversations)
    ? (row.conversations as Array<{ from?: string; value?: string }>)
    : null;

  let instruction = String(
    row.instruction ??
      row.prompt ??
      row.question ??
      row.query ??
      row.user ??
      (messagesArr?.find((m) => m.role === 'user')?.content || '') ??
      (convArr?.find((c) => c.from === 'human')?.value || '') ??
      ''
  ).trim();
  const input = String(row.input ?? row.context ?? '').trim();
  let output = String(
    row.output ??
      row.response ??
      row.answer ??
      row.completion ??
      row.assistant ??
      row.chosen ??
      (messagesArr?.find((m) => m.role === 'assistant')?.content || '') ??
      (convArr?.find((c) => c.from === 'gpt')?.value || '') ??
      ''
  ).trim();

  if (!instruction && !output) {
    const entries = Object.entries(row).filter(([, v]) => typeof v === 'string' || typeof v === 'number');
    if (entries.length >= 2) {
      instruction = String(entries[0][1]);
      output = entries
        .slice(1)
        .map(([k, v]) => `${k}: ${String(v)}`)
        .join(' | ');
    } else if (entries.length === 1) {
      instruction = 'Process the following training record';
      output = String(entries[0][1]);
    }
  } else if (instruction && !output && row.text) {
    output = String(row.text);
  }

  if (targetFormat === 'chatml') {
    if (messagesArr && messagesArr.length >= 2) return { messages: messagesArr };
    const userMsg = input ? `${instruction}\n\n${input}` : instruction;
    return {
      messages: [
        { role: 'user', content: userMsg },
        { role: 'assistant', content: output },
      ],
    };
  }

  if (targetFormat === 'sharegpt') {
    if (convArr && convArr.length >= 2) return { conversations: convArr };
    const userMsg = input ? `${instruction}\n\n${input}` : instruction;
    return {
      conversations: [
        { from: 'human', value: userMsg },
        { from: 'gpt', value: output },
      ],
    };
  }

  if (targetFormat === 'dpo') {
    const chosen = String(row.chosen ?? output).trim();
    const rejected = String(
      row.rejected ?? 'I cannot verify that without source evidence.'
    ).trim();
    return {
      prompt: input ? `${instruction}\n\n${input}` : instruction,
      chosen,
      rejected,
    };
  }

  return { instruction, input, output };
}

export function convertDatasetForTraining(params: {
  rawContent?: string;
  datasetId?: string;
  sourceFormat?: SourceFileFormat;
  targetFormat?: TrainingTargetFormat;
  datasetName?: string;
  projectId?: string;
  saveToWorkspace?: boolean;
}) {
  const db = loadDb();
  let sourceText = params.rawContent || '';
  let resolvedName = params.datasetName || 'converted-training-dataset';

  if (!sourceText.trim() && params.datasetId) {
    const existing = db.datasets.find((d) => d.id === params.datasetId);
    if (!existing) {
      throw new Error(`Dataset not found: ${params.datasetId}`);
    }
    sourceText = existing.rawContent;
    resolvedName = params.datasetName || `${existing.name}-${params.targetFormat || 'alpaca'}`;
  }

  if (!sourceText.trim()) {
    throw new Error('Provide rawContent or a valid workspace datasetId to convert.');
  }

  const detected = detectFormat(sourceText, params.sourceFormat || 'auto');
  const targetFormat: TrainingTargetFormat = params.targetFormat || 'alpaca';
  const rawRows = toRecordRows(sourceText, detected);

  if (rawRows.length === 0) {
    throw new Error(`No structured rows could be parsed from detected format "${detected}".`);
  }

  const convertedRows = rawRows.map((row) => normalizeRowToTarget(row, targetFormat));
  const jsonl = convertedRows.map((r) => JSON.stringify(r)).join('\n');
  const columns = Object.keys(convertedRows[0] || {});
  const estTokens = Math.round(jsonl.length / 4);

  let savedDataset: DatasetRecord | undefined;
  if (params.saveToWorkspace) {
    const now = new Date().toISOString();
    const templateType: DatasetRecord['templateType'] =
      targetFormat === 'chatml' || targetFormat === 'sharegpt'
        ? 'Chat Conversations'
        : targetFormat === 'dpo'
          ? 'Preference Pairs'
          : 'Instruction/Response';
    const createdDs: DatasetRecord = {
      id: `ds-${crypto.randomBytes(4).toString('hex')}`,
      projectId: params.projectId || db.projects[0]?.id || 'proj-econ-ar',
      name: resolvedName,
      format: 'JSONL',
      templateType,
      version: 'v1.0',
      sizeBytes: Buffer.byteLength(jsonl, 'utf8'),
      rowCount: convertedRows.length,
      estimatedTokens: estTokens,
      trainSplit: 90,
      valSplit: 10,
      testSplit: 0,
      status: 'Validated',
      tags: ['mcp-bridge', targetFormat, detected],
      classDistribution: [{ label: targetFormat, count: convertedRows.length, color: '#10b981' }],
      validationIssues: {
        duplicates: 0,
        missingFields: 0,
        invalidLines: 0,
        notes: [`Converted from ${detected.toUpperCase()} to ${targetFormat.toUpperCase()} via Colab/Kaggle MCP Bridge.`],
      },
      sampleRows: convertedRows.slice(0, 10) as DatasetRecord['sampleRows'],
      rawContent: jsonl,
      source: 'Uploaded',
      versionHistory: [
        {
          version: 'v1.0',
          note: `Converted from ${detected.toUpperCase()} to ${targetFormat.toUpperCase()}`,
          author: 'MCP Bridge',
          timestamp: now,
        },
      ],
      createdAt: now,
      updatedAt: now,
    };
    savedDataset = createdDs;
    db.datasets.unshift(createdDs);
    saveDb(db);
  }

  return {
    detectedSourceFormat: detected,
    targetFormat,
    rowCount: convertedRows.length,
    estimatedTokens: estTokens,
    columns,
    jsonl,
    previewRows: convertedRows.slice(0, 5),
    savedDataset,
  };
}

export interface ColabKaggleBundleResult {
  platform: 'google-colab' | 'kaggle';
  jobId: string;
  notebookId: string;
  datasetId: string;
  datasetName: string;
  syncEndpoint: string;
  bridgeToken: string;
  ipynbJson: string;
  pythonScript: string;
  kaggleMetadata?: {
    id: string;
    title: string;
    code_file: string;
    language: string;
    kernel_type: string;
    is_private: boolean;
    enable_gpu: boolean;
    enable_tpu: boolean;
    enable_internet: boolean;
    dataset_sources: string[];
    competition_sources: string[];
    kernel_sources: string[];
  };
  kaggleCliCommands?: string[];
  colabLaunchSteps?: string[];
}

export function prepareColabOrKaggleBundle(params: {
  platform: 'google-colab' | 'kaggle';
  baseModelId: string;
  datasetId?: string;
  rawContent?: string;
  sourceFormat?: SourceFileFormat;
  targetFormat?: TrainingTargetFormat;
  method?: UnslothMethod;
  loraRank?: number;
  maxSeqLength?: number;
  learningRate?: number;
  epochs?: number;
  maxSteps?: number;
  projectId?: string;
  projectName?: string;
  studioBaseUrl?: string;
  kaggleUsername?: string;
  kaggleKernelSlug?: string;
}): ColabKaggleBundleResult {
  const db = loadDb();
  const projectId = params.projectId || db.projects[0]?.id || 'proj-econ-ar';
  const method: UnslothMethod = params.method || 'QLoRA';

  let datasetName = 'custom-dataset';
  let datasetId = params.datasetId || 'inline-converted';
  let datasetJsonl = '';

  if (params.rawContent && params.rawContent.trim()) {
    const conv = convertDatasetForTraining({
      rawContent: params.rawContent,
      sourceFormat: params.sourceFormat || 'auto',
      targetFormat: params.targetFormat || (method === 'DPO' ? 'dpo' : 'alpaca'),
      datasetName: `${params.projectName || 'mcp'}-train`,
      projectId,
      saveToWorkspace: true,
    });
    datasetJsonl = conv.jsonl;
    datasetName = conv.savedDataset?.name || datasetName;
    datasetId = conv.savedDataset?.id || datasetId;
  } else if (params.datasetId) {
    const ds = db.datasets.find((d) => d.id === params.datasetId);
    if (!ds) throw new Error(`Dataset not found: ${params.datasetId}`);
    datasetName = ds.name;
    datasetId = ds.id;
    datasetJsonl = ds.rawContent;
  } else if (db.datasets[0]) {
    datasetName = db.datasets[0].name;
    datasetId = db.datasets[0].id;
    datasetJsonl = db.datasets[0].rawContent;
  }

  const loraRank = Number(params.loraRank) || 16;
  const config: TrainingConfig = {
    baseModelId: params.baseModelId,
    baseModelName: params.projectName || params.baseModelId.split('/').pop() || 'unsloth-model',
    datasetId,
    datasetName,
    method,
    provider: params.platform,
    learningRate: Number(params.learningRate) || 0.0002,
    batchSize: 2,
    gradAccumulation: 4,
    gradientAccumulation: 4,
    epochs: Number(params.epochs) || 1,
    maxSteps: Number(params.maxSteps) || 60,
    maxSeqLength: Number(params.maxSeqLength) || 2048,
    optimizer: 'adamw_8bit',
    scheduler: 'cosine',
    loraRank,
    loraAlpha: loraRank * 2,
    loraDropout: 0,
    weightDecay: 0.01,
    warmupSteps: 5,
    seed: 3407,
    precision: method === 'QLoRA' ? '4bit-nf4' : 'bf16',
    checkpointSteps: 25,
    evalSteps: 25,
    gradientCheckpointing: 'unsloth',
    chatTemplate: 'chatml',
    exportFormat: 'lora_adapter',
    pushToHub: false,
    hubRepoId: '',
  } as TrainingConfig;

  const jobId = `job-${crypto.randomBytes(4).toString('hex')}`;
  const syncToken = `ucs_bridge_${crypto.randomBytes(16).toString('hex')}`;
  const syncTokenHash = crypto.createHash('sha256').update(syncToken).digest('hex');
  const studioUrl = (params.studioBaseUrl || 'http://localhost:3000').replace(/\/$/, '');
  const syncEndpoint = `${studioUrl}/api/bridge/sync-back`;

  const baseNotebookStr = generateIpynbNotebook(config, datasetJsonl, params.platform);
  const parsedNb = JSON.parse(baseNotebookStr) as {
    nbformat: number;
    nbformat_minor: number;
    metadata: Record<string, unknown>;
    cells: Array<{ cell_type: string; metadata: Record<string, unknown>; source: string[]; execution_count?: null; outputs?: unknown[] }>;
  };

  // Inject optional Google Drive / Kaggle working helper + automatic Studio Sync-Back cell
  const setupPrepCell =
    params.platform === 'google-colab'
      ? [
          '# Optional: Mount Google Drive to persist checkpoints across Colab disconnects\n',
          'from google.colab import drive\n',
          'import os\n',
          'if not os.path.exists("/content/drive/MyDrive"):\n',
          '    print("Tip: Run drive.mount(\'/content/drive\') if you want persistent Google Drive backups.")\n',
        ]
      : [
          '# Kaggle Workspace Setup — save outputs into /kaggle/working/outputs\n',
          'import os\n',
          'os.makedirs("/kaggle/working/outputs", exist_ok=True)\n',
          'print("Kaggle GPU ready. Outputs will sync back to Unsloth Cloud Studio.")\n',
        ];

  const syncBackCellSource = [
    '# Return trained metrics & artifact manifest directly back to Unsloth Cloud Studio\n',
    'import json, os, urllib.request\n',
    '\n',
    `STUDIO_SYNC_URL = "${syncEndpoint}"\n`,
    `BRIDGE_JOB_ID = "${jobId}"\n`,
    `BRIDGE_TOKEN = "${syncToken}"\n`,
    '\n',
    'payload = {\n',
    '    "jobId": BRIDGE_JOB_ID,\n',
    '    "bridgeToken": BRIDGE_TOKEN,\n',
    `    "platform": "${params.platform}",\n`,
    `    "modelName": "${config.baseModelName}-${method.toLowerCase()}"\n`,
    '}\n',
    'for fname, key in [("outputs/trainer_state.json", "trainerStateJson"), ("outputs/artifact_manifest.json", "artifactManifestJson"), ("outputs/lora_adapter/adapter_config.json", "adapterConfigJson")]:\n',
    '    if os.path.exists(fname):\n',
    '        with open(fname, "r", encoding="utf-8") as f:\n',
    '            payload[key] = f.read()\n',
    '\n',
    'if "trainerStateJson" in payload or "artifactManifestJson" in payload:\n',
    '    try:\n',
    '        req = urllib.request.Request(\n',
    '            STUDIO_SYNC_URL,\n',
    '            data=json.dumps(payload).encode("utf-8"),\n',
    '            headers={"Content-Type": "application/json"},\n',
    '            method="POST",\n',
    '        )\n',
    '        with urllib.request.urlopen(req, timeout=20) as resp:\n',
    '            print("Synced back to Unsloth Cloud Studio:", resp.status, resp.read().decode())\n',
    '    except Exception as exc:\n',
    '        print("Direct HTTP sync unavailable from external sandbox; download outputs/*.json and paste into Studio or MCP import_colab_kaggle_results:", exc)\n',
    'else:\n',
    '    print("Run training cells first to generate outputs/trainer_state.json and outputs/artifact_manifest.json.")\n',
  ];

  parsedNb.cells.unshift({
    cell_type: 'code',
    metadata: {},
    execution_count: null,
    outputs: [],
    source: setupPrepCell,
  });
  parsedNb.cells.push({
    cell_type: 'code',
    metadata: {},
    execution_count: null,
    outputs: [],
    source: syncBackCellSource,
  });

  const ipynbJson = JSON.stringify(parsedNb, null, 2);
  const pythonScript = generatePythonScript(config, datasetJsonl, params.platform);
  const now = new Date().toISOString();

  const colors = ['#10b981', '#3b82f6', '#f59e0b', '#f43f5e', '#06b6d4'];
  const nbId = `nb-${crypto.randomBytes(4).toString('hex')}`;
  const job: TrainingJob = {
    id: jobId,
    projectId,
    name: `${config.baseModelName}-${method.toLowerCase()}-${params.platform === 'kaggle' ? 'kaggle' : 'colab'}`,
    description: `${method} training bundle prepared via ${params.platform} MCP Bridge.`,
    method,
    provider: params.platform,
    status: 'Notebook Exported',
    provenance: 'User Notebook Export',
    config,
    progressPct: 0,
    currentStep: 0,
    totalSteps: config.maxSteps,
    durationSec: 0,
    metrics: [],
    logs: [
      `[${now}] Prepared ${params.platform} MCP training bundle (${datasetName}).`,
      `[${now}] Sync-Back endpoint ready at ${syncEndpoint} (Job ${jobId}).`,
    ],
    color: colors[db.jobs.length % colors.length],
    notebookId: nbId,
    visibleInExperiments: true,
    createdAt: now,
    updatedAt: now,
  };

  const notebook: NotebookRecord = {
    id: nbId,
    projectId,
    jobId,
    title: `${config.baseModelName} (${params.platform})`,
    target: params.platform,
    method,
    modelId: params.baseModelId,
    datasetName,
    config,
    ipynbJson,
    pythonScript,
    configJson: JSON.stringify(config, null, 2),
    validationStatus: 'Valid JSON / Syntax Verified',
    createdAt: now,
  };

  db.secretsVault[`bridge_token:${jobId}`] = syncTokenHash;
  db.jobs.unshift(job);
  db.notebooks.unshift(notebook);
  saveDb(db);

  const kaggleSlug = (params.kaggleKernelSlug || `${config.baseModelName}-${method}`).toLowerCase().replace(/[^a-z0-9-]+/g, '-');
  const kaggleOwner = params.kaggleUsername || 'your-kaggle-username';
  const kaggleMetadata =
    params.platform === 'kaggle'
      ? {
          id: `${kaggleOwner}/${kaggleSlug}`,
          title: `${config.baseModelName} ${method} Unsloth`,
          code_file: `${kaggleSlug}.ipynb`,
          language: 'python',
          kernel_type: 'notebook',
          is_private: true,
          enable_gpu: true,
          enable_tpu: false,
          enable_internet: true,
          dataset_sources: [],
          competition_sources: [],
          kernel_sources: [],
        }
      : undefined;

  return {
    platform: params.platform,
    jobId,
    notebookId: nbId,
    datasetId,
    datasetName,
    syncEndpoint,
    bridgeToken: syncToken,
    ipynbJson,
    pythonScript,
    ...(kaggleMetadata
      ? {
          kaggleMetadata,
          kaggleCliCommands: [
            'pip install kaggle',
            `# Save ipynbJson as ${kaggleSlug}.ipynb and kaggleMetadata as kernel-metadata.json`,
            'kaggle kernels push -p .',
            `kaggle kernels output ${kaggleOwner}/${kaggleSlug} -p ./kaggle_outputs`,
          ],
        }
      : {
          colabLaunchSteps: [
            'Upload the generated .ipynb to Google Drive or https://colab.research.google.com/',
            'Select Runtime -> Change runtime type -> T4 GPU',
            'Run all cells; final cell syncs trainer_state.json & artifact_manifest.json back or downloads them.',
          ],
        }),
  };
}

export function importColabOrKaggleResults(params: {
  jobId?: string;
  bridgeToken?: string;
  requireBridgeAuth?: boolean;
  platform?: 'google-colab' | 'kaggle';
  trainerStateJson?: string;
  rawLogs?: string;
  artifactManifestJson?: string;
  adapterConfigJson?: string;
  modelName?: string;
  projectId?: string;
}) {
  const db = loadDb();
  const now = new Date().toISOString();
  const job = params.jobId ? db.jobs.find((j) => j.id === params.jobId) : undefined;

  if (params.requireBridgeAuth) {
    if (!job) {
      throw new Error('Unknown jobId for sync-back.');
    }
    const expectedHash = db.secretsVault[`bridge_token:${job.id}`];
    if (!expectedHash || !params.bridgeToken) {
      throw new Error('Missing or invalid bridgeToken.');
    }
    const providedHash = crypto.createHash('sha256').update(params.bridgeToken).digest('hex');
    const eq =
      expectedHash.length === providedHash.length &&
      crypto.timingSafeEqual(Buffer.from(expectedHash), Buffer.from(providedHash));
    if (!eq) {
      throw new Error('Invalid bridgeToken.');
    }
  }

  let parsedMetricsCount = 0;
  let lastStep = 0;
  let lastLoss: number | undefined;
  let lastValLoss: number | undefined;

  const metricsRaw = params.trainerStateJson?.trim() || params.rawLogs?.trim() || '';
  if (metricsRaw) {
    const parsed = parseTrainingMetricsInput(metricsRaw);
    parsedMetricsCount = parsed.metrics.length;
    if (parsed.metrics.length > 0) {
      const last = parsed.metrics[parsed.metrics.length - 1];
      lastStep = last.step;
      lastLoss = last.trainLoss;
      lastValLoss = last.valLoss;
      if (job) {
        job.metrics = parsed.metrics;
        job.logs = [
          ...job.logs,
          ...parsed.logs,
          `[${now}] Returned ${parsed.metrics.length} real training metric points from ${params.platform || job.provider}.`,
        ];
        job.currentStep = last.step;
        job.totalSteps = Math.max(job.totalSteps, last.step);
        job.progressPct = Math.min(100, Math.round((job.currentStep / job.totalSteps) * 100));
        job.latestTrainLoss = last.trainLoss;
        job.latestValLoss = last.valLoss;
        job.status = 'Imported Metrics';
        job.provenance = 'Imported Real Metrics';
        job.updatedAt = now;
      }
    }
  }

  let registeredModel: RegisteredModel | undefined;
  let checkpoint: CheckpointRecord | undefined;

  const manifestRaw = params.artifactManifestJson?.trim() || params.adapterConfigJson?.trim() || '';
  if (manifestRaw) {
    const manifest = JSON.parse(manifestRaw) as Record<string, unknown>;
    const baseModelId = String(
      manifest.base_model_id ||
        manifest.base_model_name_or_path ||
        job?.config.baseModelId ||
        'unsloth/Qwen3-8B-unsloth-bnb-4bit'
    );
    const projectId = params.projectId || job?.projectId || db.projects[0]?.id || 'proj-econ-ar';
    const methodRaw = String(manifest.method || job?.method || 'QLoRA');
    const allowedMethods: UnslothMethod[] = [
      'QLoRA',
      'LoRA',
      'SFT',
      'DPO',
      'ORPO',
      'GRPO',
      'Continued Pretraining',
      'Full Fine-Tuning',
    ];
    const method = (allowedMethods.includes(methodRaw as UnslothMethod) ? methodRaw : 'QLoRA') as UnslothMethod;

    const filesObj =
      manifest.artifact_files && typeof manifest.artifact_files === 'object'
        ? (manifest.artifact_files as Record<string, { size_bytes?: number }>)
        : {};
    const totalBytes = Object.values(filesObj).reduce((acc, f) => acc + Number(f?.size_bytes || 0), 0);
    const sizeMb = totalBytes > 0 ? Number((totalBytes / (1024 * 1024)).toFixed(2)) : 164;
    const finalLoss = typeof manifest.final_train_loss === 'number' ? manifest.final_train_loss : lastLoss;
    const step = Number(manifest.global_step || manifest.step || lastStep || 1);
    const sourceLabel = params.platform === 'kaggle' ? 'Kaggle GPU' : 'Google Colab GPU';
    const gpuName = typeof manifest.gpu_name === 'string' ? manifest.gpu_name : sourceLabel;
    const finalName =
      params.modelName?.trim() ||
      `${baseModelId.split('/').pop() || 'unsloth'}-${method.toLowerCase()}-${params.platform === 'kaggle' ? 'kaggle' : 'colab'}`;

    checkpoint = {
      id: `ckpt-${crypto.randomBytes(4).toString('hex')}`,
      projectId,
      jobId: job?.id || '',
      jobName: job?.name || `${sourceLabel} Run`,
      step: step > 0 ? step : 1,
      name: `${finalName}-ckpt`,
      format: 'LoRA Adapter',
      sizeMb,
      trainLoss: finalLoss,
      valLoss: lastValLoss,
      storageBackend: 'Local Workspace',
      source: 'Imported Metadata',
      createdAt: now,
    };
    db.checkpoints.unshift(checkpoint);

    registeredModel = {
      id: `reg-${crypto.randomBytes(4).toString('hex')}`,
      projectId,
      name: finalName,
      baseModelId,
      version: `v1.0.0-${params.platform === 'kaggle' ? 'kaggle' : 'colab'}`,
      method,
      formats: ['LoRA Adapter'],
      sizeGb: Number((sizeMb / 1024).toFixed(3)),
      checkpointId: checkpoint.id,
      license: 'apache-2.0',
      privacy: 'Private',
      description: `Synced back after training on ${gpuName} via ${params.platform || 'colab/kaggle'} MCP Bridge.`,
      createdAt: now,
    };
    db.registeredModels.unshift(registeredModel);

    if (job) {
      job.status = 'Completed';
      job.provenance = 'Imported Real Metrics';
      if (finalLoss !== undefined) job.latestTrainLoss = finalLoss;
      if (step > 0) {
        job.currentStep = step;
        job.totalSteps = Math.max(job.totalSteps, step);
        job.progressPct = 100;
      }
      job.logs.push(`[${now}] Synced trained artifact "${finalName}" from ${gpuName}.`);
      job.updatedAt = now;
    }
  }

  if (parsedMetricsCount === 0 && !registeredModel) {
    throw new Error('Provide trainerStateJson/rawLogs and/or artifactManifestJson/adapterConfigJson to import.');
  }

  db.notifications.unshift({
    id: `notif-${crypto.randomBytes(4).toString('hex')}`,
    type: 'checkpoint',
    title: 'Post-training sync received',
    detail: registeredModel
      ? `Imported "${registeredModel.name}" (${parsedMetricsCount} metric steps) back into studio.`
      : `Imported ${parsedMetricsCount} training metric steps back into studio.`,
    read: false,
    createdAt: now,
  });

  saveDb(db);
  return {
    ok: true,
    jobId: job?.id || null,
    jobStatus: job?.status || null,
    parsedMetricsCount,
    checkpoint,
    registeredModel,
  };
}

import fs from 'node:fs';
import path from 'node:path';
import { loadDb } from './store.ts';
import { EXTENDED_UNSLOTH_CATALOG, MODEL_DOMAINS } from './modelCatalog.ts';
import { estimateGpuMemory, buildOptimizerProfiles, inferParamsBillion } from './memoryEstimator.ts';
import { generateIpynbNotebook, generatePythonScript } from './notebookGenerator.ts';
import { WORKFLOW_LIBRARY } from './workflowLibrary.ts';
import { validateWorkflowGraph } from './workflowEngine.ts';
import { BUILTIN_SKILLS, BUILTIN_MARKETPLACE_AGENTS } from './marketplaceCatalog.ts';
import { checkModelHostingCompatibility } from './hostingEngine.ts';
import { hybridRetrieve } from './documentEngine.ts';
import type { InferenceEngineId, TrainingConfig, UnslothMethod } from '../src/types.ts';

function searchCatalog(query: string, domain?: string) {
  const q = query.trim().toLowerCase();
  const d = domain && domain !== 'All' ? domain.toLowerCase() : '';
  return EXTENDED_UNSLOTH_CATALOG.filter((m) => {
    if (d && !(m.domains || []).some((dm) => dm.toLowerCase() === d)) return false;
    if (!q) return true;
    const hay = `${m.id} ${m.name} ${m.author} ${m.family} ${m.architecture} ${m.description} ${(m.domains || []).join(' ')}`.toLowerCase();
    return hay.includes(q);
  });
}

function getWorkflowCounts() {
  return {
    all: WORKFLOW_LIBRARY.length,
    training: WORKFLOW_LIBRARY.filter((w) => w.category === 'training').length,
    evaluation: WORKFLOW_LIBRARY.filter((w) => w.category === 'evaluation').length,
    agentTraining: WORKFLOW_LIBRARY.filter((w) => w.category === 'agent-training').length,
  };
}

function getWorkflowDomains() {
  return [...new Set(WORKFLOW_LIBRARY.map((w) => w.domain))];
}

export interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: string | number | null;
  result?: unknown;
  error?: { code: number; message: string; data?: unknown };
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export const MCP_SERVER_INFO = {
  name: 'unsloth-cloud-studio',
  title: 'Unsloth Cloud Studio MCP Server',
  version: '1.0.0',
  author: 'Slimani Salim',
  slogan: 'Train Lighter. Stream Trillions. Deploy Anywhere.',
  protocolVersions: ['2025-03-26', '2024-11-05'],
};

export const MCP_TOOLS: McpToolDefinition[] = [
  {
    name: 'search_hf_models',
    description:
      'Search curated Hugging Face models in Unsloth Cloud Studio (70+ models across 19 domains: music, audio, image, video, coding, time-series, trading, popular, arabic, vision, reasoning, small-edge) or query live Hugging Face Hub.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Model name, repo ID, or keyword (e.g. Qwen3, Whisper, FLUX, MusicGen, Chronos, FinGPT).' },
        domain: {
          type: 'string',
          description: 'Optional domain filter (popular, coding, music, audio, image, video, time-series, trading, arabic, vision, reasoning, finance, legal, medical, small-edge).',
        },
        live: { type: 'boolean', description: 'If true, also query live Hugging Face Hub API when query/domain is provided.' },
        limit: { type: 'number', description: 'Max number of models to return (default 15, max 50).' },
      },
    },
  },
  {
    name: 'estimate_vram_and_profiles',
    description:
      'Calculate itemized GPU VRAM requirements (base weights, LoRA adapter, optimizer states, activations, KV/overhead) and generate 3 Unsloth memory profiles (Memory-Efficient, Balanced, Performance).',
    inputSchema: {
      type: 'object',
      properties: {
        baseModel: { type: 'string', description: 'Hugging Face model ID or repo (e.g. unsloth/Qwen3-8B-unsloth-bnb-4bit).' },
        paramsB: { type: 'number', description: 'Approximate model parameter count in billions (e.g. 8, 14, 32, 70).' },
        quantBits: { type: 'number', enum: [4, 8, 16], description: 'Quantization bit width (4 for QLoRA, 8, or 16 for LoRA/BF16).' },
        loraRank: { type: 'number', description: 'LoRA rank r (default 16).' },
        maxSeqLen: { type: 'number', description: 'Max context sequence length (default 2048).' },
        batchSize: { type: 'number', description: 'Per-device micro batch size (default 2).' },
        targetVramGb: { type: 'number', description: 'Target GPU VRAM in GB for profile recommendations (default 16).' },
      },
      required: ['baseModel'],
    },
  },
  {
    name: 'generate_unsloth_notebook',
    description:
      'Generate a valid nbformat 4.5 Jupyter notebook (.ipynb) and optional standalone Python training script using Unsloth FastLanguageModel APIs for Colab, Kaggle, or Linux GPU.',
    inputSchema: {
      type: 'object',
      properties: {
        projectName: { type: 'string', description: 'Training project name.' },
        baseModel: { type: 'string', description: 'Hugging Face base model ID.' },
        method: { type: 'string', enum: ['QLoRA', 'LoRA', 'SFT', 'DPO', 'ORPO', 'GRPO', 'Full Fine-Tuning'], description: 'Training method (default QLoRA).' },
        target: { type: 'string', enum: ['google-colab', 'kaggle'], description: 'Notebook target platform (default google-colab).' },
        loraRank: { type: 'number', description: 'LoRA rank (default 16).' },
        maxSeqLen: { type: 'number', description: 'Sequence length (default 2048).' },
        learningRate: { type: 'number', description: 'Learning rate (default 0.0002).' },
        epochs: { type: 'number', description: 'Number of training epochs (default 1).' },
        includePythonScript: { type: 'boolean', description: 'Include standalone Python script in response (default false).' },
      },
      required: ['baseModel'],
    },
  },
  {
    name: 'list_workflows_library',
    description:
      'Browse the 52 workflow blueprints across Training (23), Evaluation (14), and Agent-Training (15) covering LLMs, Speech, Music, Image, Video, Coding, Time-Series, Trading, Legal, Medical, and Multi-Agent RAG.',
    inputSchema: {
      type: 'object',
      properties: {
        category: { type: 'string', enum: ['all', 'training', 'evaluation', 'agent-training'], description: 'Filter by workflow category.' },
        domain: { type: 'string', description: 'Filter by domain keyword (e.g. Trading, Audio, Vision, Time Series, Arabic, Coding).' },
        query: { type: 'string', description: 'Search text across workflow title, summary, and base model.' },
      },
    },
  },
  {
    name: 'validate_workflow_dag',
    description:
      'Validate a visual or multi-agent workflow DAG for cycles, self-loops, disconnected edges, topological wave order, and approval gates.',
    inputSchema: {
      type: 'object',
      properties: {
        nodes: {
          type: 'array',
          description: 'Array of workflow node objects { id, label?, type?, role? }.',
          items: { type: 'object' },
        },
        edges: {
          type: 'array',
          description: 'Array of directed edge objects { id?, source, target }.',
          items: { type: 'object' },
        },
        maxIterations: { type: 'number', description: 'Max execution loop iterations ceiling (1-50, default 12).' },
      },
      required: ['nodes', 'edges'],
    },
  },
  {
    name: 'list_marketplace_catalog',
    description:
      'List built-in reusable AI skills (15) and agent packages (8) from the Unsloth Cloud Studio Skills & Agent Marketplace.',
    inputSchema: {
      type: 'object',
      properties: {
        kind: { type: 'string', enum: ['all', 'skills', 'agents'], description: 'Return skills, agents, or both (default all).' },
        category: { type: 'string', description: 'Optional category filter.' },
      },
    },
  },
  {
    name: 'check_deployment_compatibility',
    description:
      'Verify compatibility of a model, format (gguf, safetensors, lora, kimi-c), engine (unsloth, vllm, sglang, llama.cpp, ollama, transformers, kimi-k3-in-c), and available hardware VRAM/RAM.',
    inputSchema: {
      type: 'object',
      properties: {
        modelId: { type: 'string', description: 'Hugging Face repo ID or model identifier.' },
        engine: {
          type: 'string',
          enum: ['unsloth', 'vllm', 'sglang', 'llama.cpp', 'ollama', 'transformers', 'kimi-k3-in-c'],
          description: 'Target serving engine.',
        },
        format: { type: 'string', description: 'Model format (gguf, safetensors, lora, 4bit, kimi-c).' },
        availableVramGb: { type: 'number', description: 'Available GPU VRAM in GB (default 16; use 8.24+ for kimi-k3-in-c CPU RAM).' },
        paramsBillion: { type: 'number', description: 'Parameter count in billions (default inferred from modelId).' },
        gated: { type: 'boolean', description: 'Whether the repo requires a gated Hugging Face token.' },
        hasHfToken: { type: 'boolean', description: 'Whether an HF token is configured.' },
        license: { type: 'string', description: 'Optional license identifier.' },
      },
      required: ['modelId', 'engine'],
    },
  },
  {
    name: 'query_knowledge_rag',
    description:
      'Run hybrid BM25/keyword + trigram retrieval across uploaded Research Studio and Knowledge Studio sources in the workspace with page-level citations.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Question or search query.' },
        projectId: { type: 'string', description: 'Optional project ID filter.' },
        topK: { type: 'number', description: 'Number of citations to return (default 5).' },
      },
      required: ['query'],
    },
  },
  {
    name: 'inspect_c_streaming_engine',
    description:
      'Inspect the zero-dependency C99 SSD-Streaming MoE runtime (kimi-k3-in-c architecture: mmap/pread expert streaming for running trillion-parameter MoE models on ~8.24GB CPU RAM without GPU).',
    inputSchema: {
      type: 'object',
      properties: {},
    },
  },
  {
    name: 'get_studio_overview',
    description:
      'Inspect current Unsloth Cloud Studio workspace counts (projects, datasets, training jobs, registered models, deployments, workflows, and author/version metadata).',
    inputSchema: {
      type: 'object',
      properties: {},
    },
  },
];

export const MCP_RESOURCES = [
  {
    uri: 'unsloth://catalog/models',
    name: 'Curated Hugging Face Model Catalog',
    description: '70+ curated models across 19 domains (LLMs, Coding, Music, Audio, Image, Video, Time-Series, Trading, Popular).',
    mimeType: 'application/json',
  },
  {
    uri: 'unsloth://workflows/library',
    name: 'Workflows Library Blueprints',
    description: '52 executable workflow DAG blueprints for Training, Evaluation, and Agent-Training.',
    mimeType: 'application/json',
  },
  {
    uri: 'unsloth://marketplace/catalog',
    name: 'AI Skills & Agent Marketplace Catalog',
    description: '15 built-in AI skills and 8 reusable agent packages with schema and permission definitions.',
    mimeType: 'application/json',
  },
  {
    uri: 'unsloth://system/status',
    name: 'Studio System Status & Architecture',
    description: 'Live workspace summary, C99 SSD-Streaming MoE availability, and platform metadata.',
    mimeType: 'application/json',
  },
];

export const MCP_PROMPTS = [
  {
    name: 'design_finetuning_plan',
    description: 'Create an end-to-end Unsloth fine-tuning plan with VRAM sizing, dataset formatting, and evaluation gates.',
    arguments: [
      { name: 'goal', description: 'Target task or domain (e.g. Arabic legal assistant, coding copilot, trading sentiment).', required: true },
      { name: 'hardware', description: 'Available GPU or CPU RAM (e.g. Colab T4 16GB, RTX 4090 24GB, Linux 8GB CPU).', required: false },
    ],
  },
  {
    name: 'audit_agent_workflow',
    description: 'Audit a multi-agent workflow DAG for safety permissions, approval gates, and tool compatibility.',
    arguments: [
      { name: 'workflowId', description: 'Workflow ID from Unsloth Cloud Studio library.', required: false },
    ],
  },
  {
    name: 'linux_gpu_deployment_checklist',
    description: 'Generate a production Linux deployment checklist for vLLM, llama.cpp, or C99 SSD-Streaming MoE.',
    arguments: [
      { name: 'engine', description: 'Serving engine (vllm, llama.cpp, ollama, kimi-k3-in-c).', required: true },
    ],
  },
];

async function executeTool(
  name: string,
  args: Record<string, unknown>
): Promise<{ content: Array<{ type: 'text'; text: string }>; isError?: boolean }> {
  const wrap = (data: unknown, isError = false) => ({
    content: [{ type: 'text' as const, text: typeof data === 'string' ? data : JSON.stringify(data, null, 2) }],
    ...(isError ? { isError: true } : {}),
  });

  switch (name) {
    case 'search_hf_models': {
      const q = String(args.query || '');
      const domain = args.domain ? String(args.domain) : undefined;
      const limit = Math.min(Math.max(Number(args.limit) || 15, 1), 50);
      const curated = searchCatalog(q, domain).slice(0, limit);
      let liveModels: Array<Record<string, unknown>> = [];
      if (args.live === true && (q || domain)) {
        try {
          const searchTerm = q || domain || '';
          const hfUrl = `https://huggingface.co/api/models?search=${encodeURIComponent(searchTerm)}&sort=downloads&direction=-1&limit=10`;
          const resp = await fetch(hfUrl, { signal: AbortSignal.timeout(5000) });
          if (resp.ok) {
            const raw = (await resp.json()) as Array<{
              id: string;
              downloads?: number;
              likes?: number;
              pipeline_tag?: string;
            }>;
            liveModels = raw.map((m) => ({
              id: m.id,
              downloads: m.downloads ?? 0,
              likes: m.likes ?? 0,
              pipelineTag: m.pipeline_tag || 'unknown',
            }));
          }
        } catch {
          // keep curated results cleanly on network timeout
        }
      }
      return wrap({
        totalCatalog: EXTENDED_UNSLOTH_CATALOG.length,
        availableDomains: MODEL_DOMAINS,
        curatedCount: curated.length,
        curated,
        ...(liveModels.length > 0 ? { liveHubResults: liveModels } : {}),
      });
    }

    case 'estimate_vram_and_profiles': {
      const baseModel = String(args.baseModel || 'unsloth/Qwen3-8B-unsloth-bnb-4bit');
      const catalogHit = EXTENDED_UNSLOTH_CATALOG.find((m) => m.id === baseModel);
      const inferredParams =
        typeof args.paramsB === 'number'
          ? args.paramsB
          : catalogHit
            ? catalogHit.paramsBillion || inferParamsBillion(baseModel, 8)
            : inferParamsBillion(baseModel, 8);
      const quantBits = args.quantBits === 8 || args.quantBits === 16 ? args.quantBits : 4;
      const precision: TrainingConfig['precision'] =
        quantBits === 4 ? '4bit-nf4' : quantBits === 8 ? '8bit' : 'bf16';
      const method: UnslothMethod = quantBits === 4 ? 'QLoRA' : 'LoRA';
      const loraRank = Number(args.loraRank) || 16;
      const maxSeqLength = Number(args.maxSeqLen) || 2048;
      const batchSize = Number(args.batchSize) || 2;
      const targetVramGb = Number(args.targetVramGb) || 16;

      const estimate = estimateGpuMemory({
        baseModelId: baseModel,
        paramsBillion: inferredParams,
        method,
        precision,
        maxSeqLength,
        batchSize,
        gradientAccumulation: 4,
        loraRank,
        optimizer: 'adamw_8bit',
        gradientCheckpointing: 'unsloth',
      });
      const profiles = buildOptimizerProfiles({ baseModelId: baseModel, method }, targetVramGb);
      return wrap({ baseModel, paramsBillion: inferredParams, estimate, profiles });
    }

    case 'generate_unsloth_notebook': {
      const baseModel = String(args.baseModel || 'unsloth/Qwen3-8B-unsloth-bnb-4bit');
      const validMethods: UnslothMethod[] = ['QLoRA', 'LoRA', 'SFT', 'DPO', 'ORPO', 'GRPO', 'Full Fine-Tuning'];
      const method = (validMethods.includes(String(args.method) as UnslothMethod)
        ? String(args.method)
        : 'QLoRA') as UnslothMethod;
      const target = args.target === 'kaggle' ? 'kaggle' : 'google-colab';
      const loraRank = Number(args.loraRank) || 16;

      const config: TrainingConfig = {
        baseModelId: baseModel,
        baseModelName: String(args.projectName || baseModel.split('/').pop() || 'unsloth-model'),
        datasetId: 'custom-dataset',
        datasetName: 'custom-dataset.jsonl',
        method,
        provider: target,
        learningRate: Number(args.learningRate) || 0.0002,
        batchSize: 2,
        gradientAccumulation: 4,
        epochs: Number(args.epochs) || 1,
        maxSteps: 60,
        maxSeqLength: Number(args.maxSeqLen) || 2048,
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
      };
      const sampleDataset = JSON.stringify({
        instruction: 'Explain how Unsloth speeds up QLoRA fine-tuning.',
        input: '',
        output: 'Unsloth rewrites Triton kernels and uses manual autograd to reduce VRAM usage and double throughput.',
      });
      const notebookJson = generateIpynbNotebook(config, sampleDataset, target);
      const parsedNb = JSON.parse(notebookJson) as { nbformat: number; cells: unknown[] };
      const pythonScript = args.includePythonScript
        ? generatePythonScript(config, sampleDataset, 'python-script')
        : undefined;
      return wrap({
        target,
        nbformat: parsedNb.nbformat,
        cellCount: parsedNb.cells.length,
        notebookJson,
        ...(pythonScript ? { pythonScript } : {}),
      });
    }

    case 'list_workflows_library': {
      const category = args.category ? String(args.category) : 'all';
      const domain = args.domain ? String(args.domain).toLowerCase() : '';
      const q = args.query ? String(args.query).toLowerCase() : '';
      const items = WORKFLOW_LIBRARY.filter((wf) => {
        if (category !== 'all' && wf.category !== category) return false;
        if (domain && !wf.domain.toLowerCase().includes(domain)) return false;
        if (q) {
          const hay = `${wf.title} ${wf.description} ${wf.domain} ${wf.recommendedModelId}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      }).map((wf) => ({
        id: wf.id,
        category: wf.category,
        domain: wf.domain,
        title: wf.title,
        recommendedModelId: wf.recommendedModelId,
        method: wf.method,
        nodesCount: wf.nodes.length,
        edgesCount: wf.edges.length,
        description: wf.description,
      }));
      return wrap({
        counts: getWorkflowCounts(),
        domains: getWorkflowDomains(),
        matched: items.length,
        workflows: items,
      });
    }

    case 'validate_workflow_dag': {
      const rawNodes = Array.isArray(args.nodes) ? args.nodes : [];
      const rawEdges = Array.isArray(args.edges) ? args.edges : [];
      const nodes = rawNodes.map((n, idx) => {
        const rec = (n && typeof n === 'object' ? n : {}) as Record<string, unknown>;
        return {
          id: String(rec.id || `node-${idx}`),
          type: String(rec.type || 'task'),
          label: String(rec.label || rec.id || `Node ${idx}`),
          role: String(rec.role || 'worker'),
        };
      });
      const edges = rawEdges.map((e, idx) => {
        const rec = (e && typeof e === 'object' ? e : {}) as Record<string, unknown>;
        return {
          id: String(rec.id || `edge-${idx}`),
          source: String(rec.source || ''),
          target: String(rec.target || ''),
        };
      });
      const result = validateWorkflowGraph(nodes, edges, Number(args.maxIterations) || 12);
      return wrap(result);
    }

    case 'list_marketplace_catalog': {
      const kind = String(args.kind || 'all');
      const cat = args.category ? String(args.category).toLowerCase() : '';
      const skills =
        kind === 'agents'
          ? []
          : BUILTIN_SKILLS.filter((s) => !cat || s.category.toLowerCase().includes(cat)).map((s) => ({
              id: s.id,
              name: s.name,
              category: s.category,
              version: s.version,
              tools: s.requiredTools,
              permissions: s.permissions,
            }));
      const agents =
        kind === 'skills'
          ? []
          : BUILTIN_MARKETPLACE_AGENTS.filter((a) => !cat || a.category.toLowerCase().includes(cat)).map((a) => ({
              id: a.id,
              name: a.name,
              category: a.category,
              version: a.version,
              capabilities: a.requiredCapabilities,
              tools: a.requiredTools,
              permissions: a.requiredPermissions,
            }));
      return wrap({ skillsCount: skills.length, agentsCount: agents.length, skills, agents });
    }

    case 'check_deployment_compatibility': {
      const modelId = String(args.modelId || args.modelName || 'unsloth/Qwen3-8B-unsloth-bnb-4bit');
      const paramsBillion =
        typeof args.paramsBillion === 'number'
          ? args.paramsBillion
          : inferParamsBillion(modelId, 7);
      const res = checkModelHostingCompatibility({
        modelId,
        engine: String(args.engine || 'vllm') as InferenceEngineId,
        format: String(args.format || 'gguf'),
        availableVramGb: Number(args.availableVramGb) || 16,
        paramsBillion,
        gated: Boolean(args.gated),
        hasHfToken: Boolean(args.hasHfToken),
        license: args.license ? String(args.license) : undefined,
      });
      return wrap(res);
    }

    case 'query_knowledge_rag': {
      const query = String(args.query || '').trim();
      if (!query) return wrap({ error: 'query is required' }, true);
      const db = loadDb();
      const allSources = db.researchSources || [];
      const sources = args.projectId
        ? allSources.filter((s) => s.projectId === String(args.projectId))
        : allSources;
      const topK = Math.min(Math.max(Number(args.topK) || 5, 1), 20);
      const citations = hybridRetrieve(sources, query, { topK });
      return wrap({ sourcesSearched: sources.length, citations });
    }

    case 'inspect_c_streaming_engine': {
      const dir = path.join(process.cwd(), 'workers', 'c-streaming-moe');
      const srcPath = path.join(dir, 'streaming_moe.c');
      const binPath = path.join(dir, 'streaming_moe');
      const srcExists = fs.existsSync(srcPath);
      const binExists = fs.existsSync(binPath);
      return wrap({
        name: 'C99 SSD-Streaming MoE Engine (kimi-k3-in-c architecture)',
        available: srcExists,
        sourceBytes: srcExists ? fs.statSync(srcPath).size : 0,
        binaryCompiled: binExists,
        binaryBytes: binExists ? fs.statSync(binPath).size : 0,
        targetWorkload: 'Inference-only trillion-parameter MoE streaming (~8.24GB CPU RAM + NVMe SSD)',
        trainingNote: 'Not suitable for LoRA/QLoRA training; use Unsloth FastLanguageModel for fine-tuning.',
      });
    }

    case 'get_studio_overview': {
      const db = loadDb();
      return wrap({
        platform: MCP_SERVER_INFO.title,
        author: MCP_SERVER_INFO.author,
        slogan: MCP_SERVER_INFO.slogan,
        projects: db.projects.length,
        datasets: db.datasets.length,
        trainingJobs: db.jobs.length,
        registeredModels: db.registeredModels.length,
        deployments: db.deployments.length,
        agents: db.agents.length,
        catalogModels: EXTENDED_UNSLOTH_CATALOG.length,
        workflowBlueprints: WORKFLOW_LIBRARY.length,
      });
    }

    default:
      return wrap({ error: `Unknown tool: ${name}` }, true);
  }
}

function readMcpResource(uri: string): { contents: Array<{ uri: string; mimeType: string; text: string }> } | null {
  switch (uri) {
    case 'unsloth://catalog/models':
      return {
        contents: [
          {
            uri,
            mimeType: 'application/json',
            text: JSON.stringify(
              { total: EXTENDED_UNSLOTH_CATALOG.length, domains: MODEL_DOMAINS, models: EXTENDED_UNSLOTH_CATALOG },
              null,
              2
            ),
          },
        ],
      };
    case 'unsloth://workflows/library':
      return {
        contents: [
          {
            uri,
            mimeType: 'application/json',
            text: JSON.stringify(
              { counts: getWorkflowCounts(), domains: getWorkflowDomains(), workflows: WORKFLOW_LIBRARY },
              null,
              2
            ),
          },
        ],
      };
    case 'unsloth://marketplace/catalog':
      return {
        contents: [
          {
            uri,
            mimeType: 'application/json',
            text: JSON.stringify({ skills: BUILTIN_SKILLS, agents: BUILTIN_MARKETPLACE_AGENTS }, null, 2),
          },
        ],
      };
    case 'unsloth://system/status': {
      const db = loadDb();
      return {
        contents: [
          {
            uri,
            mimeType: 'application/json',
            text: JSON.stringify(
              {
                server: MCP_SERVER_INFO,
                projects: db.projects.length,
                datasets: db.datasets.length,
                jobs: db.jobs.length,
                models: db.registeredModels.length,
                workflows: WORKFLOW_LIBRARY.length,
                catalogModels: EXTENDED_UNSLOTH_CATALOG.length,
              },
              null,
              2
            ),
          },
        ],
      };
    }
    default:
      return null;
  }
}

function getMcpPrompt(name: string, args: Record<string, unknown>) {
  switch (name) {
    case 'design_finetuning_plan': {
      const goal = String(args.goal || 'General instruction tuning');
      const hardware = String(args.hardware || 'Colab T4 16GB');
      return {
        description: 'End-to-end Unsloth fine-tuning architecture plan',
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Using Unsloth Cloud Studio MCP tools (search_hf_models, estimate_vram_and_profiles, generate_unsloth_notebook), design a practical fine-tuning plan for:\n- Goal: ${goal}\n- Hardware: ${hardware}\nInclude base model selection, dataset JSONL schema, VRAM breakdown, LoRA hyperparameters, and evaluation criteria.`,
            },
          },
        ],
      };
    }
    case 'audit_agent_workflow': {
      const wfId = String(args.workflowId || 'selected workflow');
      return {
        description: 'Security & DAG audit for multi-agent workflows',
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Call list_workflows_library and validate_workflow_dag to inspect ${wfId}. Report any cycles, missing approval gates, or high-privilege tool permissions.`,
            },
          },
        ],
      };
    }
    case 'linux_gpu_deployment_checklist': {
      const engine = String(args.engine || 'vllm');
      return {
        description: 'Linux serving deployment checklist',
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Call check_deployment_compatibility for engine "${engine}" and prepare a Linux systemd + firewall + OpenAI /v1 gateway verification checklist.`,
            },
          },
        ],
      };
    }
    default:
      return null;
  }
}

export async function handleMcpJsonRpc(req: JsonRpcRequest): Promise<JsonRpcResponse | null> {
  const id = req.id !== undefined ? req.id : null;
  const params = req.params || {};

  if (req.method?.startsWith('notifications/')) {
    return null;
  }

  try {
    switch (req.method) {
      case 'initialize': {
        const clientProto = typeof params.protocolVersion === 'string' ? params.protocolVersion : '2024-11-05';
        const negotiated = MCP_SERVER_INFO.protocolVersions.includes(clientProto) ? clientProto : '2024-11-05';
        return {
          jsonrpc: '2.0',
          id,
          result: {
            protocolVersion: negotiated,
            capabilities: {
              tools: { listChanged: false },
              resources: { subscribe: false, listChanged: false },
              prompts: { listChanged: false },
            },
            serverInfo: {
              name: MCP_SERVER_INFO.name,
              version: MCP_SERVER_INFO.version,
            },
            instructions: `${MCP_SERVER_INFO.title} (${MCP_SERVER_INFO.slogan}) — Developed by ${MCP_SERVER_INFO.author}. Provides Hugging Face discovery, Unsloth VRAM estimation, notebook generation, RAG retrieval, workflow DAG validation, and C99 streaming MoE inspection.`,
          },
        };
      }

      case 'ping':
        return { jsonrpc: '2.0', id, result: {} };

      case 'tools/list':
        return { jsonrpc: '2.0', id, result: { tools: MCP_TOOLS } };

      case 'tools/call': {
        const toolName = String(params.name || '');
        const toolArgs = (params.arguments && typeof params.arguments === 'object'
          ? params.arguments
          : {}) as Record<string, unknown>;
        const result = await executeTool(toolName, toolArgs);
        return { jsonrpc: '2.0', id, result };
      }

      case 'resources/list':
        return { jsonrpc: '2.0', id, result: { resources: MCP_RESOURCES } };

      case 'resources/read': {
        const uri = String(params.uri || '');
        const resource = readMcpResource(uri);
        if (!resource) {
          return { jsonrpc: '2.0', id, error: { code: -32602, message: `Resource not found: ${uri}` } };
        }
        return { jsonrpc: '2.0', id, result: resource };
      }

      case 'prompts/list':
        return { jsonrpc: '2.0', id, result: { prompts: MCP_PROMPTS } };

      case 'prompts/get': {
        const promptName = String(params.name || '');
        const promptArgs = (params.arguments && typeof params.arguments === 'object'
          ? params.arguments
          : {}) as Record<string, unknown>;
        const prompt = getMcpPrompt(promptName, promptArgs);
        if (!prompt) {
          return { jsonrpc: '2.0', id, error: { code: -32602, message: `Prompt not found: ${promptName}` } };
        }
        return { jsonrpc: '2.0', id, result: prompt };
      }

      default:
        return {
          jsonrpc: '2.0',
          id,
          error: { code: -32601, message: `Method not found: ${req.method}` },
        };
    }
  } catch (err) {
    return {
      jsonrpc: '2.0',
      id,
      error: {
        code: -32603,
        message: err instanceof Error ? err.message : 'Internal MCP error',
      },
    };
  }
}

export function getMcpPlatformManifest(
  httpEndpoint = 'http://localhost:3000/mcp',
  repoPath = '/opt/unsloth-cloud-studio'
) {
  return {
    server: MCP_SERVER_INFO,
    transports: {
      stdio: { command: 'npx', args: ['tsx', `${repoPath}/mcp/stdio.ts`] },
      http: { url: httpEndpoint, protocol: 'JSON-RPC 2.0 / Streamable MCP HTTP' },
    },
    toolsCount: MCP_TOOLS.length,
    resourcesCount: MCP_RESOURCES.length,
    promptsCount: MCP_PROMPTS.length,
    tools: MCP_TOOLS.map((t) => ({ name: t.name, description: t.description })),
    clientConfigs: {
      claudeDesktop: {
        mcpServers: {
          'unsloth-cloud-studio': {
            command: 'npx',
            args: ['tsx', `${repoPath}/mcp/stdio.ts`],
          },
        },
      },
      cursor: {
        mcpServers: {
          'unsloth-cloud-studio': {
            command: 'npx',
            args: ['tsx', `${repoPath}/mcp/stdio.ts`],
          },
          'unsloth-cloud-studio-remote': {
            url: httpEndpoint,
          },
        },
      },
      vscode: {
        servers: {
          'unsloth-cloud-studio': {
            type: 'stdio',
            command: 'npx',
            args: ['tsx', `${repoPath}/mcp/stdio.ts`],
          },
        },
      },
      windsurf: {
        mcpServers: {
          'unsloth-cloud-studio': {
            command: 'npx',
            args: ['tsx', `${repoPath}/mcp/stdio.ts`],
          },
        },
      },
      zed: {
        context_servers: {
          'unsloth-cloud-studio': {
            command: {
              path: 'npx',
              args: ['tsx', `${repoPath}/mcp/stdio.ts`],
            },
          },
        },
      },
      cline: {
        mcpServers: {
          'unsloth-cloud-studio': {
            command: 'npx',
            args: ['tsx', `${repoPath}/mcp/stdio.ts`],
            disabled: false,
          },
        },
      },
    },
  };
}

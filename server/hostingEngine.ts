import crypto from 'node:crypto';
import os from 'node:os';
import type { DeploymentLifecycleState, InferenceEngineId } from '../src/types.ts';

export interface EngineSpec {
  id: InferenceEngineId;
  name: string;
  supportedFormats: string[];
  isolationNote: string;
  bestFor: string;
  requiresGpu: boolean;
}

export const INFERENCE_ENGINES: EngineSpec[] = [
  {
    id: 'unsloth',
    name: 'Unsloth Inference',
    supportedFormats: ['LoRA Adapter', 'Merged 16-bit', 'Safetensors'],
    isolationNote: 'Isolated Python venv (unsloth + torch + transformers).',
    bestFor: 'Fast inference right after QLoRA/LoRA fine-tuning in Colab/Kaggle.',
    requiresGpu: true,
  },
  {
    id: 'vllm',
    name: 'vLLM',
    supportedFormats: ['Merged 16-bit', 'Safetensors', 'LoRA Adapter'],
    isolationNote: 'Dedicated container/venv with CUDA-matched vllm build.',
    bestFor: 'High-throughput OpenAI-compatible GPU serving with PagedAttention.',
    requiresGpu: true,
  },
  {
    id: 'sglang',
    name: 'SGLang',
    supportedFormats: ['Merged 16-bit', 'Safetensors'],
    isolationNote: 'Dedicated CUDA runtime venv (sglang[all]).',
    bestFor: 'Structured JSON decoding and prefix-cached multi-turn workloads.',
    requiresGpu: true,
  },
  {
    id: 'llama.cpp',
    name: 'llama.cpp',
    supportedFormats: ['GGUF Q4_K_M', 'GGUF'],
    isolationNote: 'Standalone C++ binary (llama-server), zero Python ML deps.',
    bestFor: 'Free/local CPU, Apple Silicon, or low-VRAM GPU deployment.',
    requiresGpu: false,
  },
  {
    id: 'ollama',
    name: 'Ollama',
    supportedFormats: ['GGUF Q4_K_M', 'GGUF'],
    isolationNote: 'External local daemon managing Modelfile layers.',
    bestFor: 'Simple developer desktop serving via localhost:11434/v1.',
    requiresGpu: false,
  },
  {
    id: 'transformers',
    name: 'Transformers',
    supportedFormats: ['LoRA Adapter', 'Merged 16-bit', 'Safetensors'],
    isolationNote: 'Isolated Python venv (transformers + peft + accelerate).',
    bestFor: 'Broadest architecture compatibility for research/debugging.',
    requiresGpu: false,
  },
  {
    id: 'kimi-k3-in-c',
    name: 'kimi-k3-in-c (C99 SSD-Streaming QLoRA & MoE)',
    supportedFormats: ['.k3c Q4', 'MXFP4 Checkpoint', 'GGUF Q4_K_M', '4bit LoRA Adapter'],
    isolationNote:
      'Pure C99 zero-dependency binary (~35 KB) — SSD-Streamed QLoRA Training + Sparse/Dense Inference in <= 8 GB CPU RAM (no GPU required).',
    bestFor:
      'CPU-only QLoRA fine-tuning & inference for Small (1B–3B), Medium (7B–32B), Large (70B), and Trillion MoE (2.78T Kimi K3) models under <= 8 GB CPU RAM.',
    requiresGpu: false,
  },
];

// ---------- Deployment Lifecycle State Machine ----------
export const DEPLOYMENT_TRANSITIONS: Record<DeploymentLifecycleState, DeploymentLifecycleState[]> = {
  CREATED: ['VALIDATING', 'STOPPED', 'FAILED'],
  VALIDATING: ['PROVISIONING', 'FAILED', 'STOPPED'],
  PROVISIONING: ['STARTING', 'FAILED', 'STOPPED'],
  STARTING: ['HEALTH_CHECK', 'FAILED', 'STOPPED'],
  HEALTH_CHECK: ['READY', 'DEGRADED', 'FAILED', 'STOPPED'],
  READY: ['DEGRADED', 'HEALTH_CHECK', 'STOPPING', 'FAILED'],
  DEGRADED: ['HEALTH_CHECK', 'READY', 'STOPPING', 'FAILED'],
  STOPPING: ['STOPPED', 'FAILED'],
  STOPPED: ['VALIDATING', 'STARTING', 'HEALTH_CHECK'],
  FAILED: ['VALIDATING', 'STOPPED'],
};

export function validateDeploymentTransition(
  from: DeploymentLifecycleState,
  to: DeploymentLifecycleState,
  options?: { healthCheckPassed?: boolean }
): { allowed: boolean; reason?: string } {
  if (from === to) return { allowed: true };
  const allowed = DEPLOYMENT_TRANSITIONS[from] || [];
  if (!allowed.includes(to)) {
    return {
      allowed: false,
      reason: `Invalid deployment transition: ${from} -> ${to}.`,
    };
  }
  if (to === 'READY' && !options?.healthCheckPassed) {
    return {
      allowed: false,
      reason: 'A deployment can only transition to READY after a real health check succeeds.',
    };
  }
  return { allowed: true };
}

// ---------- Model Compatibility Engine (7 exact prompt verdicts) ----------
export type CompatibilityVerdict =
  | 'Compatible'
  | 'Compatible with limitations'
  | 'Requires conversion'
  | 'Requires a different inference engine'
  | 'Insufficient hardware'
  | 'Access permission required'
  | 'Unsupported';

export interface ModelCompatibilityInput {
  modelId: string;
  architecture?: string;
  paramsBillion: number;
  format: string;
  engine: InferenceEngineId;
  availableVramGb: number;
  gated?: boolean;
  hasHfToken?: boolean;
  license?: string;
}

export interface ModelCompatibilityReport {
  verdict: CompatibilityVerdict;
  recommendedEngine: InferenceEngineId;
  estVramGb: number;
  reasons: string[];
  licenseNotice: string;
}

export function checkModelHostingCompatibility(
  input: ModelCompatibilityInput
): ModelCompatibilityReport {
  const reasons: string[] = [];
  const p = Math.max(0.5, Number(input.paramsBillion || 7));
  const isGguf = input.format.toLowerCase().includes('gguf');
  const is4Bit =
    input.format.toLowerCase().includes('4bit') ||
    input.modelId.toLowerCase().includes('4bit') ||
    isGguf;
  const estVramGb = Number((p * (is4Bit ? 0.72 : 2.1) + 1.4).toFixed(1));
  const engineSpec = INFERENCE_ENGINES.find((e) => e.id === input.engine) || INFERENCE_ENGINES[0];

  const licenseNotice = input.license
    ? `License: ${input.license}. Verify commercial-use, attribution, and redistribution terms before deploying.`
    : 'License metadata unavailable — verify the official model card before redistribution or commercial use.';

  if (input.gated && !input.hasHfToken) {
    return {
      verdict: 'Access permission required',
      recommendedEngine: input.engine,
      estVramGb,
      reasons: ['Repository is gated on Hugging Face. Connect an authorized token and accept its license first.'],
      licenseNotice,
    };
  }

  if (input.engine === 'kimi-k3-in-c') {
    const isKimi = input.modelId.toLowerCase().includes('kimi') || p >= 500;
    const ssdNeededGb = Number((p * 0.5625 + 0.5).toFixed(1));
    const scaleTier =
      p <= 4 ? 'Small (1B–3B)' : p <= 35 ? 'Medium (7B–32B)' : p <= 120 ? 'Large (70B)' : 'Trillion-Scale MoE (2.78T)';
    return {
      verdict: 'Compatible with limitations',
      recommendedEngine: 'kimi-k3-in-c',
      estVramGb: 0,
      reasons: [
        `Supports both SSD-Streamed QLoRA CPU Training & Inference (<= 8 GB CPU RAM, No GPU Required) for ${scaleTier} models.`,
        isKimi
          ? 'Kimi K3 2.78T MoE: Streams 4-bit weights from NVMe SSD (~1.56 TB Q4 / ~1.7 TB free NVMe) with activation checkpointing & active LoRA blocks under <= 8 GB CPU RAM.'
          : `Requires packing "${input.modelId}" (~${p}B) to 4-bit .k3c SSD blocks (~${ssdNeededGb} GB disk) for bounded LRU CPU RAM streaming.`,
        'Trades step/token throughput (NVMe SSD streaming bandwidth) for zero-GPU feasibility inside <= 8 GB CPU RAM.',
      ],
      licenseNotice,
    };
  }

  const formatSupportedByEngine = engineSpec.supportedFormats.some((f) =>
    input.format.toLowerCase().includes(f.toLowerCase().split(' ')[0])
  );

  if (!formatSupportedByEngine) {
    const recommendedEngine: InferenceEngineId = isGguf ? 'llama.cpp' : 'vllm';
    return {
      verdict: isGguf ? 'Requires a different inference engine' : 'Requires conversion',
      recommendedEngine,
      estVramGb,
      reasons: [
        `Engine "${engineSpec.name}" expects [${engineSpec.supportedFormats.join(', ')}], not "${input.format}".`,
        isGguf
          ? 'Switch to llama.cpp or Ollama to run GGUF files.'
          : 'Export to GGUF Q4_K_M for llama.cpp/Ollama, or switch to vLLM/Transformers/Unsloth.',
      ],
      licenseNotice,
    };
  }

  if (engineSpec.requiresGpu && input.availableVramGb <= 0) {
    return {
      verdict: 'Insufficient hardware',
      recommendedEngine: isGguf ? 'llama.cpp' : 'ollama',
      estVramGb,
      reasons: [
        `Engine "${engineSpec.name}" requires CUDA GPU VRAM, but available VRAM reported is 0 GB.`,
        'Use Google Colab/Kaggle notebook inference or export GGUF for CPU llama.cpp.',
      ],
      licenseNotice,
    };
  }

  if (input.availableVramGb > 0 && estVramGb > input.availableVramGb * 0.92) {
    return {
      verdict: estVramGb > input.availableVramGb * 1.15 ? 'Insufficient hardware' : 'Compatible with limitations',
      recommendedEngine: isGguf ? 'llama.cpp' : 'unsloth',
      estVramGb,
      reasons: [
        `Estimated serving footprint (~${estVramGb} GB VRAM, estimate only) approaches or exceeds ${input.availableVramGb} GB VRAM.`,
        'Reduce context length or use 4-bit quantization / GGUF Q4_K_M offloading.',
      ],
      licenseNotice,
    };
  }

  reasons.push(
    `Estimated footprint ~${estVramGb} GB (estimate only).`,
    `Format "${input.format}" matches ${engineSpec.name}.`
  );
  return {
    verdict: 'Compatible',
    recommendedEngine: input.engine,
    estVramGb,
    reasons,
    licenseNotice,
  };
}

// ---------- Secure API Gateway Key Hashing ----------
export function generateGatewayApiKey(): { plaintext: string; keyPrefix: string; keyHash: string } {
  const secret = crypto.randomBytes(24).toString('hex');
  const plaintext = `ucs_live_${secret}`;
  return {
    plaintext,
    keyPrefix: `ucs_live_${secret.slice(0, 6)}••••${secret.slice(-4)}`,
    keyHash: hashGatewayApiKey(plaintext),
  };
}

export function hashGatewayApiKey(plaintext: string): string {
  return crypto.createHash('sha256').update(plaintext).digest('hex');
}

export function verifyGatewayApiKey(plaintext: string, storedHash: string): boolean {
  const candidate = hashGatewayApiKey(plaintext);
  const a = Buffer.from(candidate, 'hex');
  const b = Buffer.from(storedHash, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

// ---------- Real Host Resource Telemetry (Zero Fake GPU Numbers) ----------
export function getHostResourceSnapshot() {
  const totalRamGb = Number((os.totalmem() / (1024 ** 3)).toFixed(2));
  const freeRamGb = Number((os.freemem() / (1024 ** 3)).toFixed(2));
  const usedRamGb = Number((totalRamGb - freeRamGb).toFixed(2));
  return {
    cpuCores: os.cpus().length,
    loadAvg1m: Number(os.loadavg()[0].toFixed(2)),
    totalRamGb,
    usedRamGb,
    freeRamGb,
    gpuUtilization: 'Not available',
    gpuMemory: 'Not available',
    provenance: 'Measured Host OS (GPU Not available in CPU-only container)',
    timestamp: new Date().toISOString(),
  };
}

// ---------- Temporary Colab / Kaggle Inference Notebook Generator ----------
export function generateInferenceNotebook(params: {
  modelId: string;
  target: 'google-colab' | 'kaggle';
  maxSeqLength?: number;
  engine?: InferenceEngineId;
}): string {
  const maxSeq = params.maxSeqLength ?? 2048;
  const cells = [
    {
      cell_type: 'markdown',
      metadata: {},
      source: [
        `# Unsloth Cloud Studio — Temporary ${params.target === 'kaggle' ? 'Kaggle' : 'Google Colab'} Inference Notebook\n`,
        `\n`,
        `> **Notice:** Temporary notebook sessions disconnect automatically and do **not** provide persistent 24/7 hosting.\n`,
        `> Model: \`${params.modelId}\`\n`,
      ],
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: [
        `!pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"\n`,
        `import torch\n`,
        `print("CUDA available:", torch.cuda.is_available())\n`,
      ],
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: [
        `from unsloth import FastLanguageModel\n`,
        `model, tokenizer = FastLanguageModel.from_pretrained(\n`,
        `    model_name = ${JSON.stringify(params.modelId)},\n`,
        `    max_seq_length = ${maxSeq},\n`,
        `    load_in_4bit = True,\n`,
        `)\n`,
        `FastLanguageModel.for_inference(model)\n`,
      ],
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: [
        `messages = [{"role": "user", "content": "Explain price elasticity of demand concisely."}]\n`,
        `inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")\n`,
        `outputs = model.generate(input_ids=inputs, max_new_tokens=256, temperature=0.3)\n`,
        `print(tokenizer.decode(outputs[0], skip_special_tokens=True))\n`,
      ],
    },
  ];

  return JSON.stringify(
    {
      nbformat: 4,
      nbformat_minor: 5,
      metadata: {
        kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
        accelerator: 'GPU',
      },
      cells,
    },
    null,
    2
  );
}

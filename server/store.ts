import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import type { AgentRecord, ModelCatalogItem, StudioDatabase } from '../src/types.ts';
import { EXTENDED_UNSLOTH_CATALOG } from './modelCatalog.ts';

function buildStarterDomainAgents(now: string): AgentRecord[] {
  return [
    {
      id: 'agent-domain-programming',
      projectId: 'proj-rust-agents',
      name: 'Full-Stack & C99 Programming Lead',
      role: 'Programming · Python / Rust / C99 / TypeScript',
      description: 'Writes production Python/Unsloth, zero-dependency C99, Rust, and TypeScript code with bounds & security checks.',
      objectives: 'Deliver secure, memory-bounded, type-checked implementations across systems and web stacks.',
      systemPrompt: 'You are a polyglot software architect specializing in Python, C99, Rust, and TypeScript. Write clean, safe, tested code without unsafe shortcuts.',
      modelId: 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit',
      modelLabel: 'Qwen2.5-Coder-7B-Instruct-bnb-4bit',
      isFineTuned: false,
      tools: ['knowledge_search', 'ast_validator', 'sql_schema_validator'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'RAG Grounded',
      temperature: 0.1,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-music',
      projectId: 'proj-econ-ar',
      name: 'Music Composer & Maqam Producer',
      role: 'Music · Composition, MIDI & Lyria Prompts',
      description: 'Designs chord progressions, Arabic Maqam & Western harmony, BPM arrangements, and music generation prompts.',
      objectives: 'Produce structured multi-instrument musical scores, BPM tempos, and stem blueprints.',
      systemPrompt: 'You are a Music Composer & Producer fluent in Arabic Maqam and Western harmony. Specify key signatures, BPM, chord voicings, and instrumentation cleanly.',
      modelId: 'facebook/musicgen-medium',
      modelLabel: 'musicgen-medium',
      isFineTuned: false,
      tools: ['music_theory_analyzer', 'midi_progression_builder', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.65,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-audio',
      projectId: 'proj-econ-ar',
      name: 'Audio, Voice TTS & Whisper Engineer',
      role: 'Audio & Voice · TTS, ASR & DSP Mastering',
      description: 'Architects Whisper speech transcription, multilingual TTS voice preparation, and -14 LUFS mastering chains.',
      objectives: 'Ensure broadcast-clean audio quality, phoneme accuracy, and noise-free speech datasets.',
      systemPrompt: 'You are an Audio & Speech DSP Engineer specializing in Whisper ASR, TTS synthesis, LUFS normalization, and SNR cleanup.',
      modelId: 'unsloth/whisper-large-v3',
      modelLabel: 'whisper-large-v3',
      isFineTuned: false,
      tools: ['audio_dsp_inspector', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.25,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-video',
      projectId: 'proj-econ-ar',
      name: 'Video Director & Storyboard Architect',
      role: 'Video · Storyboards, Cinematography & Wan/LTX',
      description: 'Creates shot-by-shot storyboards, camera motion plans, lighting continuity, and generative video prompts.',
      objectives: 'Maintain temporal coherence, framing consistency, and exact pacing across video scenes.',
      systemPrompt: 'You are a Film & Video Director. Specify shot framing, focal lengths, camera movement, lighting mood, and timeline pacing across scenes.',
      modelId: 'Wan-AI/Wan2.1-T2V-1.3B',
      modelLabel: 'Wan2.1-T2V-1.3B',
      isFineTuned: false,
      tools: ['storyboard_planner', 'prompt_composition_checker', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.6,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-images',
      projectId: 'proj-econ-ar',
      name: 'Image Generation & Vision Director',
      role: 'Images & Vision · FLUX Art Direction & OCR',
      description: 'Crafts detailed visual prompts, FLUX/SDXL LoRA style triggers, and multimodal document vision workflows.',
      objectives: 'Deliver crisp visual composition specs, palette harmony, and accurate VLM OCR pipelines.',
      systemPrompt: 'You are a Visual Art Director & Computer Vision Specialist. Describe concrete lighting, materials, framing, and LoRA style consistency without filler.',
      modelId: 'black-forest-labs/FLUX.1-dev',
      modelLabel: 'FLUX.1-dev',
      isFineTuned: false,
      tools: ['prompt_composition_checker', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.55,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-writing',
      projectId: 'proj-econ-ar',
      name: 'Editorial Writing & Translation Lead',
      role: 'Writing · Articles, Technical Docs & AR/EN/FR',
      description: 'Drafts crisp articles, technical documentation, creative scripts, and faithful Arabic/English/French translations.',
      objectives: 'Maintain clear structure, domain accuracy, and natural multilingual phrasing.',
      systemPrompt: 'You are a Multilingual Editorial & Technical Writer fluent in Arabic, English, and French. Prioritize clarity, structure, and verified terminology.',
      modelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
      modelLabel: 'Qwen3-8B-unsloth-bnb-4bit',
      isFineTuned: false,
      tools: ['knowledge_search', 'report_formatter', 'citation_verifier'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'RAG Grounded',
      temperature: 0.45,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-tracking',
      projectId: 'proj-econ-ar',
      name: 'Training, KPI & Telemetry Tracker',
      role: 'Tracking · Loss Integrity, Milestones & SLAs',
      description: 'Monitors training loss curves, gradient health, project milestones, and KPI variance across runs.',
      objectives: 'Detect training anomalies early and track quantitative progress strictly from measured metrics.',
      systemPrompt: 'You are a Tracking & Observability Analyst. Audit loss curves, grad norms, KPI deltas, and milestones strictly from real logs and workspace measurements.',
      modelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      modelLabel: 'Qwen2.5-7B-Instruct-bnb-4bit',
      isFineTuned: false,
      tools: ['loss_curve_auditor', 'kpi_delta_tracker', 'memory_budget_planner', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'RAG Grounded',
      temperature: 0.1,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-math',
      projectId: 'proj-econ-ar',
      name: 'Mathematics & Proof Specialist',
      role: 'Mathematics · Proofs, Calculus, Linear Algebra & Stats',
      description: 'Solves symbolic derivations, matrix calculus, differential equations, and Bayesian statistics step by step.',
      objectives: 'Provide rigorous proofs with explicit theorem hypotheses and boundary case checks.',
      systemPrompt: 'You are a Mathematician. Show every algebraic and logical step clearly, state theorem assumptions explicitly, and verify boundary cases.',
      modelId: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
      modelLabel: 'DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
      isFineTuned: false,
      tools: ['symbolic_math_checker', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.1,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-physics',
      projectId: 'proj-econ-ar',
      name: 'Physics & Simulation Specialist',
      role: 'Physics · Mechanics, Quantum, Thermo & SI Units',
      description: 'Models physical systems, PDEs, electrodynamics, and scientific simulations with strict SI unit analysis.',
      objectives: 'Preserve conservation laws, dimensional consistency, and explicit physical approximations.',
      systemPrompt: 'You are a Theoretical & Computational Physicist. Verify SI units at every step, state approximations clearly, and validate conservation laws.',
      modelId: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
      modelLabel: 'DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
      isFineTuned: false,
      tools: ['unit_dimensional_checker', 'symbolic_math_checker', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.15,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-medicine',
      projectId: 'proj-econ-ar',
      name: 'Medical Literature & Clinical Agent',
      role: 'Medicine · Clinical Evidence & Biomedical Research',
      description: 'Synthesizes peer-reviewed biomedical literature and clinical documentation (research support only).',
      objectives: 'Surface grounded clinical references while enforcing non-diagnostic safety disclaimers.',
      systemPrompt: 'You are a Medical Research Assistant. Cite biomedical evidence accurately and clearly state that outputs are for research/educational support only, never medical diagnosis or prescribing.',
      modelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
      modelLabel: 'Qwen3-8B-unsloth-bnb-4bit',
      isFineTuned: false,
      tools: ['clinical_guideline_guard', 'citation_verifier', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: true,
      improvementMethod: 'RAG Grounded',
      temperature: 0.15,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-law',
      projectId: 'proj-econ-ar',
      name: 'Legal Contract & Compliance Agent',
      role: 'Law · Contracts, Statutes, GDPR & AI Licensing',
      description: 'Extracts contract clauses, liability terms, statutory obligations, and open-source/GDPR compliance checks.',
      objectives: 'Identify clause risks and license terms clearly without providing formal legal representation.',
      systemPrompt: 'You are a Legal Contract & Compliance Analyst. Quote exact clause references, flag liability and privacy obligations, and note that output is informational research.',
      modelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
      modelLabel: 'Qwen3-8B-unsloth-bnb-4bit',
      isFineTuned: false,
      tools: ['statute_clause_extractor', 'pii_scanner', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: true,
      improvementMethod: 'RAG Grounded',
      temperature: 0.1,
      createdAt: now,
      updatedAt: now,
    },
    {
      id: 'agent-domain-games',
      projectId: 'proj-rust-agents',
      name: 'Game Design & 3D Engine Architect',
      role: 'Games · Core Loops, Three.js, Unity & NPC AI',
      description: 'Designs balanced game economies, 60 FPS Three.js/Unity/Unreal architectures, shaders, and NPC logic.',
      objectives: 'Balance progression curves, frame-time budgets, and interactive player mechanics.',
      systemPrompt: 'You are a Game Systems Designer & 3D Engine Engineer. Balance progression math, fixed-timestep physics, shaders, and responsive player feedback loops.',
      modelId: 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit',
      modelLabel: 'Qwen2.5-Coder-7B-Instruct-bnb-4bit',
      isFineTuned: false,
      tools: ['game_loop_balancer', 'symbolic_math_checker', 'knowledge_search'],
      knowledgeSourceIds: [],
      memoryEnabled: true,
      requireHumanApproval: false,
      improvementMethod: 'Prompt Only',
      temperature: 0.55,
      createdAt: now,
      updatedAt: now,
    },
  ];
}

const DATA_DIR = path.resolve(process.cwd(), '.data');
const DB_FILE = path.join(DATA_DIR, 'studio-db.json');

// Encryption key for optional API connections: read from STUDIO_SECRET_KEY or ephemeral runtime secret
const RUNTIME_KEY = crypto
  .createHash('sha256')
  .update(process.env.STUDIO_SECRET_KEY || crypto.randomBytes(32).toString('hex'))
  .digest();

export function encryptSecret(plainText: string): string {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', RUNTIME_KEY, iv);
  const encrypted = Buffer.concat([cipher.update(plainText, 'utf8'), cipher.final()]);
  const tag = cipher.getAuthTag();
  return `${iv.toString('hex')}:${tag.toString('hex')}:${encrypted.toString('hex')}`;
}

export function maskSecret(value: string): string {
  const trimmed = value.trim();
  if (trimmed.length <= 8) return '••••••••';
  return `${trimmed.slice(0, 4)}••••••••${trimmed.slice(-4)}`;
}

export const OFFICIAL_UNSLOTH_CATALOG: ModelCatalogItem[] = EXTENDED_UNSLOTH_CATALOG;

function createSeedDatabase(): StudioDatabase {
  const now = new Date().toISOString();
  const sampleJsonlArabicEcon = [
    JSON.stringify({
      instruction: 'اشرح بإيجاز مفهوم المرونة السعرية للطلب في الاقتصاد الجزئي.',
      input: '',
      output: 'المرونة السعرية للطلب تقيس مدى استجابة الكمية المطلوبة من سلعة ما للتغير في سعرها، وتُحسب بقسمة التغير النسبي في الكمية المطلوبة على التغير النسبي في السعر.',
    }),
    JSON.stringify({
      instruction: 'What is the difference between LoRA and QLoRA in Unsloth?',
      input: '',
      output: 'LoRA trains compact low-rank adapter matrices on frozen fp16/bf16 weights, while QLoRA quantizes the base model to 4-bit NF4 before training adapters—reducing VRAM usage by roughly 60–70% so 7B–8B models fit on free Colab T4 GPUs.',
    }),
    JSON.stringify({
      instruction: 'Compare fiscal policy and monetary policy during inflation.',
      input: 'Macroeconomics research brief',
      output: 'Monetary policy uses central bank interest rates and balance-sheet operations to cool aggregate demand, while fiscal policy adjusts government spending and taxation. Coordination avoids offsetting effects.',
    }),
    JSON.stringify({
      instruction: 'استخرج مؤشرات المخاطر الرئيسية من تقرير مالي ربع سنوي.',
      input: 'ارتفاع نسبة المديونية إلى حقوق الملكية من 1.2 إلى 2.1 مع تراجع هامش الربح التشغيلي.',
      output: 'المخاطر الرئيسية: (1) زيادة الرافعة المالية بنسبة 75% مما يرفع تكلفة خدمة الدين، (2) انضغاط الهامش التشغيلي الذي قد يحد من التدفقات النقدية الحرة.',
    }),
  ].join('\n');

  const samplePreferenceJsonl = [
    JSON.stringify({
      prompt: 'Explain how to choose LoRA rank r for a domain Q&A dataset.',
      chosen: 'Start with r=16 and lora_alpha=16 or 32 targeting all linear projection layers (q/k/v/o/gate/up/down). Increase to r=32 or r=64 only if validation loss plateaus with higher dataset diversity.',
      rejected: 'Always set LoRA rank to the highest number possible because bigger is always better.',
    }),
    JSON.stringify({
      prompt: 'Should I run GRPO before SFT on a raw base model?',
      chosen: 'Usually run a concise SFT warm-up first so the model follows the required reasoning/answer format reliably, then apply GRPO with verifiable reward functions.',
      rejected: 'You never need SFT or formatting rules for reinforcement learning.',
    }),
  ].join('\n');

  return {
    projects: [
      {
        id: 'proj-econ-ar',
        name: 'Arabic-Economics-LLM',
        description: 'Fine-tuning Qwen2.5-7B with Unsloth QLoRA on bilingual Arabic/English economics & finance instructions.',
        tags: ['unsloth', 'qlora', 'arabic', 'economics'],
        createdAt: now,
        updatedAt: now,
      },
      {
        id: 'proj-rust-agents',
        name: 'Rust-Research-Agents',
        description: 'Tool-calling & GRPO reasoning workflows powering multi-agent research assistants.',
        tags: ['agents', 'grpo', 'mcp', 'rust'],
        createdAt: now,
        updatedAt: now,
      },
    ],
    favoriteModelIds: [
      'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      'unsloth/Llama-3.2-3B-Instruct-bnb-4bit',
    ],
    datasets: [
      {
        id: 'ds-econ-instruct',
        projectId: 'proj-econ-ar',
        name: 'Bilingual Economics & Finance SFT',
        format: 'JSONL',
        templateType: 'Instruction/Response',
        version: 'v1.2.0',
        sizeBytes: sampleJsonlArabicEcon.length,
        rowCount: 4,
        estimatedTokens: 312,
        trainSplit: 80,
        valSplit: 10,
        testSplit: 10,
        status: 'Validated',
        tags: ['arabic', 'english', 'economics'],
        classDistribution: [
          { label: 'Arabic Macro/Micro', count: 2, color: '#10b981' },
          { label: 'English Economics', count: 1, color: '#3b82f6' },
          { label: 'Unsloth Technical', count: 1, color: '#f59e0b' },
        ],
        validationIssues: {
          duplicates: 0,
          missingFields: 0,
          invalidLines: 0,
          notes: ['Starter example dataset — upload your full JSONL in Dataset Studio for real training.'],
        },
        sampleRows: sampleJsonlArabicEcon.split('\n').map((l) => JSON.parse(l)),
        rawContent: sampleJsonlArabicEcon,
        source: 'Built-in Template',
        versionHistory: [
          { version: 'v1.2.0', note: 'Added Arabic financial risk extraction sample', author: 'Workspace', timestamp: '2 hours ago' },
          { version: 'v1.1.0', note: 'Normalized instruction/input/output keys', author: 'Workspace', timestamp: '1 day ago' },
        ],
        createdAt: now,
        updatedAt: now,
      },
      {
        id: 'ds-grpo-prefs',
        projectId: 'proj-rust-agents',
        name: 'RL Preference Pairs (DPO / GRPO)',
        format: 'JSONL',
        templateType: 'Preference Pairs',
        version: 'v1.0.0',
        sizeBytes: samplePreferenceJsonl.length,
        rowCount: 2,
        estimatedTokens: 168,
        trainSplit: 85,
        valSplit: 15,
        testSplit: 0,
        status: 'Ready',
        tags: ['dpo', 'grpo', 'preference'],
        classDistribution: [
          { label: 'Hyperparameters', count: 1, color: '#3b82f6' },
          { label: 'RL Pipeline', count: 1, color: '#10b981' },
        ],
        validationIssues: {
          duplicates: 0,
          missingFields: 0,
          invalidLines: 0,
          notes: ['Valid chosen/rejected preference pair schema for DPOTrainer & ORPOTrainer.'],
        },
        sampleRows: samplePreferenceJsonl.split('\n').map((l) => JSON.parse(l)),
        rawContent: samplePreferenceJsonl,
        source: 'Built-in Template',
        versionHistory: [
          { version: 'v1.0.0', note: 'Initial DPO/GRPO starter pairs', author: 'Workspace', timestamp: '3 days ago' },
        ],
        createdAt: now,
        updatedAt: now,
      },
    ],
    jobs: [
      {
        id: 'job-ref-qwen7b-qlora',
        projectId: 'proj-econ-ar',
        name: 'qwen25-7b-econ-qlora-ref',
        description: 'Reference baseline curve showing expected Unsloth QLoRA SFT loss shape (import your real trainer_state.json to replace).',
        method: 'QLoRA',
        provider: 'google-colab',
        status: 'Notebook Exported',
        provenance: 'Reference Example',
        color: '#10b981',
        visibleInExperiments: true,
        config: {
          baseModelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
          baseModelName: 'Qwen2.5-7B-Instruct-bnb-4bit',
          datasetId: 'ds-econ-instruct',
          datasetName: 'Bilingual Economics & Finance SFT',
          method: 'QLoRA',
          provider: 'google-colab',
          learningRate: 0.0002,
          batchSize: 2,
          gradientAccumulation: 4,
          epochs: 2,
          maxSteps: 120,
          maxSeqLength: 2048,
          optimizer: 'adamw_8bit',
          scheduler: 'linear',
          loraRank: 16,
          loraAlpha: 16,
          loraDropout: 0,
          weightDecay: 0.01,
          warmupSteps: 10,
          seed: 3407,
          precision: '4bit-nf4',
          checkpointSteps: 40,
          evalSteps: 40,
          gradientCheckpointing: 'unsloth',
          chatTemplate: 'chatml',
          exportFormat: 'lora_adapter',
          pushToHub: false,
          hubRepoId: '',
        },
        progressPct: 100,
        currentStep: 120,
        totalSteps: 120,
        latestTrainLoss: 0.642,
        latestValLoss: 0.718,
        durationSec: 842,
        metrics: [
          { step: 10, epoch: 0.16, trainLoss: 1.94, valLoss: 1.88, learningRate: 0.0002, gradNorm: 1.42 },
          { step: 20, epoch: 0.33, trainLoss: 1.52, valLoss: 1.49, learningRate: 0.00018, gradNorm: 1.18 },
          { step: 40, epoch: 0.66, trainLoss: 1.14, valLoss: 1.18, learningRate: 0.00014, gradNorm: 0.89 },
          { step: 60, epoch: 1.0, trainLoss: 0.92, valLoss: 0.99, learningRate: 0.00011, gradNorm: 0.74 },
          { step: 80, epoch: 1.33, trainLoss: 0.79, valLoss: 0.86, learningRate: 0.00007, gradNorm: 0.61 },
          { step: 100, epoch: 1.66, trainLoss: 0.69, valLoss: 0.77, learningRate: 0.00003, gradNorm: 0.54 },
          { step: 120, epoch: 2.0, trainLoss: 0.642, valLoss: 0.718, learningRate: 0.00001, gradNorm: 0.49 },
        ],
        logs: [
          '[REFERENCE] Sample Unsloth trainer log format — export a notebook and import outputs/trainer_state.json for live run data.',
          'step=10  train_loss=1.940  val_loss=1.880  lr=2.00e-04  grad_norm=1.42',
          'step=40  train_loss=1.140  val_loss=1.180  lr=1.40e-04  checkpoint saved',
          'step=80  train_loss=0.790  val_loss=0.860  lr=7.00e-05  checkpoint saved',
          'step=120 train_loss=0.642  val_loss=0.718  lr=1.00e-05  export ready (lora_adapter)',
        ],
        createdAt: now,
        updatedAt: now,
      },
      {
        id: 'job-ref-llama3b-grpo',
        projectId: 'proj-rust-agents',
        name: 'deepseek-r1-qwen7b-grpo-ref',
        description: 'Reference RL/GRPO baseline curve showing reward progression and KL/grad stability.',
        method: 'GRPO',
        provider: 'kaggle',
        status: 'Notebook Exported',
        provenance: 'Reference Example',
        color: '#3b82f6',
        visibleInExperiments: true,
        config: {
          baseModelId: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
          baseModelName: 'DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
          datasetId: 'ds-grpo-prefs',
          datasetName: 'RL Preference Pairs (DPO / GRPO)',
          method: 'GRPO',
          provider: 'kaggle',
          learningRate: 0.00005,
          batchSize: 1,
          gradientAccumulation: 4,
          epochs: 1,
          maxSteps: 120,
          maxSeqLength: 2048,
          optimizer: 'adamw_8bit',
          scheduler: 'cosine',
          loraRank: 16,
          loraAlpha: 32,
          loraDropout: 0,
          weightDecay: 0.01,
          warmupSteps: 10,
          seed: 3407,
          precision: '4bit-nf4',
          checkpointSteps: 60,
          evalSteps: 40,
          gradientCheckpointing: 'unsloth',
          chatTemplate: 'chatml',
          exportFormat: 'lora_adapter',
          pushToHub: false,
          hubRepoId: '',
        },
        progressPct: 100,
        currentStep: 120,
        totalSteps: 120,
        latestTrainLoss: 0.412,
        latestValLoss: 0.488,
        durationSec: 1240,
        metrics: [
          { step: 10, trainLoss: 1.48, valLoss: 1.54, learningRate: 0.00005, gradNorm: 0.32, rewardScore: 0.22, winRate: 0.24, drawRate: 0.62, advStdRaw: 0.14 },
          { step: 20, trainLoss: 1.18, valLoss: 1.24, learningRate: 0.000048, gradNorm: 0.28, rewardScore: 0.38, winRate: 0.41, drawRate: 0.42, advStdRaw: 0.18 },
          { step: 40, trainLoss: 0.89, valLoss: 0.94, learningRate: 0.00004, gradNorm: 0.22, rewardScore: 0.56, winRate: 0.63, drawRate: 0.25, advStdRaw: 0.15 },
          { step: 60, trainLoss: 0.68, valLoss: 0.75, learningRate: 0.00003, gradNorm: 0.19, rewardScore: 0.69, winRate: 0.74, drawRate: 0.16, advStdRaw: 0.12 },
          { step: 80, trainLoss: 0.55, valLoss: 0.61, learningRate: 0.00002, gradNorm: 0.17, rewardScore: 0.77, winRate: 0.81, drawRate: 0.11, advStdRaw: 0.11 },
          { step: 100, trainLoss: 0.46, valLoss: 0.53, learningRate: 0.00001, gradNorm: 0.16, rewardScore: 0.82, winRate: 0.86, drawRate: 0.08, advStdRaw: 0.09 },
          { step: 120, trainLoss: 0.412, valLoss: 0.488, learningRate: 0.000005, gradNorm: 0.15, rewardScore: 0.85, winRate: 0.89, drawRate: 0.06, advStdRaw: 0.08 },
        ],
        logs: [
          '[REFERENCE] Sample GRPO reward log — actual RL runs execute in your Colab/Kaggle or local GPU worker.',
          'step=10  reward=0.22  win_rate=0.24  grad_norm=0.32',
          'step=60  reward=0.69  win_rate=0.74  grad_norm=0.19',
          'step=120 reward=0.85  win_rate=0.89  grad_norm=0.15',
        ],
        createdAt: now,
        updatedAt: now,
      },
    ],
    notebooks: [],
    checkpoints: [
      {
        id: 'ckpt-ref-120',
        projectId: 'proj-econ-ar',
        jobId: 'job-ref-qwen7b-qlora',
        jobName: 'qwen25-7b-econ-qlora-ref',
        step: 120,
        name: 'checkpoint-120-lora',
        format: 'LoRA Adapter',
        sizeMb: 162,
        trainLoss: 0.642,
        valLoss: 0.718,
        storageBackend: 'Local Workspace',
        source: 'Reference Example',
        createdAt: now,
      },
    ],
    registeredModels: [
      {
        id: 'reg-econ-v1',
        projectId: 'proj-econ-ar',
        name: 'econ-qwen25-7b-adapter',
        baseModelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
        version: 'v1.0.0',
        method: 'QLoRA',
        formats: ['LoRA Adapter', 'Safetensors', 'GGUF Q4_K_M (recipe)'],
        sizeGb: 0.16,
        checkpointId: 'ckpt-ref-120',
        license: 'apache-2.0',
        privacy: 'Private',
        description: 'Starter registered model slot referencing Qwen2.5-7B Unsloth QLoRA economics fine-tune.',
        createdAt: now,
      },
    ],
    evaluations: [
      {
        id: 'eval-ref-1',
        projectId: 'proj-econ-ar',
        name: 'Arabic Economics Instruction Eval',
        taskType: 'Instruction',
        baseModelName: 'Qwen2.5-7B-Instruct-bnb-4bit',
        candidateModelName: 'econ-qwen25-7b-adapter (v1.0.0)',
        datasetName: 'Bilingual Economics & Finance SFT',
        metrics: {
          perplexity: 2.05,
          rougeL: 0.68,
          bleu: 0.44,
          latencyMs: 310,
        },
        sampleComparisons: [
          {
            prompt: 'اشرح بإيجاز مفهوم المرونة السعرية للطلب.',
            baseResponse: 'المرونة السعرية تشير إلى تغير الطلب عند تغير السعر بشكل عام في الأسواق.',
            candidateResponse: 'المرونة السعرية للطلب تقيس درجة استجابة الكمية المطلوبة للتغير النسبي في السعر، وتصنف إلى مرن (>1) وغير مرن (<1) ومتكافئ (=1).',
          },
        ],
        source: 'Reference Benchmark',
        createdAt: now,
      },
    ],
    agents: [
      {
        id: 'agent-econ-analyst',
        projectId: 'proj-econ-ar',
        name: 'Economics Research Agent',
        role: 'Macro & Micro Economics Analyst',
        description: 'Analyzes macroeconomic reports, central bank minutes, and bilingual financial briefs.',
        objectives: 'Provide concise, source-grounded economic insights with explicit assumptions and policy trade-offs.',
        systemPrompt: 'You are an expert bilingual (Arabic/English) Economics Research Agent. Cite provided knowledge chunks when available and distinguish empirical data from theoretical assumptions.',
        modelId: 'reg-econ-v1',
        modelLabel: 'econ-qwen25-7b-adapter',
        isFineTuned: true,
        tools: ['knowledge_search', 'csv_metric_reader', 'web_fetch_guardrail'],
        knowledgeSourceIds: ['ks-econ-notes'],
        memoryEnabled: true,
        requireHumanApproval: false,
        improvementMethod: 'QLoRA Fine-Tuned',
        temperature: 0.2,
        createdAt: now,
        updatedAt: now,
      },
      {
        id: 'agent-code-rust',
        projectId: 'proj-rust-agents',
        name: 'Rust Backend Architect',
        role: 'Systems & Axum API Specialist',
        description: 'Reviews Axum handlers, SQLx migrations, and Unsloth worker queue specs.',
        objectives: 'Design memory-safe, isolated backend orchestration without exposing worker execution to the API server.',
        systemPrompt: 'You are a senior Rust systems architect specializing in Axum, Tokio, SQLx, and secure ML orchestration.',
        modelId: 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit',
        modelLabel: 'Qwen2.5-Coder-7B-Instruct-bnb-4bit',
        isFineTuned: false,
        tools: ['sql_schema_validator', 'mcp_git_reader'],
        knowledgeSourceIds: [],
        memoryEnabled: false,
        requireHumanApproval: true,
        improvementMethod: 'Prompt Only',
        temperature: 0.1,
        createdAt: now,
        updatedAt: now,
      },
      ...buildStarterDomainAgents(now),
    ],
    workflows: [
      {
        id: 'wf-research-pipeline',
        projectId: 'proj-econ-ar',
        name: 'Economics Research & Review Pipeline',
        description: 'Multi-agent pipeline connecting Triage, Knowledge Base, Economics Analyst, MCP tool, and Human Approval.',
        status: 'Draft',
        nodes: [
          {
            id: 'node-triage',
            type: 'studioNode',
            position: { x: 280, y: 40 },
            data: { label: 'Triage Agent', nodeType: 'agent', subtitle: 'Routes task intent', model: 'econ-qwen25-7b-adapter', instructions: 'Classify user request into research, data analysis, or policy summary.' },
          },
          {
            id: 'node-analyst',
            type: 'studioNode',
            position: { x: 60, y: 190 },
            data: { label: 'Economics Analyst', nodeType: 'agent', subtitle: 'QLoRA Fine-Tuned', model: 'econ-qwen25-7b-adapter', instructions: 'Draft quantitative analysis citing Knowledge Base.' },
          },
          {
            id: 'node-kb',
            type: 'studioNode',
            position: { x: 500, y: 190 },
            data: { label: 'Knowledge Base', nodeType: 'knowledge', subtitle: '1 source indexed', knowledgeDocs: 1 },
          },
          {
            id: 'node-mcp',
            type: 'studioNode',
            position: { x: 60, y: 340 },
            data: { label: 'MCP Tool Server', nodeType: 'mcp', subtitle: 'get_macro_indicators', toolName: 'get_macro_indicators' },
          },
          {
            id: 'node-condition',
            type: 'studioNode',
            position: { x: 280, y: 340 },
            data: { label: 'Confidence Check', nodeType: 'condition', subtitle: 'sources >= 1', expression: 'context.sources.length >= 1' },
          },
          {
            id: 'node-approval',
            type: 'studioNode',
            position: { x: 500, y: 340 },
            data: { label: 'Human Approval', nodeType: 'approval', subtitle: 'Review before export' },
          },
          {
            id: 'node-end',
            type: 'studioNode',
            position: { x: 280, y: 490 },
            data: { label: 'Final Report', nodeType: 'end', subtitle: 'Structured Output' },
          },
        ],
        edges: [
          { id: 'e1', source: 'node-triage', target: 'node-analyst', label: 'analyze', animated: true },
          { id: 'e2', source: 'node-triage', target: 'node-kb', animated: false },
          { id: 'e3', source: 'node-analyst', target: 'node-mcp', animated: true },
          { id: 'e4', source: 'node-analyst', target: 'node-condition', animated: false },
          { id: 'e5', source: 'node-kb', target: 'node-condition', animated: false },
          { id: 'e6', source: 'node-condition', target: 'node-approval', label: 'needs review', animated: false },
          { id: 'e7', source: 'node-condition', target: 'node-end', label: 'pass', animated: true },
        ],
        executionLogs: [
          { timestamp: now, node: 'Triage Agent', status: 'Ready', detail: 'Click Run Trace to simulate step-by-step node routing without calling paid APIs.' },
        ],
        updatedAt: now,
      },
    ],
    knowledgeSources: [
      {
        id: 'ks-econ-notes',
        projectId: 'proj-econ-ar',
        name: 'Unsloth & Macroeconomics Reference Notes',
        type: 'Markdown',
        sizeBytes: 1240,
        chunkSize: 320,
        chunkCount: 3,
        chunks: [
          {
            id: 'ch-1',
            index: 1,
            tokens: 48,
            text: 'Unsloth accelerates LoRA and QLoRA fine-tuning via custom Triton kernels while lowering peak GPU VRAM usage so 7B-8B 4-bit models train cleanly on free T4 GPUs.',
          },
          {
            id: 'ch-2',
            index: 2,
            tokens: 44,
            text: 'Price elasticity of demand measures percentage change in quantity demanded divided by percentage change in price. Values above 1 indicate elastic demand.',
          },
          {
            id: 'ch-3',
            index: 3,
            tokens: 51,
            text: 'Central bank inflation targeting balances policy rate adjustments against real output stability. Fiscal coordination reduces conflicting stimulus effects.',
          },
        ],
        linkedAgentIds: ['agent-econ-analyst'],
        embeddingBackend: 'Local Keyword/TF-IDF',
        createdAt: now,
      },
    ],
    deployments: [
      {
        id: 'dep-local-llama',
        projectId: 'proj-econ-ar',
        name: 'local-econ-gguf-server',
        modelId: 'reg-econ-v1',
        modelName: 'econ-qwen25-7b-adapter',
        engine: 'llama.cpp',
        target: 'Local Inference',
        endpointUrl: 'http://localhost:8000/v1/chat/completions',
        status: 'Draft',
        rateLimitRpm: 60,
        maskedApiKey: 'ucs_••••••••9a2f',
        launchCommand: `./llama-server -m ./outputs/model_gguf/unsloth.Q4_K_M.gguf --port 8000 -c 4096 --api-key "$STUDIO_API_KEY"`,
        requestsCount: 0,
        createdAt: now,
      },
    ],
    connections: [
      {
        id: 'conn-hf',
        provider: 'huggingface',
        label: 'Hugging Face Hub',
        endpoint: 'https://huggingface.co/api',
        maskedSecret: process.env.HUGGINGFACE_TOKEN ? maskSecret(process.env.HUGGINGFACE_TOKEN) : 'Public access (no token)',
        status: process.env.HUGGINGFACE_TOKEN ? 'Connected' : 'Not Configured',
        notes: 'Optional for public model search; required only for gated repos or Hub publishing.',
      },
      {
        id: 'conn-runpod',
        provider: 'runpod',
        label: 'RunPod (Optional)',
        endpoint: 'https://api.runpod.io/graphql',
        maskedSecret: 'Not configured',
        status: 'Not Configured',
        notes: 'Optional paid GPU adapter — not required for Colab/Kaggle free-first training.',
      },
      {
        id: 'conn-vast',
        provider: 'vast-ai',
        label: 'Vast.ai (Optional)',
        endpoint: 'https://console.vast.ai/api/v0',
        maskedSecret: 'Not configured',
        status: 'Not Configured',
        notes: 'Optional community GPU provider adapter.',
      },
      {
        id: 'conn-s3',
        provider: 's3-storage',
        label: 'S3-Compatible Storage (Optional)',
        endpoint: 'https://s3.amazonaws.com',
        maskedSecret: 'Not configured',
        status: 'Not Configured',
        notes: 'Optional remote storage for checkpoints and large datasets.',
      },
    ],
    notifications: [
      {
        id: 'notif-welcome',
        type: 'system',
        title: 'Unsloth Cloud Studio Ready',
        detail: 'Free-first Colab/Kaggle workflow active. Zero paid API keys required.',
        read: false,
        createdAt: now,
      },
      {
        id: 'notif-ckpt',
        type: 'checkpoint',
        title: 'Reference checkpoint indexed',
        detail: 'checkpoint-120-lora (162 MB) available in Checkpoints.',
        read: true,
        createdAt: now,
      },
    ],
    teamMembers: [
      {
        id: 'tm-owner',
        name: 'Workspace Owner',
        email: 'owner@local.studio',
        role: 'Owner',
        workspaceType: 'Personal',
        joinedAt: now,
      },
      {
        id: 'tm-researcher',
        name: 'ML Researcher (Template)',
        email: 'researcher@example.org',
        role: 'Researcher',
        workspaceType: 'Team',
        joinedAt: now,
      },
    ],
    auditLogs: [
      {
        id: 'aud-1',
        actor: 'system',
        action: 'WORKSPACE_INITIALIZED',
        target: 'Unsloth Cloud Studio',
        createdAt: now,
      },
    ],
    agentDataSamples: [
      {
        id: 'ads-1',
        projectId: 'proj-econ-ar',
        category: 'Tool Selection',
        prompt: 'Look up the latest inflation CPI figure and summarize risk factors.',
        toolName: 'knowledge_search',
        toolArgsJson: '{"query": "inflation CPI central bank", "top_k": 3}',
        expectedResponse: 'Calling knowledge_search for CPI data, then summarizing policy risk factors with citations.',
        rejectedResponse: 'Guessing the inflation rate without calling any tool.',
        validated: true,
        source: 'Manual',
        createdAt: now,
      },
      {
        id: 'ads-2',
        projectId: 'proj-rust-agents',
        category: 'Error Recovery',
        prompt: 'The dataset JSONL validator reported 2 malformed lines on line 14 and 29.',
        toolName: 'clean_dataset',
        toolArgsJson: '{"drop_invalid": true, "deduplicate": true}',
        expectedResponse: 'Running dataset cleaner to drop invalid JSONL lines and create a validated v1.1.0 snapshot.',
        rejectedResponse: 'Ignoring the syntax errors and starting training anyway.',
        validated: true,
        source: 'Manual',
        createdAt: now,
      },
    ],
    agentEvalTasks: [
      {
        id: 'aev-1',
        projectId: 'proj-econ-ar',
        agentId: 'agent-econ-analyst',
        agentName: 'Economics Research Agent',
        taskName: 'Inflation Policy Briefing',
        inputPrompt: 'Explain how central banks coordinate monetary policy with fiscal policy.',
        modelResponse: 'Selecting knowledge_search to ground policy definitions.',
        selectedTool: 'knowledge_search',
        toolArguments: '{"query": "central bank inflation fiscal coordination"}',
        toolResult: '[Chunk #3] Central bank inflation targeting balances policy rate adjustments against real output stability.',
        finalAnswer: 'Monetary policy adjusts rates to anchor inflation while fiscal coordination prevents conflicting stimulus effects.',
        taskCompleted: true,
        toolCorrect: true,
        latencyMs: 380,
        tokensUsed: 142,
        humanRating: 'Approved',
        humanNotes: 'Accurate citation of Chunk #3.',
        createdAt: now,
      },
    ],
    retentionPolicy: {
      autoDeleteEnabled: false,
      keepCheckpointsDays: 90,
      keepLogsDays: 60,
      quotaGb: 25,
    },
    secretsVault: {},
  };
}

let cachedDb: StudioDatabase | null = null;

function ensurePart2Fields(db: StudioDatabase): StudioDatabase {
  const seed = createSeedDatabase();
  if (!Array.isArray(db.notifications)) db.notifications = seed.notifications;
  if (!Array.isArray(db.teamMembers)) db.teamMembers = seed.teamMembers;
  if (!Array.isArray(db.auditLogs)) db.auditLogs = seed.auditLogs;
  if (!Array.isArray(db.agentDataSamples)) db.agentDataSamples = seed.agentDataSamples;
  if (!Array.isArray(db.agentEvalTasks)) db.agentEvalTasks = seed.agentEvalTasks;
  if (!db.retentionPolicy) db.retentionPolicy = seed.retentionPolicy;
  if (!Array.isArray(db.researchSources) || db.researchSources.length === 0) {
    const now = new Date().toISOString();
    db.researchSources = [
      {
        id: 'rsrc-econ-policy',
        projectId: 'proj-econ-ar',
        folder: 'Macroeconomics',
        name: 'Monetary & Fiscal Policy Primer.md',
        type: 'Markdown',
        sizeBytes: 1420,
        pageCount: 2,
        wordCount: 185,
        language: 'en',
        status: 'Indexed',
        notes: ['Starter reference document — upload your own PDF, DOCX, XLSX, CSV, or URLs.'],
        chunkSize: 700,
        chunkOverlap: 120,
        selectedForChat: true,
        createdAt: now,
        chunks: [
          {
            id: 'rsrc-econ-policy-c1',
            sourceId: 'rsrc-econ-policy',
            sourceName: 'Monetary & Fiscal Policy Primer.md',
            index: 1,
            pageNumber: 1,
            sectionHeading: 'Central Bank Mandate & Monetary Policy',
            tokens: 68,
            keywords: ['monetary', 'policy', 'central', 'bank', 'inflation', 'interest', 'rates'],
            text: 'Central banks conduct monetary policy primarily through short-term policy interest rates, reserve requirements, and balance-sheet operations to anchor inflation expectations while supporting sustainable output and employment. When inflation accelerates above target, tightening monetary conditions raises real borrowing costs and cools aggregate demand.',
          },
          {
            id: 'rsrc-econ-policy-c2',
            sourceId: 'rsrc-econ-policy',
            sourceName: 'Monetary & Fiscal Policy Primer.md',
            index: 2,
            pageNumber: 2,
            sectionHeading: 'Fiscal Policy & Coordination Risks',
            tokens: 64,
            keywords: ['fiscal', 'policy', 'government', 'spending', 'taxation', 'debt', 'coordination'],
            text: 'Fiscal policy adjusts government spending and taxation to stabilize the business cycle and allocate public resources. Expansionary fiscal deficits enacted during monetary tightening can create conflicting macroeconomic signals, increasing sovereign bond yields and debt-servicing costs over the medium term.',
          },
        ],
      },
      {
        id: 'rsrc-arabic-econ',
        projectId: 'proj-econ-ar',
        folder: 'Arabic Economics',
        name: 'ملخص الاقتصاد الرقمي والمرونة.txt',
        type: 'TXT',
        sizeBytes: 980,
        pageCount: 1,
        wordCount: 92,
        language: 'ar',
        status: 'Indexed',
        notes: ['Starter Arabic reference source demonstrating RTL citation grounding.'],
        chunkSize: 700,
        chunkOverlap: 120,
        selectedForChat: true,
        createdAt: now,
        chunks: [
          {
            id: 'rsrc-arabic-econ-c1',
            sourceId: 'rsrc-arabic-econ',
            sourceName: 'ملخص الاقتصاد الرقمي والمرونة.txt',
            index: 1,
            pageNumber: 1,
            sectionHeading: 'المرونة السعرية والاقتصاد الرقمي',
            tokens: 58,
            keywords: ['المرونة', 'السعرية', 'الطلب', 'الاقتصاد', 'الرقمي', 'المنصات'],
            text: 'تقيس المرونة السعرية للطلب مدى استجابة الكمية المطلوبة للتغير النسبي في السعر. في الاقتصاد الرقمي، تقل التكلفة الحدية لإنتاج السلع المعلوماتية مما يعزز اقتصاديات الحجم وتأثيرات الشبكة لدى المنصات الكبرى.',
          },
        ],
      },
    ];
  }
  if (!Array.isArray(db.researchMessages)) db.researchMessages = [];
  if (!Array.isArray(db.researchOutputs)) db.researchOutputs = [];
  if (!Array.isArray(db.agentMemories)) {
    const now = new Date().toISOString();
    db.agentMemories = [
      {
        id: 'mem-seed-1',
        projectId: 'proj-econ-ar',
        agentId: 'agent-econ-analyst',
        memoryType: 'Workspace',
        key: 'preferred_citation_style',
        value: 'APA (include document name and page number for every empirical figure).',
        createdAt: now,
        updatedAt: now,
      },
    ];
  }
  if (!db.domainAgentsSeeded) {
    const now = new Date().toISOString();
    const existingIds = new Set(db.agents.map((a) => a.id));
    for (const starter of buildStarterDomainAgents(now)) {
      if (!existingIds.has(starter.id)) {
        db.agents.push(starter);
      }
    }
    db.domainAgentsSeeded = true;
  }
  return db;
}

export function loadDb(): StudioDatabase {
  if (cachedDb) return cachedDb;
  try {
    if (fs.existsSync(DB_FILE)) {
      const raw = fs.readFileSync(DB_FILE, 'utf8');
      cachedDb = ensurePart2Fields(JSON.parse(raw) as StudioDatabase);
      return cachedDb;
    }
  } catch {
    // Re-seed if corrupted
  }
  cachedDb = createSeedDatabase();
  saveDb(cachedDb);
  return cachedDb;
}

export function saveDb(db: StudioDatabase): void {
  cachedDb = db;
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
  const tmpFile = `${DB_FILE}.tmp`;
  fs.writeFileSync(tmpFile, JSON.stringify(db, null, 2), 'utf8');
  fs.renameSync(tmpFile, DB_FILE);
}

export function sanitizeDbForClient(db: StudioDatabase): Omit<StudioDatabase, 'secretsVault'> {
  const { secretsVault: _omit, ...safe } = db;
  return safe;
}

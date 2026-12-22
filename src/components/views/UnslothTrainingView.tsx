import React, { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, FileCode2, Info, Sparkles } from 'lucide-react';
import type {
  ComputeProvider,
  DatasetRecord,
  ModelCatalogItem,
  NotebookRecord,
  TrainingConfig,
  TrainingJob,
  UnslothMethod,
} from '../../types';

export interface TrainingPreset {
  title: string;
  baseModelId: string;
  method: UnslothMethod;
  lr: number;
  rank: number;
  seq: number;
}

interface UnslothTrainingViewProps {
  projectId: string;
  datasets: DatasetRecord[];
  initialModel?: ModelCatalogItem | null;
  initialPreset?: TrainingPreset | null;
  onGenerated: (notebook: NotebookRecord, job?: TrainingJob | null) => void;
}

const METHODS: UnslothMethod[] = [
  'QLoRA',
  'LoRA',
  'SFT',
  'DPO',
  'ORPO',
  'GRPO',
  'Continued Pretraining',
  'Full Fine-Tuning',
];

const TEMPLATES: {
  name: string;
  modelId: string;
  method: UnslothMethod;
  lr: number;
  rank: number;
  seq: number;
  note: string;
}[] = [
  { name: 'Starter Fast QLoRA (0.5B)', modelId: 'unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0003, rank: 8, seq: 1024, note: 'Fastest practice run (~2.2 GB VRAM).' },
  { name: 'Arabic Language (Qwen2.5-7B)', modelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0002, rank: 16, seq: 2048, note: 'Optimized for Arabic instruction & ChatML templates.' },
  { name: 'Native Arabic (SILMA-9B)', modelId: 'SILMA-AI/SILMA-9B-Instruct-v1.0', method: 'QLoRA', lr: 0.00015, rank: 16, seq: 2048, note: 'Apache-2.0 Arabic-specialized Gemma 2 9B model.' },
  { name: 'Economics & Macro Policy', modelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit', method: 'QLoRA', lr: 0.00015, rank: 16, seq: 4096, note: 'Balanced tuning for macro/micro & central bank briefs.' },
  { name: 'Financial Reports & Risk', modelId: 'unsloth/Qwen2.5-14B-Instruct-bnb-4bit', method: 'SFT', lr: 0.00012, rank: 32, seq: 4096, note: 'Higher LoRA rank for structured financial statements.' },
  { name: 'Coding (Rust / Python / TS)', modelId: 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0002, rank: 32, seq: 4096, note: '4096 context length for multi-file code snippets.' },
  { name: 'SQL & BI Analytics', modelId: 'unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0002, rank: 16, seq: 2048, note: 'Lightweight Text-to-SQL assistant.' },
  { name: 'Reasoning RL (GRPO)', modelId: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit', method: 'GRPO', lr: 0.00005, rank: 16, seq: 2048, note: 'Reward-guided chain-of-thought optimization.' },
  { name: 'Math & Econometrics', modelId: 'unsloth/Qwen2.5-Math-7B-Instruct-bnb-4bit', method: 'GRPO', lr: 0.00005, rank: 16, seq: 2048, note: 'Step-by-step derivations & numeric rewards.' },
  { name: 'Medical & Clinical QA', modelId: 'BioMistral/BioMistral-7B', method: 'LoRA', lr: 0.0001, rank: 16, seq: 2048, note: 'PubMed-adapted BioMistral for triage with safety notices.' },
  { name: 'Legal Contract Review', modelId: 'Equall/Saul-7B-Instruct-v1', method: 'QLoRA', lr: 0.00012, rank: 16, seq: 4096, note: 'Legal-domain clause extraction & compliance.' },
  { name: 'Cybersecurity SOC Analyst', modelId: 'unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.00015, rank: 16, seq: 4096, note: 'SIEM alert triage & MITRE ATT&CK classification.' },
  { name: 'Customer Support & CRM', modelId: 'unsloth/Llama-3.2-3B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0002, rank: 16, seq: 2048, note: 'Fast T4-friendly defaults for ticketing agents.' },
  { name: 'Academic Research & APA', modelId: 'unsloth/gemma-2-9b-it-bnb-4bit', method: 'LoRA', lr: 0.0001, rank: 16, seq: 4096, note: 'Lower LR to preserve citation accuracy.' },
  { name: 'Vision OCR & Charts', modelId: 'unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit', method: 'QLoRA', lr: 0.0001, rank: 16, seq: 2048, note: 'Multimodal document, table & chart extraction.' },
  { name: 'Agent Tool Calling', modelId: 'unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit', method: 'QLoRA', lr: 0.00018, rank: 16, seq: 4096, note: 'Native function-calling & JSON tool trajectories.' },
  { name: 'French / Multilingual', modelId: 'CohereForAI/aya-expanse-8b', method: 'QLoRA', lr: 0.00018, rank: 16, seq: 2048, note: '23-language cross-lingual chat adaptation.' },
  { name: 'Preference Alignment (DPO)', modelId: 'unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit', method: 'DPO', lr: 0.00005, rank: 16, seq: 2048, note: 'Requires prompt/chosen/rejected dataset.' },
];

export const UnslothTrainingView: React.FC<UnslothTrainingViewProps> = ({
  projectId,
  datasets,
  initialModel,
  initialPreset,
  onGenerated,
}) => {
  const defaultDs = datasets[0];
  const [jobTitle, setJobTitle] = useState(
    `${(initialModel?.name || 'qwen25-7b').toLowerCase().slice(0, 22)}-qlora`
  );
  const [config, setConfig] = useState<TrainingConfig>({
    baseModelId: initialModel?.id || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
    baseModelName: initialModel?.name || 'Qwen2.5-7B-Instruct-bnb-4bit',
    datasetId: defaultDs?.id || '',
    datasetName: defaultDs?.name || 'Default Sample Dataset',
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
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const estimatedVram = useMemo(() => {
    const base = initialModel?.paramsBillion || 7;
    const methodFactor =
      config.method === 'Full Fine-Tuning' ? 8.2 : config.method === 'LoRA' ? 2.2 : 1.0;
    const seqFactor = config.maxSeqLength / 2048;
    const batchFactor = (config.batchSize / 2) * 0.65;
    return Number((base * methodFactor + 2.2 * seqFactor + batchFactor).toFixed(1));
  }, [config.method, config.maxSeqLength, config.batchSize, initialModel]);

  const fitsT4 = estimatedVram <= 15.0;

  useEffect(() => {
    if (initialPreset) {
      const modelName = initialPreset.baseModelId.split('/').pop() || initialPreset.baseModelId;
      setJobTitle(`${initialPreset.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 26)}`);
      setConfig((prev) => ({
        ...prev,
        baseModelId: initialPreset.baseModelId,
        baseModelName: modelName,
        method: initialPreset.method,
        learningRate: initialPreset.lr,
        loraRank: initialPreset.rank,
        loraAlpha: initialPreset.rank,
        maxSeqLength: initialPreset.seq,
        precision: initialPreset.method === 'LoRA' ? 'bf16' : '4bit-nf4',
      }));
      setNotice(`Loaded workflow preset "${initialPreset.title}" (${initialPreset.baseModelId}).`);
    } else if (initialModel) {
      setJobTitle(`${initialModel.name.toLowerCase().slice(0, 22)}-qlora`);
      setConfig((prev) => ({
        ...prev,
        baseModelId: initialModel.id,
        baseModelName: initialModel.name,
      }));
    }
  }, [initialModel, initialPreset]);

  function applyTemplate(t: (typeof TEMPLATES)[number]) {
    const modelName = t.modelId.split('/').pop() || t.modelId;
    setConfig((prev) => ({
      ...prev,
      baseModelId: t.modelId,
      baseModelName: modelName,
      method: t.method,
      learningRate: t.lr,
      loraRank: t.rank,
      loraAlpha: t.rank,
      maxSeqLength: t.seq,
      precision: t.method === 'LoRA' ? 'bf16' : '4bit-nf4',
    }));
    setNotice(`Applied "${t.name}" preset (${t.modelId}).`);
  }

  async function handleGenerateNotebook(target: 'google-colab' | 'kaggle') {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const selectedDs = datasets.find((d) => d.id === config.datasetId);
      const res = await fetch('/api/notebooks/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          title: jobTitle.trim() || `${config.baseModelName}-${config.method}`,
          target,
          config: {
            ...config,
            provider: target,
            datasetName: selectedDs?.name || config.datasetName,
          },
          createJob: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to generate notebook');
      onGenerated(data.notebook, data.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Generation error');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Unsloth Training Center
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Configure QLoRA, LoRA, SFT, DPO, ORPO, or GRPO workflows and export executable Colab or Kaggle notebooks.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            disabled={busy}
            onClick={() => handleGenerateNotebook('google-colab')}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50 whitespace-nowrap"
          >
            <FileCode2 className="w-3.5 h-3.5" />
            <span>Generate Colab Notebook</span>
          </button>
          <button
            disabled={busy}
            onClick={() => handleGenerateNotebook('kaggle')}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-slate-900 dark:bg-[#1a1f2b] border border-slate-700/50 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
          >
            <FileCode2 className="w-3.5 h-3.5" />
            <span>Generate Kaggle Notebook</span>
          </button>
        </div>
      </div>

      {initialModel && initialModel.unslothCompatible === 'Verify Manually' && (
        <div className="p-3 rounded-md bg-amber-500/10 border border-amber-500/25 text-xs text-amber-700 dark:text-amber-300 flex items-start gap-2">
          <Info className="w-4 h-4 shrink-0 mt-0.5" />
          <span>
            <strong>{initialModel.id}</strong> uses the <code>{initialModel.pipelineTag}</code> architecture (e.g. Hugging Face Diffusers, AudioCraft, Chronos, or Transformers classification rather than Unsloth <code>FastLanguageModel</code>). Verify the model card trainer requirements before running the exported notebook.
          </span>
        </div>
      )}

      {notice && (
        <div className="p-3 rounded-md bg-emerald-500/10 border border-emerald-500/20 text-xs text-emerald-700 dark:text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}
      {error && (
        <div className="p-3 rounded-md bg-rose-500/10 border border-rose-500/20 text-xs text-rose-500">
          {error}
        </div>
      )}

      {/* Templates row */}
      <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-slate-100 mb-3">
          <Sparkles className="w-3.5 h-3.5 text-emerald-500" />
          <span>Training Templates (Click to Apply)</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {TEMPLATES.map((t) => (
            <button
              key={t.name}
              onClick={() => applyTemplate(t)}
              className="px-3 py-1.5 rounded-md text-xs bg-slate-100 dark:bg-[#181d27] hover:bg-emerald-600/15 hover:text-emerald-600 dark:hover:text-emerald-400 border border-slate-200 dark:border-white/[0.06] transition-colors"
              title={t.note}
            >
              {t.name} · {t.method}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Main configuration form */}
        <div className="lg:col-span-8 space-y-4">
          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
            <h2 className="text-sm font-display font-semibold">1. Model, Dataset & Method</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-slate-500 mb-1">Run / Job Name</label>
                <input
                  value={jobTitle}
                  onChange={(e) => setJobTitle(e.target.value)}
                  className="w-full px-3 py-2 text-xs font-mono rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Base Model (Hugging Face ID)</label>
                <input
                  value={config.baseModelId}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      baseModelId: e.target.value,
                      baseModelName: e.target.value.split('/').pop() || e.target.value,
                    })
                  }
                  className="w-full px-3 py-2 text-xs font-mono rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Training Dataset</label>
                <select
                  value={config.datasetId}
                  onChange={(e) => {
                    const ds = datasets.find((d) => d.id === e.target.value);
                    setConfig({
                      ...config,
                      datasetId: e.target.value,
                      datasetName: ds?.name || 'Custom Dataset',
                    });
                  }}
                  className="w-full px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.rowCount} rows · {d.format})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Training Method</label>
                <select
                  value={config.method}
                  onChange={(e) => setConfig({ ...config, method: e.target.value as UnslothMethod })}
                  className="w-full px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {METHODS.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
            <h2 className="text-sm font-display font-semibold">2. Hyperparameters & LoRA Config</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
              <div>
                <label className="block text-slate-500 mb-1">Learning Rate</label>
                <input
                  type="number"
                  step="0.00001"
                  value={config.learningRate}
                  onChange={(e) => setConfig({ ...config, learningRate: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={config.batchSize}
                  onChange={(e) => setConfig({ ...config, batchSize: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Grad Accum</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={config.gradientAccumulation}
                  onChange={(e) =>
                    setConfig({ ...config, gradientAccumulation: Number(e.target.value) })
                  }
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Max Steps</label>
                <input
                  type="number"
                  min={1}
                  value={config.maxSteps}
                  onChange={(e) => setConfig({ ...config, maxSteps: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">LoRA Rank (r)</label>
                <select
                  value={config.loraRank}
                  onChange={(e) => setConfig({ ...config, loraRank: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {[8, 16, 32, 64, 128].map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">LoRA Alpha</label>
                <input
                  type="number"
                  value={config.loraAlpha}
                  onChange={(e) => setConfig({ ...config, loraAlpha: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Max Seq Len</label>
                <select
                  value={config.maxSeqLength}
                  onChange={(e) => setConfig({ ...config, maxSeqLength: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {[512, 1024, 2048, 4096, 8192].map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Optimizer</label>
                <select
                  value={config.optimizer}
                  onChange={(e) => setConfig({ ...config, optimizer: e.target.value })}
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="adamw_8bit">adamw_8bit</option>
                  <option value="paged_adamw_8bit">paged_adamw_8bit</option>
                  <option value="adamw_torch">adamw_torch</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Precision</label>
                <select
                  value={config.precision}
                  onChange={(e) =>
                    setConfig({ ...config, precision: e.target.value as TrainingConfig['precision'] })
                  }
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="4bit-nf4">4bit-nf4</option>
                  <option value="8bit">8bit</option>
                  <option value="bf16">bf16</option>
                  <option value="fp16">fp16</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Scheduler</label>
                <select
                  value={config.scheduler}
                  onChange={(e) => setConfig({ ...config, scheduler: e.target.value })}
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="linear">linear</option>
                  <option value="cosine">cosine</option>
                  <option value="constant">constant</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Checkpoint Steps</label>
                <input
                  type="number"
                  value={config.checkpointSteps}
                  onChange={(e) => setConfig({ ...config, checkpointSteps: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Export Format</label>
                <select
                  value={config.exportFormat}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      exportFormat: e.target.value as TrainingConfig['exportFormat'],
                    })
                  }
                  className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="lora_adapter">LoRA Adapter</option>
                  <option value="merged_16bit">Merged 16-bit</option>
                  <option value="gguf_q4_k_m">GGUF Q4_K_M</option>
                  <option value="safetensors">Safetensors</option>
                </select>
              </div>
            </div>
          </div>

          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <h2 className="text-sm font-display font-semibold">3. Compute Target & Hub Publishing</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              <div>
                <label className="block text-slate-500 mb-1">Primary Compute Provider</label>
                <select
                  value={config.provider}
                  onChange={(e) =>
                    setConfig({ ...config, provider: e.target.value as ComputeProvider })
                  }
                  className="w-full px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="google-colab">Google Colab (Free T4 when available)</option>
                  <option value="kaggle">Kaggle (Free T4 x2 / P100 quota)</option>
                  <option value="local-gpu">Local GPU (Optional Unsloth Worker)</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-500 mb-1">Optional HF Repo to Push</label>
                <input
                  value={config.hubRepoId}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      hubRepoId: e.target.value,
                      pushToHub: e.target.value.trim().length > 0,
                    })
                  }
                  placeholder="username/my-unsloth-adapter"
                  className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Side Summary Panel */}
        <aside className="lg:col-span-4 space-y-4">
          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
            <h2 className="text-sm font-display font-semibold">Hardware Compatibility Check</h2>
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-500">Estimated Peak VRAM</span>
                <span className="font-mono font-semibold tabular-nums">~{estimatedVram} GB</span>
              </div>
              <div className="h-2 rounded-full bg-slate-200 dark:bg-white/[0.08] overflow-hidden">
                <div
                  className={`h-full transition-all ${fitsT4 ? 'bg-emerald-500' : 'bg-amber-500'}`}
                  style={{ width: `${Math.min(100, (estimatedVram / 24) * 100)}%` }}
                />
              </div>
              <div className="text-[11px] mt-1.5 text-slate-500">
                {fitsT4
                  ? 'Fits inside Free Google Colab T4 (16 GB VRAM) with Unsloth gradient checkpointing.'
                  : 'May exceed single 16 GB T4. Lower batch size/seq length or use Kaggle T4 x2 / L4.'}
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-white/[0.06] space-y-2 text-xs tabular-nums">
              <div className="flex justify-between">
                <span className="text-slate-500">Effective Batch Size</span>
                <span className="font-mono">{config.batchSize * config.gradientAccumulation}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Gradient Checkpointing</span>
                <span className="font-mono">{config.gradientCheckpointing}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Export Format</span>
                <span className="font-mono">{config.exportFormat}</span>
              </div>
            </div>

            <div className="p-3 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] text-[11px] text-slate-500 dark:text-slate-400 flex gap-2">
              <Info className="w-4 h-4 shrink-0 text-emerald-500 mt-0.5" />
              <span>
                Free-first execution generates an executable <code>.ipynb</code> notebook. Run it in your authorized Colab/Kaggle session, then import <code>outputs/trainer_state.json</code> into Training Jobs.
              </span>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};

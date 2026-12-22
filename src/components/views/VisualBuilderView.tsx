import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Code2,
  FileCode2,
  Sparkles,
} from 'lucide-react';
import type {
  ComputeProvider,
  DatasetRecord,
  NavSection,
  NotebookRecord,
  TrainingConfig,
  TrainingJob,
  UnslothMethod,
} from '../../types';

interface MemoryBreakdown {
  paramsBillion: number;
  modelMemoryGb: number;
  adapterMemoryGb: number;
  optimizerMemoryGb: number;
  activationMemoryGb: number;
  overheadGb: number;
  totalVramGb: number;
  fitsT4_16gb: boolean;
  fits24gb: boolean;
  fits48gb: boolean;
  fits80gb: boolean;
  warnings: string[];
  disclaimer: string;
}

interface OptimizerProfile {
  id: 'memory-efficient' | 'balanced' | 'performance';
  label: string;
  summary: string;
  recommendedConfig: Partial<TrainingConfig>;
  estimate: MemoryBreakdown;
}

interface VisualBuilderViewProps {
  projectId: string;
  datasets: DatasetRecord[];
  onGenerated: (nb: NotebookRecord, job?: TrainingJob | null) => void;
  onNavigate: (nav: NavSection) => void;
}

const STEPS = [
  '1. Model',
  '2. Dataset',
  '3. Method',
  '4. Params',
  '5. Compute',
  '6. Validate',
  '7. Notebook',
  '8. Execute',
  '9. Monitor',
  '10. Export',
];

const MODEL_PRESETS = [
  { id: 'unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit', label: 'Qwen 2.5 0.5B (Fast Starter)', params: 0.5 },
  { id: 'unsloth/Llama-3.2-1B-Instruct-bnb-4bit', label: 'Llama 3.2 1B (Edge / Router)', params: 1 },
  { id: 'unsloth/Llama-3.2-3B-Instruct-bnb-4bit', label: 'Llama 3.2 3B (Support / Sales)', params: 3 },
  { id: 'unsloth/Phi-4-mini-instruct-bnb-4bit', label: 'Phi-4 Mini 3.8B (STEM / Tutor)', params: 3.8 },
  { id: 'unsloth/gemma-3-4b-it-unsloth-bnb-4bit', label: 'Gemma 3 4B (Vision / Multimodal)', params: 4 },
  { id: 'unsloth/Qwen3-4B-unsloth-bnb-4bit', label: 'Qwen 3 4B (Thinking / Arabic)', params: 4 },
  { id: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit', label: 'Qwen 2.5 7B (Multilingual / AR)', params: 7 },
  { id: 'unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit', label: 'Qwen 2.5 Coder 7B (Rust / Python / SQL)', params: 7 },
  { id: 'unsloth/Qwen2.5-Math-7B-Instruct-bnb-4bit', label: 'Qwen 2.5 Math 7B (Econometrics / Math)', params: 7 },
  { id: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit', label: 'DeepSeek R1 Qwen 7B (RL / GRPO)', params: 7 },
  { id: 'unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit', label: 'Qwen 2.5 VL 7B (OCR / Charts)', params: 7 },
  { id: 'unsloth/Qwen3-8B-unsloth-bnb-4bit', label: 'Qwen 3 8B (Arabic / Agents / Research)', params: 8 },
  { id: 'unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit', label: 'Llama 3.1 8B (128k / Cyber / Finance)', params: 8 },
  { id: 'BioMistral/BioMistral-7B', label: 'BioMistral 7B (Medical / PubMed)', params: 7 },
  { id: 'Equall/Saul-7B-Instruct-v1', label: 'Saul 7B (Legal / Contracts)', params: 7 },
  { id: 'SILMA-AI/SILMA-9B-Instruct-v1.0', label: 'SILMA 9B (Native Arabic)', params: 9 },
  { id: 'unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit', label: 'Mistral Nemo 12B (DPO / FR / Tools)', params: 12 },
  { id: 'unsloth/Qwen2.5-14B-Instruct-bnb-4bit', label: 'Qwen 2.5 14B (Finance / Enterprise RAG)', params: 14 },
];

export const VisualBuilderView: React.FC<VisualBuilderViewProps> = ({
  projectId,
  datasets,
  onGenerated,
  onNavigate,
}) => {
  const [step, setStep] = useState(0);
  const [advancedMode, setAdvancedMode] = useState(false);
  const [targetVramGb, setTargetVramGb] = useState(16);
  const [config, setConfig] = useState<TrainingConfig>({
    baseModelId: MODEL_PRESETS[1].id,
    baseModelName: 'Qwen2.5-7B-Instruct-bnb-4bit',
    datasetId: datasets[0]?.id || '',
    datasetName: datasets[0]?.name || 'Starter Dataset',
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
  const [advancedJson, setAdvancedJson] = useState('');
  const [jsonErr, setJsonErr] = useState<string | null>(null);
  const [estimate, setEstimate] = useState<MemoryBreakdown | null>(null);
  const [profiles, setProfiles] = useState<OptimizerProfile[]>([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setAdvancedJson(JSON.stringify(config, null, 2));
  }, [config]);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/training/estimate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...config, targetVramGb }),
      signal: controller.signal,
    })
      .then((r) => r.json())
      .then((d) => {
        setEstimate(d.estimate);
        setProfiles(d.profiles || []);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [config, targetVramGb]);

  function applyProfile(profile: OptimizerProfile) {
    setConfig((prev) => ({ ...prev, ...profile.recommendedConfig }));
  }

  function autoAdjustForT4() {
    const mem = profiles.find((p) => p.id === 'memory-efficient');
    if (mem) applyProfile(mem);
    else {
      setConfig((prev) => ({
        ...prev,
        method: 'QLoRA',
        precision: '4bit-nf4',
        batchSize: 1,
        gradientAccumulation: 8,
        maxSeqLength: 1024,
        loraRank: 8,
        gradientCheckpointing: 'unsloth',
      }));
    }
  }

  async function generateAndAdvance() {
    setBusy(true);
    try {
      const target = config.provider === 'kaggle' ? 'kaggle' : 'google-colab';
      const res = await fetch('/api/notebooks/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          title: `visual-${config.baseModelName.slice(0, 18)}-${config.method.toLowerCase()}`,
          target,
          config,
          createJob: true,
        }),
      });
      const data = await res.json();
      if (res.ok) onGenerated(data.notebook, data.job);
    } finally {
      setBusy(false);
    }
  }

  const stackData = estimate
    ? [
        {
          name: 'VRAM (GB)',
          Model: estimate.modelMemoryGb,
          Adapter: estimate.adapterMemoryGb,
          Optimizer: estimate.optimizerMemoryGb,
          Activations: estimate.activationMemoryGb,
          Overhead: estimate.overheadGb,
        },
      ]
    : [];

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Visual AI Training Builder
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            No-code 10-step Unsloth workflow with Intelligent GPU Memory Estimator and 3-profile Configuration Optimizer.
          </p>
        </div>
        <button
          onClick={() => setAdvancedMode((v) => !v)}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium border self-start sm:self-auto ${
            advancedMode
              ? 'bg-emerald-600/15 border-emerald-500/40 text-emerald-500'
              : 'border-slate-200 dark:border-white/[0.12] text-slate-600 dark:text-slate-300'
          }`}
        >
          <Code2 className="w-3.5 h-3.5" />
          <span>{advancedMode ? 'Exit Advanced JSON' : 'Advanced Mode'}</span>
        </button>
      </div>

      {/* 10-Step Progress Bar */}
      <div className="p-2 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-x-auto">
        <div className="flex items-center gap-1 min-w-max">
          {STEPS.map((label, idx) => (
            <button
              key={label}
              onClick={() => setStep(idx)}
              className={`px-2.5 py-1.5 rounded text-[11px] font-medium whitespace-nowrap transition-colors ${
                idx === step
                  ? 'bg-emerald-600 text-white'
                  : idx < step
                    ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                    : 'text-slate-500 hover:bg-slate-100 dark:hover:bg-white/[0.05]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left Step Panel or Advanced JSON */}
        <div className="lg:col-span-7 space-y-4">
          {advancedMode ? (
            <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Advanced Mode: Training Config JSON</h2>
                <button
                  onClick={() => {
                    try {
                      setConfig(JSON.parse(advancedJson));
                      setJsonErr(null);
                    } catch {
                      setJsonErr('Invalid JSON syntax.');
                    }
                  }}
                  className="px-3 py-1 rounded bg-emerald-600 text-white text-xs"
                >
                  Apply JSON
                </button>
              </div>
              {jsonErr && <div className="text-xs text-rose-500">{jsonErr}</div>}
              <textarea
                rows={18}
                value={advancedJson}
                onChange={(e) => setAdvancedJson(e.target.value)}
                className="w-full p-3 font-mono text-xs rounded bg-slate-950 text-emerald-300 border border-slate-800"
              />
            </div>
          ) : (
            <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4 min-h-[340px] flex flex-col justify-between">
              <div className="space-y-4">
                <h2 className="text-sm font-display font-semibold">{STEPS[step]}</h2>

                {step === 0 && (
                  <div className="space-y-2.5">
                    {MODEL_PRESETS.map((m) => (
                      <button
                        key={m.id}
                        onClick={() =>
                          setConfig({
                            ...config,
                            baseModelId: m.id,
                            baseModelName: m.id.split('/').pop() || m.id,
                          })
                        }
                        className={`w-full text-left p-3 rounded-md border text-xs transition-colors ${
                          config.baseModelId === m.id
                            ? 'bg-emerald-500/10 border-emerald-500/50'
                            : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.06]'
                        }`}
                      >
                        <div className="font-semibold text-slate-900 dark:text-slate-100">{m.label}</div>
                        <div className="font-mono text-[11px] text-slate-500">{m.id}</div>
                      </button>
                    ))}
                  </div>
                )}

                {step === 1 && (
                  <div className="space-y-2.5">
                    {datasets.map((d) => (
                      <button
                        key={d.id}
                        onClick={() => setConfig({ ...config, datasetId: d.id, datasetName: d.name })}
                        className={`w-full text-left p-3 rounded-md border text-xs ${
                          config.datasetId === d.id
                            ? 'bg-emerald-500/10 border-emerald-500/50'
                            : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.06]'
                        }`}
                      >
                        <div className="font-semibold">{d.name}</div>
                        <div className="text-[11px] text-slate-500">
                          {d.format} · {d.rowCount} rows · ~{d.estimatedTokens} tokens · {d.status}
                        </div>
                      </button>
                    ))}
                    <button
                      onClick={() => onNavigate('dataset-studio')}
                      className="text-xs text-emerald-500 hover:underline"
                    >
                      + Upload a new dataset in Dataset Studio
                    </button>
                  </div>
                )}

                {step === 2 && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    {(['QLoRA', 'LoRA', 'SFT', 'DPO', 'ORPO', 'GRPO', 'Continued Pretraining', 'Full Fine-Tuning'] as UnslothMethod[]).map((m) => (
                      <button
                        key={m}
                        onClick={() =>
                          setConfig({
                            ...config,
                            method: m,
                            precision: m === 'QLoRA' ? '4bit-nf4' : config.precision,
                          })
                        }
                        className={`p-3 rounded-md border text-xs font-medium ${
                          config.method === m
                            ? 'bg-emerald-600 text-white border-emerald-500'
                            : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.08]'
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                )}

                {step === 3 && (
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                    <div>
                      <label className="block text-slate-500 mb-1">Batch Size</label>
                      <input type="number" min={1} max={32} value={config.batchSize} onChange={(e) => setConfig({ ...config, batchSize: Number(e.target.value) })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">Grad Accum</label>
                      <input type="number" min={1} max={64} value={config.gradientAccumulation} onChange={(e) => setConfig({ ...config, gradientAccumulation: Number(e.target.value) })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">Max Seq Length</label>
                      <select value={config.maxSeqLength} onChange={(e) => setConfig({ ...config, maxSeqLength: Number(e.target.value) })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                        {[512, 1024, 2048, 4096, 8192].map((s) => <option key={s} value={s}>{s}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">LoRA Rank (r)</label>
                      <select value={config.loraRank} onChange={(e) => setConfig({ ...config, loraRank: Number(e.target.value), loraAlpha: Number(e.target.value) })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                        {[8, 16, 32, 64, 128].map((r) => <option key={r} value={r}>{r}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">Optimizer</label>
                      <select value={config.optimizer} onChange={(e) => setConfig({ ...config, optimizer: e.target.value })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                        <option value="adamw_8bit">adamw_8bit</option>
                        <option value="paged_adamw_8bit">paged_adamw_8bit</option>
                        <option value="adamw_torch">adamw_torch</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-slate-500 mb-1">Grad Checkpointing</label>
                      <select value={config.gradientCheckpointing} onChange={(e) => setConfig({ ...config, gradientCheckpointing: e.target.value as TrainingConfig['gradientCheckpointing'] })} className="w-full px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                        <option value="unsloth">unsloth (lowest VRAM)</option>
                        <option value="true">true</option>
                        <option value="false">false (fastest)</option>
                      </select>
                    </div>
                  </div>
                )}

                {step === 4 && (
                  <div className="space-y-3 text-xs">
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                      {([
                        ['google-colab', 'Google Colab T4', 16],
                        ['kaggle', 'Kaggle T4 x2 / P100', 16],
                        ['local-gpu', 'Local / Cloud 24GB+', 24],
                      ] as [ComputeProvider, string, number][]).map(([id, label, vram]) => (
                        <button
                          key={id}
                          onClick={() => {
                            setConfig({ ...config, provider: id });
                            setTargetVramGb(vram);
                          }}
                          className={`p-3 rounded-md border text-left ${
                            config.provider === id
                              ? 'bg-emerald-500/10 border-emerald-500/50'
                              : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.08]'
                          }`}
                        >
                          <div className="font-semibold">{label}</div>
                          <div className="text-[11px] text-slate-500">Target {vram} GB VRAM</div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {step === 5 && estimate && (
                  <div className="space-y-3 text-xs">
                    <div className="flex items-center gap-2 font-semibold">
                      {estimate.warnings.length === 0 ? (
                        <>
                          <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                          <span>Configuration validated for {targetVramGb} GB target GPU.</span>
                        </>
                      ) : (
                        <>
                          <AlertTriangle className="w-4 h-4 text-amber-500" />
                          <span>Warnings detected — review before exporting.</span>
                        </>
                      )}
                    </div>
                    <div className="text-slate-500 font-mono">
                      Model: {config.baseModelId} · Dataset: {config.datasetName} · Method: {config.method} · Total Est. VRAM: {estimate.totalVramGb} GB
                    </div>
                  </div>
                )}

                {step >= 6 && (
                  <div className="space-y-3 text-xs">
                    <p className="text-slate-500 leading-relaxed">
                      {step === 6 && 'Ready to generate an executable Jupyter (.ipynb) notebook using official Unsloth APIs.'}
                      {step === 7 && 'Open your downloaded .ipynb in Google Colab or Kaggle, enable GPU runtime, and execute cells sequentially.'}
                      {step === 8 && 'After training, download outputs/trainer_state.json and import it inside Training Jobs or inspect logs in Terminal & Queue.'}
                      {step === 9 && 'Register exported LoRA / Safetensors / GGUF artifacts in My Models, then bind them to Agent Studio or Model Deployment.'}
                    </p>
                    <div className="flex flex-wrap gap-2">
                      <button
                        disabled={busy}
                        onClick={generateAndAdvance}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-50"
                      >
                        <FileCode2 className="w-3.5 h-3.5" />
                        <span>{busy ? 'Generating...' : 'Generate Notebook & Create Job'}</span>
                      </button>
                      <button onClick={() => onNavigate('training-terminal')} className="px-3 py-2 rounded-md border border-slate-200 dark:border-white/[0.12]">
                        Open Terminal & Queue
                      </button>
                      <button onClick={() => onNavigate('my-models')} className="px-3 py-2 rounded-md border border-slate-200 dark:border-white/[0.12]">
                        Export / Register Model
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Navigation Footer */}
              <div className="pt-4 border-t border-slate-200 dark:border-white/[0.06] flex items-center justify-between">
                <button
                  disabled={step === 0}
                  onClick={() => setStep((s) => Math.max(0, s - 1))}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1] text-xs disabled:opacity-40"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  <span>Previous</span>
                </button>
                <button
                  disabled={step === STEPS.length - 1}
                  onClick={() => setStep((s) => Math.min(STEPS.length - 1, s + 1))}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded bg-slate-900 dark:bg-emerald-600 text-white text-xs font-medium disabled:opacity-40"
                >
                  <span>Next Step</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Section 32: Configuration Optimizer (3 Profiles) */}
          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="flex items-center gap-2 text-xs font-semibold">
              <Sparkles className="w-3.5 h-3.5 text-emerald-500" />
              <span>Training Configuration Optimizer (3 Profiles)</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {profiles.map((p) => (
                <div
                  key={p.id}
                  className="p-3.5 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] flex flex-col justify-between gap-3"
                >
                  <div>
                    <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">{p.label}</div>
                    <p className="text-[11px] text-slate-500 mt-1">{p.summary}</p>
                    <div className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400 mt-2 tabular-nums">
                      Est. {p.estimate.totalVramGb} GB · r={p.recommendedConfig.loraRank} · seq={p.recommendedConfig.maxSeqLength}
                    </div>
                  </div>
                  <button
                    onClick={() => applyProfile(p)}
                    className="w-full py-1.5 rounded bg-white dark:bg-[#0e1118] border border-slate-200 dark:border-white/[0.1] text-xs font-medium hover:border-emerald-500"
                  >
                    Apply Profile
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Section 31 Intelligent GPU Memory Estimator */}
        <aside className="lg:col-span-5 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4 h-fit">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-display font-semibold">Intelligent GPU Memory Estimator</h2>
            <select
              value={targetVramGb}
              onChange={(e) => setTargetVramGb(Number(e.target.value))}
              className="px-2 py-1 text-[11px] font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            >
              <option value={16}>T4 (16 GB)</option>
              <option value={24}>4090 / L4 (24 GB)</option>
              <option value={48}>A40 / L40S (48 GB)</option>
              <option value={80}>A100 / H100 (80 GB)</option>
            </select>
          </div>

          {estimate && (
            <>
              <div className="flex items-baseline justify-between">
                <span className="text-xs text-slate-500">Total Estimated VRAM</span>
                <span
                  className={`text-2xl font-mono font-bold tabular-nums ${
                    estimate.totalVramGb <= targetVramGb ? 'text-emerald-500' : 'text-amber-500'
                  }`}
                >
                  {estimate.totalVramGb} GB
                </span>
              </div>

              <div className="h-16">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stackData} layout="vertical" barSize={24}>
                    <XAxis type="number" hide domain={[0, Math.max(targetVramGb, estimate.totalVramGb + 2)]} />
                    <YAxis type="category" dataKey="name" hide />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#12151d',
                        border: '1px solid rgba(255,255,255,0.1)',
                        fontSize: 11,
                      }}
                    />
                    <Bar dataKey="Model" stackId="a" fill="#10b981" />
                    <Bar dataKey="Adapter" stackId="a" fill="#3b82f6" />
                    <Bar dataKey="Optimizer" stackId="a" fill="#f59e0b" />
                    <Bar dataKey="Activations" stackId="a" fill="#06b6d4" />
                    <Bar dataKey="Overhead" stackId="a" fill="#64748b" />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs tabular-nums">
                {[
                  ['Model Weights', estimate.modelMemoryGb, '#10b981'],
                  ['Adapter / Gradients', estimate.adapterMemoryGb, '#3b82f6'],
                  ['Optimizer States', estimate.optimizerMemoryGb, '#f59e0b'],
                  ['Activation Memory', estimate.activationMemoryGb, '#06b6d4'],
                  ['CUDA / Triton Overhead', estimate.overheadGb, '#64748b'],
                ].map(([label, val, color]) => (
                  <div key={label as string} className="py-2 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-sm" style={{ backgroundColor: color as string }} />
                      <span className="text-slate-600 dark:text-slate-300">{label}</span>
                    </div>
                    <span className="font-mono">{val} GB</span>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-4 gap-1.5 text-[10px] font-mono text-center pt-1">
                {[
                  ['16GB', estimate.fitsT4_16gb],
                  ['24GB', estimate.fits24gb],
                  ['48GB', estimate.fits48gb],
                  ['80GB', estimate.fits80gb],
                ].map(([label, ok]) => (
                  <div
                    key={label as string}
                    className={`py-1 rounded ${
                      ok
                        ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                        : 'bg-rose-500/10 text-rose-500'
                    }`}
                  >
                    {label} {ok ? 'OK' : 'Tight'}
                  </div>
                ))}
              </div>

              {estimate.warnings.length > 0 && (
                <div className="p-3 rounded-md bg-amber-500/10 border border-amber-500/25 space-y-2 text-[11px] text-amber-700 dark:text-amber-300">
                  {estimate.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                  <button
                    onClick={autoAdjustForT4}
                    className="px-3 py-1 rounded bg-amber-500 text-slate-950 font-semibold"
                  >
                    Auto-Adjust to Fit 16 GB T4
                  </button>
                </div>
              )}

              <p className="text-[11px] text-slate-500 leading-relaxed">{estimate.disclaimer}</p>
            </>
          )}
        </aside>
      </div>
    </div>
  );
};

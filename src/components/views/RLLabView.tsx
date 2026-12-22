import React, { useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FileCode2 } from 'lucide-react';
import type { NotebookRecord, TrainingJob } from '../../types';

interface RLLabViewProps {
  projectId: string;
  jobs: TrainingJob[];
  onGenerated: (nb: NotebookRecord, job?: TrainingJob | null) => void;
}

const DEFAULT_REWARD = `def reasoning_reward_func(completions, **kwargs):
    """Custom GRPO reward executed ONLY in your isolated Colab/Kaggle session."""
    scores = []
    for text in completions:
        has_reasoning = 0.5 if ("<think>" in text and "</think>" in text) else 0.0
        concise = 0.3 if 60 <= len(text) <= 1400 else 0.1
        has_conclusion = 0.2 if any(k in text.lower() for k in ["therefore", "conclusion", "result"]) else 0.0
        scores.append(round(has_reasoning + concise + has_conclusion, 2))
    return scores`;

export const RLLabView: React.FC<RLLabViewProps> = ({ projectId, jobs, onGenerated }) => {
  const [rewardCode, setRewardCode] = useState(DEFAULT_REWARD);
  const [method, setMethod] = useState<'GRPO' | 'DPO' | 'ORPO'>('GRPO');
  const [busy, setBusy] = useState(false);

  const rlJob = jobs.find((j) => j.method === 'GRPO' || j.metrics.some((m) => m.winRate !== undefined)) || jobs[0];
  const chartData = rlJob?.metrics || [];

  async function generateRlNotebook() {
    setBusy(true);
    try {
      const res = await fetch('/api/notebooks/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          title: `unsloth-${method.toLowerCase()}-rl`,
          target: 'google-colab',
          createJob: true,
          config: {
            baseModelId: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
            baseModelName: 'DeepSeek-R1-Distill-Qwen-7B-bnb-4bit',
            datasetId: '',
            datasetName: 'RL Preference / Reasoning Dataset',
            method,
            provider: 'google-colab',
            learningRate: 0.00005,
            batchSize: 1,
            gradientAccumulation: 4,
            epochs: 1,
            maxSteps: 100,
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
            checkpointSteps: 50,
            evalSteps: 50,
            gradientCheckpointing: 'unsloth',
            chatTemplate: 'chatml',
            exportFormat: 'lora_adapter',
            pushToHub: false,
            hubRepoId: '',
            rewardFunctionCode: rewardCode,
          },
        }),
      });
      const data = await res.json();
      if (res.ok) onGenerated(data.notebook, data.job);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Reinforcement Learning Lab
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Configure Unsloth GRPO, DPO, and ORPO preference workflows with isolated notebook-executed reward functions.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={method}
            onChange={(e) => setMethod(e.target.value as 'GRPO' | 'DPO' | 'ORPO')}
            className="px-3 py-2 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
          >
            <option value="GRPO">GRPO</option>
            <option value="DPO">DPO</option>
            <option value="ORPO">ORPO</option>
          </select>
          <button
            disabled={busy}
            onClick={generateRlNotebook}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50"
          >
            <FileCode2 className="w-3.5 h-3.5" />
            <span>Generate {method} Notebook</span>
          </button>
        </div>
      </div>

      {/* 2x2 GoodSeed-style RL Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {[
          { key: 'winRate', title: 'eval/win_rate', color: '#f59e0b' },
          { key: 'drawRate', title: 'eval/draw_rate', color: '#3b82f6' },
          { key: 'gradNorm', title: 'train/actor_grad_norm', color: '#10b981' },
          { key: 'advStdRaw', title: 'train/adv_std_raw', color: '#f43f5e' },
        ].map((panel) => (
          <div
            key={panel.key}
            className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
          >
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-mono font-semibold">{panel.title}</span>
              <span className="text-[10px] text-slate-500">{rlJob?.provenance || 'Reference'}</span>
            </div>
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="step" tick={{ fontSize: 10 }} stroke="#64748b" />
                  <YAxis tick={{ fontSize: 10 }} stroke="#64748b" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#12151d',
                      border: '1px solid rgba(255,255,255,0.1)',
                      fontSize: 11,
                    }}
                  />
                  <Line type="monotone" dataKey={panel.key} stroke={panel.color} strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>

      {/* Reward function editor */}
      <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2">
        <h2 className="text-xs font-semibold">Custom Python Reward Function (Sandboxed in Colab/Kaggle Notebook)</h2>
        <p className="text-[11px] text-slate-500">
          For security, custom Python code is never executed on the Rust/Node API server—it is embedded cleanly into your generated notebook.
        </p>
        <textarea
          rows={9}
          value={rewardCode}
          onChange={(e) => setRewardCode(e.target.value)}
          className="w-full p-3 font-mono text-xs rounded-md bg-slate-950 text-emerald-300 border border-slate-800 focus:outline-none focus:border-emerald-500"
        />
      </div>
    </div>
  );
};

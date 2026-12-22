import React, { useState } from 'react';
import { Scale, Send } from 'lucide-react';
import type { EvaluationResult, RegisteredModel, TrainingJob } from '../../types';

interface ModelComparisonViewProps {
  models: RegisteredModel[];
  jobs: TrainingJob[];
  evaluations: EvaluationResult[];
}

export const ModelComparisonView: React.FC<ModelComparisonViewProps> = ({
  models,
  jobs,
  evaluations,
}) => {
  const [leftId, setLeftId] = useState(jobs[0]?.id || '');
  const [rightId, setRightId] = useState(jobs[1]?.id || jobs[0]?.id || '');
  const [prompt, setPrompt] = useState('');
  const [busy, setBusy] = useState(false);
  const [leftReply, setLeftReply] = useState('');
  const [rightReply, setRightReply] = useState('');
  const [error, setError] = useState<string | null>(null);

  const left = jobs.find((j) => j.id === leftId) || jobs[0];
  const right = jobs.find((j) => j.id === rightId) || jobs[1] || jobs[0];

  async function runCompare(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || !left || !right) return;
    setBusy(true);
    setError(null);
    setLeftReply('');
    setRightReply('');
    try {
      const [r1, r2] = await Promise.all([
        fetch('/api/assistant/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: prompt,
            systemPrompt: `Respond concisely in the style of model "${left.config.baseModelName}" fine-tuned via ${left.method} on "${left.config.datasetName}".`,
          }),
        }),
        fetch('/api/assistant/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: prompt,
            systemPrompt: `Respond concisely in the style of model "${right.config.baseModelName}" fine-tuned via ${right.method} on "${right.config.datasetName}".`,
          }),
        }),
      ]);
      const d1 = await r1.json();
      const d2 = await r2.json();
      if (!r1.ok) throw new Error(d1.error || 'Comparison failed');
      if (!r2.ok) throw new Error(d2.error || 'Comparison failed');
      setLeftReply(d1.reply);
      setRightReply(d2.reply);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to compare responses');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div>
        <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
          Model Comparison Workspace
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Compare architectures, training methods, hyperparameters, losses, and prompt outputs side by side.
        </p>
      </div>

      {/* Selector Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <label className="block text-[11px] text-slate-500 mb-1">Model / Run A</label>
          <select
            value={leftId}
            onChange={(e) => setLeftId(e.target.value)}
            className="w-full px-3 py-2 text-xs font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.name} ({j.method})
              </option>
            ))}
          </select>
        </div>
        <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <label className="block text-[11px] text-slate-500 mb-1">Model / Run B</label>
          <select
            value={rightId}
            onChange={(e) => setRightId(e.target.value)}
            className="w-full px-3 py-2 text-xs font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.name} ({j.method})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Matrix Table */}
      {left && right && (
        <div className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500">
                <th className="py-3 px-4 font-medium">Attribute</th>
                <th className="py-3 px-4 font-medium font-mono text-slate-900 dark:text-slate-100">{left.name}</th>
                <th className="py-3 px-4 font-medium font-mono text-slate-900 dark:text-slate-100">{right.name}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06] tabular-nums">
              {[
                ['Base Model', left.config.baseModelName, right.config.baseModelName],
                ['Training Method', left.method, right.method],
                ['Compute Provider', left.provider, right.provider],
                ['Dataset', left.config.datasetName, right.config.datasetName],
                ['LoRA Rank / Alpha', `r=${left.config.loraRank} / α=${left.config.loraAlpha}`, `r=${right.config.loraRank} / α=${right.config.loraAlpha}`],
                ['Learning Rate', String(left.config.learningRate), String(right.config.learningRate)],
                ['Latest Train Loss', left.latestTrainLoss?.toFixed(4) ?? '—', right.latestTrainLoss?.toFixed(4) ?? '—'],
                ['Latest Val Loss', left.latestValLoss?.toFixed(4) ?? '—', right.latestValLoss?.toFixed(4) ?? '—'],
                ['Duration', left.durationSec ? `${Math.round(left.durationSec / 60)} min` : '—', right.durationSec ? `${Math.round(right.durationSec / 60)} min` : '—'],
                ['Compute Cost', left.provider === 'google-colab' || left.provider === 'kaggle' ? '$0.00 (Free Quota)' : 'Optional', right.provider === 'google-colab' || right.provider === 'kaggle' ? '$0.00 (Free Quota)' : 'Optional'],
                ['Provenance', left.provenance, right.provenance],
              ].map(([k, v1, v2]) => (
                <tr key={k}>
                  <td className="py-2.5 px-4 text-slate-500">{k}</td>
                  <td className="py-2.5 px-4 font-mono">{v1}</td>
                  <td className="py-2.5 px-4 font-mono">{v2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Side-by-Side Prompt Testing */}
      <form
        onSubmit={runCompare}
        className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4"
      >
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Scale className="w-4 h-4 text-emerald-500" />
          <span>Side-by-Side Prompt Comparison (Optional Server-Side Preview)</span>
        </div>
        <div className="flex gap-2">
          <input
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter one prompt to compare both configurations..."
            className="flex-1 px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <button
            type="submit"
            disabled={busy || !prompt.trim()}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 text-white text-xs font-medium disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5" />
            <span>{busy ? 'Comparing...' : 'Compare'}</span>
          </button>
        </div>
        {error && <div className="text-xs text-rose-500">{error}</div>}
        {(leftReply || rightReply) && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="p-3.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
              <div className="font-mono text-[11px] text-slate-500 mb-1.5">{left?.name}</div>
              <p className="whitespace-pre-wrap leading-relaxed">{leftReply}</p>
            </div>
            <div className="p-3.5 rounded bg-emerald-500/5 border border-emerald-500/20">
              <div className="font-mono text-[11px] text-emerald-500 mb-1.5">{right?.name}</div>
              <p className="whitespace-pre-wrap leading-relaxed">{rightReply}</p>
            </div>
          </div>
        )}
        <p className="text-[11px] text-slate-500">
          Catalog currently tracks {models.length} registered model(s) and {evaluations.length} evaluation report(s). Real weight-level inference executes in your Colab/Kaggle notebook or local vLLM/llama.cpp deployment.
        </p>
      </form>
    </div>
  );
};

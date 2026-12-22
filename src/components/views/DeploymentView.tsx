import React, { useState } from 'react';
import { Check, Copy, Plus, Rocket, Trash2 } from 'lucide-react';
import type { DeploymentRecord, RegisteredModel } from '../../types';

interface DeploymentViewProps {
  projectId: string;
  deployments: DeploymentRecord[];
  models: RegisteredModel[];
  onRefresh: () => void;
}

export const DeploymentView: React.FC<DeploymentViewProps> = ({
  projectId,
  deployments,
  models,
  onRefresh,
}) => {
  const [showAdd, setShowAdd] = useState(false);
  const [name, setName] = useState('');
  const [engine, setEngine] = useState<DeploymentRecord['engine']>('vLLM');
  const [modelId, setModelId] = useState(models[0]?.id || '');
  const [oneTimeKey, setOneTimeKey] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  async function createDeployment(e: React.FormEvent) {
    e.preventDefault();
    const model = models.find((m) => m.id === modelId);
    const res = await fetch('/api/deployments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: name || `${engine.toLowerCase()}-server`,
        engine,
        modelId,
        modelName: model?.name || 'Custom Adapter',
        target: 'Local Inference',
      }),
    });
    if (res.ok) {
      const data = await res.json();
      setOneTimeKey(data.oneTimeApiKey || null);
      setShowAdd(false);
      setName('');
      onRefresh();
    }
  }

  async function removeDeployment(id: string) {
    await fetch(`/api/deployments/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Model Deployment Studio
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Generate OpenAI-compatible launch recipes for vLLM, llama.cpp (GGUF), and Transformers inference servers.
          </p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Endpoint Config</span>
        </button>
      </div>

      {oneTimeKey && (
        <div className="p-4 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-xs space-y-1">
          <div className="font-semibold text-emerald-600 dark:text-emerald-400">
            Endpoint API key generated (shown once):
          </div>
          <code className="block font-mono text-slate-900 dark:text-white break-all">{oneTimeKey}</code>
          <button onClick={() => setOneTimeKey(null)} className="text-[11px] underline text-slate-500">
            Dismiss
          </button>
        </div>
      )}

      {showAdd && (
        <form
          onSubmit={createDeployment}
          className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 grid grid-cols-1 md:grid-cols-4 gap-3 text-xs"
        >
          <input
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Endpoint name"
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <select
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name}</option>
            ))}
          </select>
          <select
            value={engine}
            onChange={(e) => setEngine(e.target.value as DeploymentRecord['engine'])}
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            <option value="vLLM">vLLM (Merged 16-bit)</option>
            <option value="llama.cpp">llama.cpp (GGUF Q4_K_M)</option>
            <option value="Transformers">Transformers (LoRA)</option>
          </select>
          <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white font-medium">
            Create Recipe
          </button>
        </form>
      )}

      <div className="space-y-4">
        {deployments.map((d) => (
          <div
            key={d.id}
            className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-2 text-sm font-mono font-semibold">
                  <Rocket className="w-4 h-4 text-emerald-500" />
                  <span>{d.name}</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                  {d.engine} · {d.modelName} · {d.target} · {d.status} · Rate limit {d.rateLimitRpm} rpm · Key {d.maskedApiKey}
                </div>
              </div>
              <button
                onClick={() => removeDeployment(d.id)}
                className="p-1.5 text-slate-400 hover:text-rose-500"
                title="Remove deployment config"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
            <div className="text-xs font-mono text-slate-500">{d.endpointUrl}</div>
            <div className="flex items-center gap-2 bg-slate-950 p-3 rounded-md overflow-x-auto">
              <code className="flex-1 text-xs font-mono text-emerald-300 whitespace-nowrap">
                {d.launchCommand}
              </code>
              <button
                onClick={() => {
                  navigator.clipboard.writeText(d.launchCommand);
                  setCopiedId(d.id);
                  setTimeout(() => setCopiedId(null), 1500);
                }}
                className="p-1.5 text-slate-400 hover:text-white shrink-0"
                title="Copy command"
              >
                {copiedId === d.id ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

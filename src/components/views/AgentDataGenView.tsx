import React, { useState } from 'react';
import { ArrowUpRight, Plus, Sparkles, Trash2 } from 'lucide-react';
import type { AgentDataSample } from '../../types';

interface AgentDataGenViewProps {
  projectId: string;
  samples: AgentDataSample[];
  onRefresh: () => void;
}

const CATEGORIES: AgentDataSample['category'][] = [
  'Tool Selection',
  'Function Calling',
  'Multi-Step Task',
  'Agent Trajectory',
  'Task Planning',
  'Error Recovery',
  'Structured Output',
];

export const AgentDataGenView: React.FC<AgentDataGenViewProps> = ({
  projectId,
  samples,
  onRefresh,
}) => {
  const [category, setCategory] = useState<AgentDataSample['category']>('Tool Selection');
  const [prompt, setPrompt] = useState('');
  const [toolName, setToolName] = useState('knowledge_search');
  const [toolArgsJson, setToolArgsJson] = useState('{"query": "inflation"}');
  const [expectedResponse, setExpectedResponse] = useState('');
  const [rejectedResponse, setRejectedResponse] = useState('');
  const [synthTopic, setSynthTopic] = useState('economic research and dataset validation');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function addManual(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    const res = await fetch('/api/agent-data', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        category,
        prompt,
        toolName,
        toolArgsJson,
        expectedResponse,
        rejectedResponse,
      }),
    });
    if (res.ok) {
      setPrompt('');
      setExpectedResponse('');
      setRejectedResponse('');
      setNotice('Sample validated and saved.');
      onRefresh();
    }
  }

  async function generateSynthetic() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res = await fetch('/api/agent-data/synthetic', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ projectId, category, topic: synthTopic, count: 2 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Synthetic generation failed');
      setNotice(`Generated ${data.samples?.length || 0} synthetic sample(s).`);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to generate synthetic data');
    } finally {
      setBusy(false);
    }
  }

  async function exportDataset(formatType: 'SFT' | 'DPO') {
    const res = await fetch('/api/agent-data/export-dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ projectId, formatType }),
    });
    if (res.ok) {
      const ds = await res.json();
      setNotice(`Converted to "${ds.name}" in Dataset Studio!`);
      onRefresh();
    }
  }

  async function removeSample(id: string) {
    await fetch(`/api/agent-data/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            AI Agent Training Data Generator
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Build validated tool-calling, trajectory, and error-recovery datasets and convert directly into Unsloth SFT or DPO JSONL.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => exportDataset('SFT')}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-emerald-600 text-white text-xs font-medium"
          >
            <ArrowUpRight className="w-3.5 h-3.5" />
            <span>Export as SFT</span>
          </button>
          <button
            onClick={() => exportDataset('DPO')}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium"
          >
            <ArrowUpRight className="w-3.5 h-3.5" />
            <span>Export as DPO</span>
          </button>
        </div>
      </div>

      {notice && (
        <div className="p-3 rounded bg-emerald-500/10 border border-emerald-500/20 text-xs text-emerald-600 dark:text-emerald-400">
          {notice}
        </div>
      )}
      {error && (
        <div className="p-3 rounded bg-rose-500/10 border border-rose-500/20 text-xs text-rose-500">
          {error}
        </div>
      )}

      {/* Synthetic Generator Bar */}
      <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col sm:flex-row gap-3 items-stretch sm:items-center">
        <input
          value={synthTopic}
          onChange={(e) => setSynthTopic(e.target.value)}
          placeholder="Topic for optional synthetic generation..."
          className="flex-1 px-3 py-2 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
        />
        <button
          disabled={busy}
          onClick={generateSynthetic}
          className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded bg-slate-900 dark:bg-blue-600 text-white text-xs font-medium disabled:opacity-50 whitespace-nowrap"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>{busy ? 'Generating...' : 'Generate Synthetic (Optional LLM)'}</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <form
          onSubmit={addManual}
          className="lg:col-span-5 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 text-xs h-fit"
        >
          <h2 className="text-sm font-display font-semibold">Add Manual Sample</h2>
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value as AgentDataSample['category'])}
            className="w-full px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            {CATEGORIES.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
          <textarea
            required
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="User / task prompt..."
            className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <div className="grid grid-cols-2 gap-2">
            <input
              value={toolName}
              onChange={(e) => setToolName(e.target.value)}
              placeholder="Tool name"
              className="px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <input
              value={toolArgsJson}
              onChange={(e) => setToolArgsJson(e.target.value)}
              placeholder='{"arg": "val"}'
              className="px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <textarea
            required
            rows={2}
            value={expectedResponse}
            onChange={(e) => setExpectedResponse(e.target.value)}
            placeholder="Expected / chosen agent response..."
            className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <textarea
            rows={2}
            value={rejectedResponse}
            onChange={(e) => setRejectedResponse(e.target.value)}
            placeholder="Optional rejected response (for DPO/GRPO pairs)"
            className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <button
            type="submit"
            className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded bg-emerald-600 text-white font-medium"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Validate & Add Sample</span>
          </button>
        </form>

        <div className="lg:col-span-7 space-y-3">
          {samples.map((s) => (
            <div
              key={s.id}
              className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2 text-xs"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="text-[11px] text-slate-500">
                  {s.category} · {s.source} · {s.validated ? 'Valid JSON' : 'Check toolArgsJson'}
                </div>
                <button onClick={() => removeSample(s.id)} className="text-slate-400 hover:text-rose-500">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="font-medium text-slate-900 dark:text-slate-100">{s.prompt}</div>
              {s.toolName && (
                <div className="font-mono text-[11px] text-sky-500">
                  tool: {s.toolName}({s.toolArgsJson || '{}'})
                </div>
              )}
              <div className="p-2.5 rounded bg-emerald-500/5 border border-emerald-500/20 text-slate-700 dark:text-slate-300">
                {s.expectedResponse}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

import React, { useState } from 'react';
import { ArrowUpRight, Plus } from 'lucide-react';
import type { AgentEvalTask, AgentRecord } from '../../types';

interface AgentPerfLabViewProps {
  projectId: string;
  agents: AgentRecord[];
  tasks: AgentEvalTask[];
  onRefresh: () => void;
}

export const AgentPerfLabView: React.FC<AgentPerfLabViewProps> = ({
  projectId,
  agents,
  tasks,
  onRefresh,
}) => {
  const [showAdd, setShowAdd] = useState(false);
  const [taskName, setTaskName] = useState('');
  const [agentId, setAgentId] = useState(agents[0]?.id || '');
  const [inputPrompt, setInputPrompt] = useState('');
  const [selectedTool, setSelectedTool] = useState('knowledge_search');
  const [toolArguments, setToolArguments] = useState('{"query": ""}');
  const [finalAnswer, setFinalAnswer] = useState('');
  const [notice, setNotice] = useState<string | null>(null);

  const completedPct = tasks.length
    ? Math.round((tasks.filter((t) => t.taskCompleted).length / tasks.length) * 100)
    : 0;
  const toolAccPct = tasks.length
    ? Math.round((tasks.filter((t) => t.toolCorrect).length / tasks.length) * 100)
    : 0;
  const avgLatency = tasks.length
    ? Math.round(tasks.reduce((a, t) => a + t.latencyMs, 0) / tasks.length)
    : 0;

  async function addEval(e: React.FormEvent) {
    e.preventDefault();
    await fetch('/api/agent-evals', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        agentId,
        taskName,
        inputPrompt,
        selectedTool,
        toolArguments,
        finalAnswer,
      }),
    });
    setShowAdd(false);
    setTaskName('');
    setInputPrompt('');
    setFinalAnswer('');
    onRefresh();
  }

  async function rateTask(id: string, rating: 'Approved' | 'Needs Improvement' | 'Rejected') {
    await fetch(`/api/agent-evals/${id}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ humanRating: rating }),
    });
    onRefresh();
  }

  async function promoteToTraining(id: string) {
    const res = await fetch(`/api/agent-evals/${id}/to-sample`, { method: 'POST' });
    if (res.ok) {
      setNotice('Execution trace added to Agent Data Generator for Unsloth training!');
      onRefresh();
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Agent Performance Lab
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Inspect full tool-calling execution traces, record human ratings, and convert winning traces into fine-tuning datasets.
          </p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Log Eval Trace</span>
        </button>
      </div>

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          ['Evaluated Tasks', tasks.length],
          ['Task Completion', `${completedPct}%`],
          ['Tool Selection Acc', `${toolAccPct}%`],
          ['Avg Latency', `${avgLatency} ms`],
        ].map(([l, v]) => (
          <div key={l as string} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
            <div className="text-xs text-slate-500">{l}</div>
            <div className="text-2xl font-mono font-semibold tabular-nums mt-1">{v}</div>
          </div>
        ))}
      </div>

      {notice && (
        <div className="p-3 rounded bg-emerald-500/10 border border-emerald-500/20 text-xs text-emerald-500">
          {notice}
        </div>
      )}

      {showAdd && (
        <form onSubmit={addEval} className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-3 text-xs">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <input required value={taskName} onChange={(e) => setTaskName(e.target.value)} placeholder="Task name" className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
            <select value={agentId} onChange={(e) => setAgentId(e.target.value)} className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
              {agents.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select>
            <input value={selectedTool} onChange={(e) => setSelectedTool(e.target.value)} placeholder="Selected tool" className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
          </div>
          <input required value={inputPrompt} onChange={(e) => setInputPrompt(e.target.value)} placeholder="Agent input prompt" className="w-full px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
          <input value={toolArguments} onChange={(e) => setToolArguments(e.target.value)} placeholder="Tool arguments JSON" className="w-full px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
          <textarea required rows={2} value={finalAnswer} onChange={(e) => setFinalAnswer(e.target.value)} placeholder="Final agent answer" className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowAdd(false)} className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]">Cancel</button>
            <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">Save Trace</button>
          </div>
        </form>
      )}

      {/* Trace Cards */}
      <div className="space-y-4">
        {tasks.map((t) => (
          <div key={t.id} className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-sm font-semibold">{t.taskName}</div>
                <div className="text-[11px] text-slate-500 tabular-nums">
                  {t.agentName} · {t.latencyMs} ms · {t.tokensUsed} tokens · Rating: {t.humanRating || 'Pending'}
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {(['Approved', 'Needs Improvement', 'Rejected'] as const).map((r) => (
                  <button
                    key={r}
                    onClick={() => rateTask(t.id, r)}
                    className={`px-2.5 py-1 rounded text-[11px] border ${
                      t.humanRating === r
                        ? 'bg-emerald-600/15 border-emerald-500/40 text-emerald-500'
                        : 'border-slate-200 dark:border-white/[0.1] text-slate-500'
                    }`}
                  >
                    {r}
                  </button>
                ))}
                <button
                  onClick={() => promoteToTraining(t.id)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-900 dark:bg-emerald-600 text-white text-[11px]"
                >
                  <ArrowUpRight className="w-3 h-3" />
                  <span>To Dataset</span>
                </button>
              </div>
            </div>

            {/* Step-by-step Execution Trace */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-2 font-mono text-[11px]">
              <div className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24]">
                <div className="text-slate-500 mb-1">1. Input Prompt</div>
                <div className="font-sans text-slate-800 dark:text-slate-200">{t.inputPrompt}</div>
              </div>
              <div className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24]">
                <div className="text-sky-500 mb-1">2. Tool Call ({t.selectedTool})</div>
                <div className="text-slate-400 break-all">{t.toolArguments}</div>
                <div className="font-sans text-slate-500 mt-1">{t.toolResult}</div>
              </div>
              <div className="p-2.5 rounded bg-emerald-500/5 border border-emerald-500/20">
                <div className="text-emerald-500 mb-1">3. Final Answer</div>
                <div className="font-sans text-slate-800 dark:text-slate-200">{t.finalAnswer}</div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

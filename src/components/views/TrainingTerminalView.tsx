import React, { useMemo, useState } from 'react';
import {
  Ban,
  Download,
  RefreshCw,
  Search,
  ShieldAlert,
  Terminal,
} from 'lucide-react';
import type { TrainingJob } from '../../types';
import { downloadTextFile } from '../../lib/download';

interface TrainingTerminalViewProps {
  jobs: TrainingJob[];
  onRefresh: () => void;
}

type LogLevel = 'ALL' | 'INFO' | 'WARN' | 'ERROR' | 'CHECKPOINT';

function classifyLog(line: string): Exclude<LogLevel, 'ALL'> {
  const upper = line.toUpperCase();
  if (upper.includes('ERROR') || upper.includes('FAIL') || upper.includes('OOM')) return 'ERROR';
  if (upper.includes('WARN') || upper.includes('RETRY')) return 'WARN';
  if (upper.includes('CHECKPOINT') || upper.includes('SAVED') || upper.includes('ADAPTER')) {
    return 'CHECKPOINT';
  }
  return 'INFO';
}

function logColor(level: Exclude<LogLevel, 'ALL'>): string {
  switch (level) {
    case 'ERROR':
      return 'text-rose-400';
    case 'WARN':
      return 'text-amber-300';
    case 'CHECKPOINT':
      return 'text-emerald-400';
    default:
      return 'text-slate-300';
  }
}

export const TrainingTerminalView: React.FC<TrainingTerminalViewProps> = ({
  jobs,
  onRefresh,
}) => {
  const [selectedJobId, setSelectedJobId] = useState<string>(jobs[0]?.id || '');
  const [search, setSearch] = useState('');
  const [levelFilter, setLevelFilter] = useState<LogLevel>('ALL');
  const [busyId, setBusyId] = useState<string | null>(null);

  const activeJob = jobs.find((j) => j.id === selectedJobId) || jobs[0];

  const parsedLogs = useMemo(() => {
    const raw = activeJob?.logs || [];
    return raw
      .map((line, idx) => ({ idx, line, level: classifyLog(line) }))
      .filter((entry) => {
        if (levelFilter !== 'ALL' && entry.level !== levelFilter) return false;
        if (search.trim() && !entry.line.toLowerCase().includes(search.toLowerCase())) return false;
        return true;
      });
  }, [activeJob, levelFilter, search]);

  const queueJobs = useMemo(() => {
    const rank = { High: 0, Normal: 1, Low: 2 } as const;
    return [...jobs].sort(
      (a, b) => (rank[a.priority || 'Normal'] ?? 1) - (rank[b.priority || 'Normal'] ?? 1)
    );
  }, [jobs]);

  async function updatePriority(jobId: string, priority: 'Low' | 'Normal' | 'High') {
    setBusyId(jobId);
    try {
      await fetch(`/api/jobs/${jobId}/priority`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ priority }),
      });
      onRefresh();
    } finally {
      setBusyId(null);
    }
  }

  async function retryJob(jobId: string) {
    setBusyId(jobId);
    try {
      await fetch(`/api/jobs/${jobId}/retry`, { method: 'POST' });
      onRefresh();
    } finally {
      setBusyId(null);
    }
  }

  async function cancelJob(jobId: string) {
    setBusyId(jobId);
    try {
      await fetch(`/api/jobs/${jobId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: 'Cancelled' }),
      });
      onRefresh();
    } finally {
      setBusyId(null);
    }
  }

  function downloadLogs() {
    if (!activeJob) return;
    downloadTextFile(
      `${activeJob.name.replace(/[^a-z0-9_-]/gi, '_')}.log`,
      activeJob.logs.join('\n'),
      'text/plain'
    );
  }

  return (
    <div className="max-w-[1440px] mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Training Terminal & Job Queue
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Read-only log inspection for imported and exported Unsloth runs, plus priority queue management.
          </p>
        </div>
        <button
          onClick={downloadLogs}
          disabled={!activeJob}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-50 self-start sm:self-auto"
        >
          <Download className="w-3.5 h-3.5" />
          <span>Download .log</span>
        </button>
      </div>

      {/* Explicit security boundary notice */}
      <div className="p-3 rounded-lg bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/25 flex items-start gap-2.5 text-xs text-amber-800 dark:text-amber-200">
        <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold">Read-Only Log Viewer:</span> This terminal strictly displays stored and imported training logs. No host OS shell commands are executed or exposed from the browser. External Colab and Kaggle notebooks run inside their own authorized runtimes.
        </div>
      </div>

      {/* Terminal Panel */}
      <section className="rounded-lg overflow-hidden border border-slate-200 dark:border-white/[0.08] bg-[#0b0e14]">
        <div className="px-3.5 py-2.5 bg-[#12151d] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs text-slate-200">
            <Terminal className="w-3.5 h-3.5 text-emerald-400" />
            <select
              value={activeJob?.id || ''}
              onChange={(e) => setSelectedJobId(e.target.value)}
              className="bg-[#0b0e14] border border-white/[0.12] rounded px-2 py-1 text-xs font-mono text-slate-100"
            >
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.name} · {j.method} · {j.provider}
                </option>
              ))}
            </select>
            {activeJob && (
              <span className="text-[11px] text-slate-400 font-mono">
                {activeJob.status} · {activeJob.provenance}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="w-3 h-3 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search logs..."
                className="pl-7 pr-2.5 py-1 text-[11px] rounded bg-[#0b0e14] border border-white/[0.12] text-slate-200 w-40"
              />
            </div>
            <div className="flex items-center rounded border border-white/[0.1] overflow-hidden text-[11px]">
              {(['ALL', 'INFO', 'WARN', 'ERROR', 'CHECKPOINT'] as LogLevel[]).map((lvl) => (
                <button
                  key={lvl}
                  onClick={() => setLevelFilter(lvl)}
                  className={`px-2 py-1 font-mono transition-colors ${
                    levelFilter === lvl
                      ? 'bg-emerald-600 text-white'
                      : 'bg-[#0b0e14] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="p-4 max-h-80 overflow-y-auto font-mono text-[11px] leading-relaxed space-y-1">
          {parsedLogs.length === 0 ? (
            <div className="text-slate-500 py-8 text-center">
              No log entries match the current filter.
            </div>
          ) : (
            parsedLogs.map((entry) => (
              <div key={entry.idx} className="flex items-start gap-3 hover:bg-white/[0.03] px-1.5 rounded">
                <span className="text-slate-600 select-none tabular-nums w-7 text-right shrink-0">
                  {entry.idx + 1}
                </span>
                <span className={`w-20 shrink-0 ${logColor(entry.level)}`}>
                  [{entry.level}]
                </span>
                <span className="text-slate-200 break-all">{entry.line}</span>
              </div>
            ))
          )}
        </div>
      </section>

      {/* Training Job Queue */}
      <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
          <div>
            <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
              Training Job Queue
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Jobs ordered by priority. Colab and Kaggle entries represent externally executed notebooks.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            {queueJobs.length} queued / tracked
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500 dark:text-slate-400">
              <tr className="text-left">
                <th className="py-2.5 px-4 font-medium">Job</th>
                <th className="py-2.5 px-3 font-medium">Execution</th>
                <th className="py-2.5 px-3 font-medium">Status</th>
                <th className="py-2.5 px-3 font-medium">Priority</th>
                <th className="py-2.5 px-3 font-medium text-right">Retries</th>
                <th className="py-2.5 px-4 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
              {queueJobs.map((job) => {
                const isExternal = job.provider === 'google-colab' || job.provider === 'kaggle';
                return (
                  <tr
                    key={job.id}
                    className="hover:bg-slate-50 dark:hover:bg-white/[0.02]"
                  >
                    <td className="py-2.5 px-4">
                      <button
                        onClick={() => setSelectedJobId(job.id)}
                        className="font-mono font-medium text-slate-900 dark:text-slate-100 hover:text-emerald-500 text-left"
                      >
                        {job.name}
                      </button>
                      <div className="text-[11px] text-slate-500">
                        {job.method} · {job.config.baseModelName}
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-slate-600 dark:text-slate-300">
                      {job.provider}
                      {isExternal && (
                        <span className="block text-[10px] text-amber-600 dark:text-amber-400">
                          External Free-First Runtime
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                      {job.status}
                    </td>
                    <td className="py-2.5 px-3">
                      <select
                        value={job.priority || 'Normal'}
                        disabled={busyId === job.id}
                        onChange={(e) =>
                          updatePriority(job.id, e.target.value as 'Low' | 'Normal' | 'High')
                        }
                        className="px-2 py-1 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1] text-xs"
                      >
                        <option value="High">High</option>
                        <option value="Normal">Normal</option>
                        <option value="Low">Low</option>
                      </select>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                      {job.retryCount || 0}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => retryJob(job.id)}
                          disabled={busyId === job.id}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 dark:border-white/[0.12] hover:bg-slate-100 dark:hover:bg-white/[0.06] text-[11px]"
                        >
                          <RefreshCw className="w-3 h-3" />
                          <span>Retry</span>
                        </button>
                        <button
                          onClick={() => cancelJob(job.id)}
                          disabled={busyId === job.id || job.status === 'Cancelled'}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-rose-300/60 dark:border-rose-500/30 text-rose-600 dark:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-500/10 text-[11px] disabled:opacity-40"
                        >
                          <Ban className="w-3 h-3" />
                          <span>Cancel</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};

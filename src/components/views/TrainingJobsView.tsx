import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Check, Copy, Trash2, Upload } from 'lucide-react';
import type { JobStatus, TrainingJob } from '../../types';

interface TrainingJobsViewProps {
  jobs: TrainingJob[];
  onRefresh: () => void;
  onOpenNotebook: (notebookId?: string) => void;
}

const SAMPLE_TRAINER_STATE = JSON.stringify(
  {
    log_history: [
      { step: 10, loss: 1.82, eval_loss: 1.76, learning_rate: 0.0002, grad_norm: 1.31 },
      { step: 20, loss: 1.41, eval_loss: 1.39, learning_rate: 0.00018, grad_norm: 1.05 },
      { step: 40, loss: 1.04, eval_loss: 1.08, learning_rate: 0.00012, grad_norm: 0.82 },
      { step: 60, loss: 0.81, eval_loss: 0.88, learning_rate: 0.00006, grad_norm: 0.65 },
      { step: 80, loss: 0.67, eval_loss: 0.74, learning_rate: 0.00002, grad_norm: 0.52 },
    ],
  },
  null,
  2
);

export const TrainingJobsView: React.FC<TrainingJobsViewProps> = ({
  jobs,
  onRefresh,
  onOpenNotebook,
}) => {
  const [selectedId, setSelectedId] = useState<string>(jobs[0]?.id || '');
  const [importText, setImportText] = useState('');
  const [showImport, setShowImport] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [lastWsEvent, setLastWsEvent] = useState<string | null>(null);

  useEffect(() => {
    let closed = false;
    let socket: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(`${proto}//${window.location.host}/ws/training`);
      socket.onopen = () => setWsConnected(true);
      socket.onmessage = (evt) => {
        try {
          const data = JSON.parse(String(evt.data)) as { event?: string; job_id?: string; status?: string };
          if (data.event && data.event !== 'connected') {
            setLastWsEvent(`${data.event} · ${data.job_id || ''} -> ${data.status || ''}`.trim());
            onRefresh();
          }
        } catch {
          // ignore malformed messages
        }
      };
      socket.onclose = () => {
        setWsConnected(false);
        if (!closed) {
          retryTimer = setTimeout(connect, 4000);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      socket?.close();
    };
  }, [onRefresh]);

  const active = jobs.find((j) => j.id === selectedId) || jobs[0];

  async function handleImport(e: React.FormEvent) {
    e.preventDefault();
    if (!active) return;
    setImportError(null);
    const res = await fetch(`/api/jobs/${active.id}/import-metrics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ raw: importText }),
    });
    const data = await res.json();
    if (!res.ok) {
      setImportError(data.error || 'Import failed');
      return;
    }
    setShowImport(false);
    setImportText('');
    onRefresh();
  }

  function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setImportText(String(reader.result || ''));
    reader.readAsText(file);
  }

  async function updateStatus(id: string, status: JobStatus) {
    await fetch(`/api/jobs/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    });
    onRefresh();
  }

  async function handleDelete(id: string) {
    await fetch(`/api/jobs/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Training Jobs
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Manage exported Colab/Kaggle runs, inspect loss curves, and import real Hugging Face <code>trainer_state.json</code> logs.
          </p>
        </div>
        {active && (
          <button
            onClick={() => setShowImport((v) => !v)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Import Real Metrics</span>
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Jobs list */}
        <div className="lg:col-span-4 space-y-2">
          {jobs.map((job) => (
            <button
              key={job.id}
              onClick={() => setSelectedId(job.id)}
              className={`w-full text-left p-3.5 rounded-lg border transition-colors ${
                active?.id === job.id
                  ? 'bg-emerald-500/10 border-emerald-500/40'
                  : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08] hover:border-slate-300 dark:hover:border-white/20'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-mono font-semibold truncate text-slate-900 dark:text-slate-100">
                  {job.name}
                </span>
                <span className="text-[11px] text-slate-500 whitespace-nowrap">{job.status}</span>
              </div>
              <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                {job.method} · {job.provider} · {job.provenance}
              </div>
              <div className="mt-2 h-1.5 rounded-full bg-slate-200 dark:bg-white/[0.08] overflow-hidden">
                <div className="h-full bg-emerald-500" style={{ width: `${job.progressPct}%` }} />
              </div>
            </button>
          ))}
        </div>

        {/* Selected Job Console (M-Courtyard style) */}
        <div className="lg:col-span-8 space-y-4">
          {!active ? (
            <div className="p-10 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-center text-xs text-slate-500">
              No training jobs yet. Configure one in Unsloth Training.
            </div>
          ) : (
            <>
              <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-mono font-semibold text-slate-900 dark:text-white">
                      {active.name}
                    </h2>
                    <div className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                      {active.config.baseModelId} · LoRA r={active.config.loraRank} α={active.config.loraAlpha} · {active.provenance}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <select
                      value={active.status}
                      onChange={(e) => updateStatus(active.id, e.target.value as JobStatus)}
                      className="px-2.5 py-1 text-xs rounded bg-slate-100 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    >
                      {['Draft', 'Notebook Exported', 'Externally Running', 'Imported Metrics', 'Completed', 'Interrupted', 'Cancelled'].map((st) => (
                        <option key={st} value={st}>{st}</option>
                      ))}
                    </select>
                    {active.notebookId && (
                      <button
                        onClick={() => onOpenNotebook(active.notebookId)}
                        className="px-2.5 py-1 text-xs rounded border border-slate-200 dark:border-white/[0.1] hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                      >
                        Notebook
                      </button>
                    )}
                    <button
                      onClick={() => handleDelete(active.id)}
                      className="p-1.5 text-slate-400 hover:text-rose-500"
                      title="Delete job"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5 tabular-nums">
                    <span>
                      Progress: Step {active.currentStep} / {active.totalSteps}
                    </span>
                    <span className="font-mono">{active.progressPct}%</span>
                  </div>
                  <div className="h-2.5 rounded-full bg-slate-200 dark:bg-white/[0.08] overflow-hidden">
                    <div
                      className="h-full bg-blue-500 transition-all"
                      style={{ width: `${active.progressPct}%` }}
                    />
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-1.5 tabular-nums flex flex-wrap gap-x-3 gap-y-1">
                    <span>Latest Train Loss: {active.latestTrainLoss !== undefined ? active.latestTrainLoss.toFixed(4) : '—'}</span>
                    <span>Val Loss: {active.latestValLoss !== undefined ? active.latestValLoss.toFixed(4) : '—'}</span>
                    <span>GPU Utilization: Not available</span>
                    <span>GPU Memory: Not available</span>
                    <span className={wsConnected ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-400'}>
                      Stream: {wsConnected ? 'Live WS' : 'Reconnecting'}
                    </span>
                    {lastWsEvent && <span className="text-slate-400">({lastWsEvent})</span>}
                  </div>
                </div>
              </div>

              {showImport && (
                <form
                  onSubmit={handleImport}
                  className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/40 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-semibold">
                      Import outputs/trainer_state.json or Raw Training Log
                    </h3>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setImportText(SAMPLE_TRAINER_STATE)}
                        className="text-[11px] text-emerald-500 hover:underline"
                      >
                        Load Example JSON
                      </button>
                      <label className="px-2.5 py-1 text-[11px] rounded border border-slate-200 dark:border-white/[0.12] cursor-pointer">
                        Upload File
                        <input type="file" accept=".json,.log,.txt" onChange={handleFileUpload} className="hidden" />
                      </label>
                    </div>
                  </div>
                  <textarea
                    rows={5}
                    value={importText}
                    onChange={(e) => setImportText(e.target.value)}
                    placeholder='Paste Hugging Face trainer_state.json or lines like "step=40 loss=0.92 val_loss=0.98 lr=1.2e-4"'
                    className="w-full p-2.5 text-xs font-mono rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08]"
                  />
                  {importError && <div className="text-xs text-rose-500">{importError}</div>}
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setShowImport(false)}
                      className="px-3 py-1.5 text-xs rounded border border-slate-200 dark:border-white/[0.1]"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      className="px-4 py-1.5 text-xs font-medium rounded bg-emerald-600 text-white"
                    >
                      Parse & Save Metrics
                    </button>
                  </div>
                </form>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                  <h3 className="text-xs font-semibold mb-3">Loss Curve</h3>
                  {active.metrics.length === 0 ? (
                    <div className="h-56 flex items-center justify-center text-xs text-slate-500 text-center px-4">
                      Awaiting real metrics. Run your Colab/Kaggle notebook and click Import Real Metrics.
                    </div>
                  ) : (
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={active.metrics}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.14)" />
                          <XAxis dataKey="step" tick={{ fontSize: 10 }} stroke="#64748b" />
                          <YAxis tick={{ fontSize: 10 }} stroke="#64748b" />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#141821',
                              border: '1px solid rgba(255,255,255,0.1)',
                              fontSize: 11,
                            }}
                          />
                          <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#3b82f6" strokeWidth={2} dot={{ r: 2 }} />
                          <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#f59e0b" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 2 }} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>

                <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-xs font-semibold">Training Log</h3>
                    <button
                      onClick={() => {
                        navigator.clipboard.writeText(active.logs.join('\n'));
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1400);
                      }}
                      className="inline-flex items-center gap-1 text-[11px] text-slate-500 hover:text-slate-200"
                    >
                      {copied ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                      <span>{copied ? 'Copied' : 'Copy Log'}</span>
                    </button>
                  </div>
                  <pre className="flex-1 p-3 rounded bg-slate-950 text-blue-300 font-mono text-[11px] leading-relaxed overflow-auto max-h-56 whitespace-pre-wrap">
                    {active.logs.join('\n')}
                  </pre>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

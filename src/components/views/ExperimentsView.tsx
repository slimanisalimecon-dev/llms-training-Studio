import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Copy, Download, Eye, EyeOff, Search } from 'lucide-react';
import type { TrainingJob } from '../../types';
import { downloadTextFile } from '../../lib/download';

interface ExperimentsViewProps {
  jobs: TrainingJob[];
  onRefresh: () => void;
}

const CHART_DEFS: { key: 'trainLoss' | 'valLoss' | 'learningRate' | 'gradNorm'; title: string }[] = [
  { key: 'trainLoss', title: 'train/loss' },
  { key: 'valLoss', title: 'val/loss' },
  { key: 'learningRate', title: 'train/learning_rate' },
  { key: 'gradNorm', title: 'train/grad_norm' },
];

export const ExperimentsView: React.FC<ExperimentsViewProps> = ({ jobs, onRefresh }) => {
  const [search, setSearch] = useState('');
  const [metricSearch, setMetricSearch] = useState('');

  const visibleJobs = jobs.filter((j) => j.visibleInExperiments && j.metrics.length > 0);
  const filteredList = jobs.filter((j) =>
    j.name.toLowerCase().includes(search.toLowerCase())
  );

  const mergedSeries = useMemo(() => {
    const map = new Map<number, Record<string, number>>();
    for (const job of visibleJobs) {
      for (const m of job.metrics) {
        const entry = map.get(m.step) || { step: m.step };
        if (m.trainLoss !== undefined) entry[`${job.id}__trainLoss`] = m.trainLoss;
        if (m.valLoss !== undefined) entry[`${job.id}__valLoss`] = m.valLoss;
        if (m.learningRate !== undefined) entry[`${job.id}__learningRate`] = m.learningRate;
        if (m.gradNorm !== undefined) entry[`${job.id}__gradNorm`] = m.gradNorm;
        map.set(m.step, entry);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.step - b.step);
  }, [visibleJobs]);

  async function toggleRunVisibility(job: TrainingJob) {
    await fetch(`/api/jobs/${job.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ visibleInExperiments: !job.visibleInExperiments }),
    });
    onRefresh();
  }

  async function duplicateExperiment(jobId: string) {
    await fetch(`/api/jobs/${jobId}/duplicate`, { method: 'POST' });
    onRefresh();
  }

  function exportCsv() {
    const headers = ['step', ...visibleJobs.map((j) => `${j.name}_trainLoss`)];
    const rows = mergedSeries.map((pt) =>
      [pt.step, ...visibleJobs.map((j) => pt[`${j.id}__trainLoss`] ?? '')].join(',')
    );
    downloadTextFile('experiments_metrics.csv', [headers.join(','), ...rows].join('\n'), 'text/csv');
  }

  function exportJsonReport() {
    downloadTextFile(
      'experiments_report.json',
      JSON.stringify(
        visibleJobs.map((j) => ({
          id: j.id,
          name: j.name,
          method: j.method,
          provenance: j.provenance,
          config: j.config,
          metrics: j.metrics,
        })),
        null,
        2
      ),
      'application/json'
    );
  }

  const displayedCharts = CHART_DEFS.filter((c) =>
    c.title.toLowerCase().includes(metricSearch.toLowerCase())
  );

  return (
    <div className="max-w-[1440px] mx-auto space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Experiments & Metrics
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Multi-run comparison of imported and reference Unsloth training curves with reproducible config snapshots.
          </p>
        </div>
        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            onClick={exportJsonReport}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Report JSON</span>
          </button>
          <button
            onClick={exportCsv}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left Runs Sidebar (W&B style) */}
        <aside className="lg:col-span-3 p-3 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 h-fit">
          <div className="text-xs font-medium text-slate-500">
            {visibleJobs.length} run(s) plotted
          </div>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search runs..."
              className="w-full pl-8 pr-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <div className="divide-y divide-slate-200 dark:divide-white/[0.05]">
            {filteredList.map((job) => (
              <div key={job.id} className="py-2 flex items-center justify-between gap-2">
                <button
                  onClick={() => toggleRunVisibility(job)}
                  className="flex items-center gap-2 min-w-0 text-left"
                >
                  {job.visibleInExperiments ? (
                    <Eye className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  ) : (
                    <EyeOff className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                  )}
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: job.color }}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-mono truncate text-slate-900 dark:text-slate-100">
                      {job.name}
                    </div>
                    <div className="text-[10px] text-slate-500">{job.provenance}</div>
                  </div>
                </button>
                <button
                  onClick={() => duplicateExperiment(job.id)}
                  title="Duplicate reproducible config snapshot"
                  className="p-1 rounded text-slate-400 hover:text-emerald-500 hover:bg-emerald-50 dark:hover:bg-emerald-500/10 shrink-0"
                >
                  <Copy className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        </aside>

        {/* Right Multi-Chart Grid */}
        <div className="lg:col-span-9 space-y-4">
          <div className="relative max-w-md">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={metricSearch}
              onChange={(e) => setMetricSearch(e.target.value)}
              placeholder="Filter metric panels (loss, lr, grad_norm)..."
              className="w-full pl-9 pr-3 py-1.5 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {displayedCharts.map((ch) => (
              <div
                key={ch.key}
                className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
              >
                <div className="text-xs font-mono font-semibold text-slate-900 dark:text-slate-100 mb-3">
                  {ch.title}
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={mergedSeries}>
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
                      {visibleJobs.map((j) => (
                        <Line
                          key={j.id}
                          type="monotone"
                          dataKey={`${j.id}__${ch.key}`}
                          name={j.name}
                          stroke={j.color}
                          strokeWidth={2}
                          dot={false}
                          connectNulls
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            ))}
          </div>

          {/* Hyperparameter Comparison Table */}
          {visibleJobs.length > 0 && (
            <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-200 dark:border-white/[0.08] text-xs font-semibold text-slate-900 dark:text-white">
                Hyperparameter Snapshot Comparison
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px]">
                  <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500">
                    <tr className="text-left">
                      <th className="py-2 px-3 font-medium">Run</th>
                      <th className="py-2 px-3 font-medium">Method</th>
                      <th className="py-2 px-3 font-medium">Model</th>
                      <th className="py-2 px-3 font-medium text-right">LR</th>
                      <th className="py-2 px-3 font-medium text-right">LoRA r / α</th>
                      <th className="py-2 px-3 font-medium text-right">Batch × Accum</th>
                      <th className="py-2 px-3 font-medium text-right">Seq Len</th>
                      <th className="py-2 px-3 font-medium text-right">Train Loss</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-white/[0.05] font-mono tabular-nums">
                    {visibleJobs.map((j) => (
                      <tr key={j.id}>
                        <td className="py-2 px-3 text-slate-900 dark:text-slate-100 whitespace-nowrap">
                          <span
                            className="inline-block w-2 h-2 rounded-full mr-1.5"
                            style={{ backgroundColor: j.color }}
                          />
                          {j.name}
                        </td>
                        <td className="py-2 px-3 text-slate-600 dark:text-slate-300">{j.method}</td>
                        <td className="py-2 px-3 text-slate-500 truncate max-w-[180px]">
                          {j.config.baseModelName}
                        </td>
                        <td className="py-2 px-3 text-right">{j.config.learningRate}</td>
                        <td className="py-2 px-3 text-right">
                          {j.config.loraRank} / {j.config.loraAlpha}
                        </td>
                        <td className="py-2 px-3 text-right">
                          {j.config.batchSize} × {j.config.gradientAccumulation}
                        </td>
                        <td className="py-2 px-3 text-right">{j.config.maxSeqLength}</td>
                        <td className="py-2 px-3 text-right text-emerald-600 dark:text-emerald-400">
                          {j.latestTrainLoss !== undefined ? j.latestTrainLoss.toFixed(3) : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};

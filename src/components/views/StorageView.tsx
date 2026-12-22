import React, { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { HardDrive, Save } from 'lucide-react';
import type { RetentionPolicy } from '../../types';

interface StorageSummary {
  categories: { label: string; mb: number }[];
  totalMb: number;
  retentionPolicy: RetentionPolicy;
}

export const StorageView: React.FC = () => {
  const [summary, setSummary] = useState<StorageSummary | null>(null);
  const [policy, setPolicy] = useState<RetentionPolicy>({
    autoDeleteEnabled: false,
    keepCheckpointsDays: 30,
    keepLogsDays: 60,
    quotaGb: 25,
  });
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState('');

  const loadStorage = useCallback(async () => {
    const res = await fetch('/api/storage/summary');
    if (res.ok) {
      const data = (await res.json()) as StorageSummary;
      setSummary(data);
      setPolicy(data.retentionPolicy);
    }
  }, []);

  useEffect(() => {
    loadStorage();
  }, [loadStorage]);

  async function savePolicy(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setSavedMsg('');
    try {
      const res = await fetch('/api/storage/retention', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(policy),
      });
      if (res.ok) {
        await loadStorage();
        setSavedMsg('Retention policy saved.');
      }
    } finally {
      setSaving(false);
    }
  }

  const quotaMb = Math.max(1024, policy.quotaGb * 1024);
  const totalMb = summary?.totalMb || 0;
  const pct = Math.min(100, Number(((totalMb / quotaMb) * 100).toFixed(2)));

  return (
    <div className="max-w-[1440px] mx-auto space-y-6">
      <div>
        <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
          Storage Management
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Workspace footprint across datasets, model adapters, checkpoints, notebooks, knowledge chunks, and experiment metadata.
        </p>
      </div>

      {/* Quota bar */}
      <section className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-sm font-display font-semibold text-slate-900 dark:text-white">
            <HardDrive className="w-4 h-4 text-emerald-500" />
            <span>Workspace Quota Usage</span>
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-300">
            {(totalMb / 1024).toFixed(2)} GB / {policy.quotaGb} GB ({pct}%)
          </div>
        </div>
        <div className="w-full h-2.5 rounded-full bg-slate-100 dark:bg-white/[0.06] overflow-hidden">
          <div
            className={`h-full rounded-full transition-all ${
              pct > 85 ? 'bg-rose-500' : pct > 65 ? 'bg-amber-500' : 'bg-emerald-500'
            }`}
            style={{ width: `${Math.max(pct, 1)}%` }}
          />
        </div>
        <p className="text-[11px] text-slate-500">
          Values reflect registered metadata and local workspace artifacts. Large GGUF/adapter binaries hosted on Hugging Face Hub or Google Drive are tracked by reference size.
        </p>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Breakdown chart */}
        <section className="lg:col-span-7 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
          <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
            Usage by Category (MB)
          </h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.categories || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} stroke="#64748b" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748b" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#12151d',
                    border: '1px solid rgba(255,255,255,0.1)',
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="mb" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 pt-2 border-t border-slate-200 dark:border-white/[0.06]">
            {(summary?.categories || []).map((c) => (
              <div key={c.label} className="text-xs">
                <div className="text-slate-500">{c.label}</div>
                <div className="font-mono tabular-nums font-semibold text-slate-900 dark:text-white">
                  {c.mb.toLocaleString()} MB
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Retention Policy */}
        <section className="lg:col-span-5 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <form onSubmit={savePolicy} className="space-y-4">
            <div>
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
                Retention Policy
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                Auto-deletion is disabled by default so training artifacts are never removed unexpectedly.
              </p>
            </div>

            <label className="flex items-center justify-between gap-3 p-3 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] cursor-pointer">
              <div>
                <div className="text-xs font-medium text-slate-900 dark:text-slate-100">
                  Enable Automatic Cleanup
                </div>
                <div className="text-[11px] text-slate-500">
                  Prune expired intermediate checkpoints and logs on schedule
                </div>
              </div>
              <input
                type="checkbox"
                checked={policy.autoDeleteEnabled}
                onChange={(e) => setPolicy({ ...policy, autoDeleteEnabled: e.target.checked })}
                className="w-4 h-4 accent-emerald-600"
              />
            </label>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Keep Checkpoints (days)</span>
                <input
                  type="number"
                  min={7}
                  value={policy.keepCheckpointsDays}
                  onChange={(e) =>
                    setPolicy({ ...policy, keepCheckpointsDays: Number(e.target.value) })
                  }
                  className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Keep Logs (days)</span>
                <input
                  type="number"
                  min={7}
                  value={policy.keepLogsDays}
                  onChange={(e) => setPolicy({ ...policy, keepLogsDays: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
                />
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] text-slate-500">Workspace Quota (GB)</span>
              <input
                type="number"
                min={1}
                value={policy.quotaGb}
                onChange={(e) => setPolicy({ ...policy, quotaGb: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
            </label>

            <div className="flex items-center justify-between pt-2">
              <span className="text-[11px] text-emerald-600 dark:text-emerald-400">{savedMsg}</span>
              <button
                type="submit"
                disabled={saving}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{saving ? 'Saving...' : 'Save Policy'}</span>
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
};

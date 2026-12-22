import React, { useState } from 'react';
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { ChevronDown, ChevronRight, Download, Plus, Search, Sparkles, Trash2, Upload } from 'lucide-react';
import type { DatasetRecord } from '../../types';
import { downloadTextFile, formatBytes } from '../../lib/download';

interface DatasetStudioViewProps {
  projectId: string;
  datasets: DatasetRecord[];
  onRefresh: () => void;
}

const STARTER_SAMPLES: Record<string, string> = {
  'Instruction/Response': [
    JSON.stringify({
      instruction: 'Summarize the role of central banks in controlling inflation.',
      input: '',
      output: 'Central banks adjust policy interest rates and liquidity operations to anchor inflation expectations and stabilize purchasing power.',
    }),
    JSON.stringify({
      instruction: 'Explain why Unsloth lowers GPU memory usage during QLoRA.',
      input: '',
      output: 'Unsloth uses custom Triton kernels and 4-bit NF4 base weights alongside optimized gradient checkpointing.',
    }),
  ].join('\n'),
  'Preference Pairs': [
    JSON.stringify({
      prompt: 'How should I prevent overfitting in a small fine-tuning dataset?',
      chosen: 'Use a moderate LoRA rank (r=8 or 16), limit epochs (1–3), monitor validation loss, and include diverse examples.',
      rejected: 'Train for 20 epochs with zero validation checks.',
    }),
  ].join('\n'),
};

export const DatasetStudioView: React.FC<DatasetStudioViewProps> = ({
  projectId,
  datasets,
  onRefresh,
}) => {
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [expandedId, setExpandedId] = useState<string | null>(datasets[0]?.id || null);
  const [showUpload, setShowUpload] = useState(false);
  const [name, setName] = useState('');
  const [format, setFormat] = useState<'JSONL' | 'JSON' | 'CSV' | 'TXT'>('JSONL');
  const [templateType, setTemplateType] = useState<DatasetRecord['templateType']>('Instruction/Response');
  const [rawContent, setRawContent] = useState(STARTER_SAMPLES['Instruction/Response']);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const filtered = datasets.filter((d) => {
    const matchSearch =
      !search || d.name.toLowerCase().includes(search.toLowerCase()) || d.tags.some((t) => t.includes(search.toLowerCase()));
    const matchStatus = statusFilter === 'All' || d.status === statusFilter;
    return matchSearch && matchStatus;
  });

  const totalSize = datasets.reduce((acc, d) => acc + d.sizeBytes, 0);
  const totalRows = datasets.reduce((acc, d) => acc + d.rowCount, 0);

  function handleFileInput(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!name) setName(file.name.replace(/\.[^.]+$/, ''));
    const ext = file.name.split('.').pop()?.toUpperCase();
    if (ext === 'JSON' || ext === 'CSV' || ext === 'TXT' || ext === 'JSONL') setFormat(ext);
    const reader = new FileReader();
    reader.onload = () => setRawContent(String(reader.result || ''));
    reader.readAsText(file);
  }

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/datasets', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          name: name.trim() || 'Untitled Dataset',
          format,
          templateType,
          rawContent,
          trainSplit: 80,
          valSplit: 10,
          testSplit: 10,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Upload failed');
      setShowUpload(false);
      setName('');
      onRefresh();
      setExpandedId(data.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save dataset');
    } finally {
      setBusy(false);
    }
  }

  async function handleClean(id: string) {
    await fetch(`/api/datasets/${id}/clean`, { method: 'POST' });
    onRefresh();
  }

  async function handleDelete(id: string) {
    await fetch(`/api/datasets/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">Dataset Studio</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Upload, preview, validate, deduplicate, and split JSONL, JSON, CSV, or TXT datasets for Unsloth training.
          </p>
        </div>
        <button
          onClick={() => setShowUpload((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Upload Dataset</span>
        </button>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <div className="text-xs text-slate-500">Total Datasets</div>
          <div className="text-2xl font-display font-semibold tabular-nums mt-1">{datasets.length}</div>
        </div>
        <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <div className="text-xs text-slate-500">Total Size</div>
          <div className="text-2xl font-display font-semibold tabular-nums mt-1">{formatBytes(totalSize)}</div>
        </div>
        <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <div className="text-xs text-slate-500">Indexed Rows</div>
          <div className="text-2xl font-display font-semibold tabular-nums mt-1">{totalRows.toLocaleString()}</div>
        </div>
      </div>

      {/* Upload / Builder Drawer */}
      {showUpload && (
        <form
          onSubmit={handleCreate}
          className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-4"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-display font-semibold">Import & Validate Dataset</h2>
            <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs border border-slate-200 dark:border-white/[0.12] cursor-pointer hover:bg-slate-50 dark:hover:bg-white/[0.04]">
              <Upload className="w-3.5 h-3.5" />
              <span>Choose File</span>
              <input type="file" accept=".jsonl,.json,.csv,.txt" onChange={handleFileInput} className="hidden" />
            </label>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Dataset name (e.g. Arabic Finance v1)"
              className="px-3 py-2 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <select
              value={format}
              onChange={(e) => setFormat(e.target.value as 'JSONL' | 'JSON' | 'CSV' | 'TXT')}
              className="px-3 py-2 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            >
              <option value="JSONL">JSONL</option>
              <option value="JSON">JSON</option>
              <option value="CSV">CSV</option>
              <option value="TXT">TXT</option>
            </select>
            <select
              value={templateType}
              onChange={(e) => {
                const v = e.target.value as DatasetRecord['templateType'];
                setTemplateType(v);
                if (STARTER_SAMPLES[v]) setRawContent(STARTER_SAMPLES[v]);
              }}
              className="px-3 py-2 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            >
              <option value="Instruction/Response">Instruction/Response</option>
              <option value="Chat Conversations">Chat Conversations</option>
              <option value="Question/Answer">Question/Answer</option>
              <option value="Preference Pairs">Preference Pairs</option>
              <option value="Tool Calling">Tool Calling</option>
              <option value="Agent Trajectories">Agent Trajectories</option>
            </select>
          </div>
          <textarea
            rows={6}
            value={rawContent}
            onChange={(e) => setRawContent(e.target.value)}
            className="w-full p-3 text-xs font-mono rounded-md bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08] focus:outline-none focus:border-emerald-500"
          />
          {error && <div className="text-xs text-rose-500">{error}</div>}
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowUpload(false)}
              className="px-3 py-1.5 text-xs rounded-md border border-slate-200 dark:border-white/[0.1]"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy}
              className="px-4 py-1.5 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50"
            >
              {busy ? 'Validating...' : 'Save & Validate'}
            </button>
          </div>
        </form>
      )}

      {/* Toolbar */}
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search datasets..."
            className="w-full pl-9 pr-3 py-2 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="px-3 py-2 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
        >
          <option value="All">All Statuses</option>
          <option value="Validated">Validated</option>
          <option value="Ready">Ready</option>
          <option value="Needs Cleaning">Needs Cleaning</option>
        </select>
      </div>

      {/* Expandable Dataset Table */}
      <div className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500">
                <th className="py-3 px-4 font-medium">Dataset Name</th>
                <th className="py-3 px-3 font-medium">Version</th>
                <th className="py-3 px-3 font-medium">Rows / Tokens</th>
                <th className="py-3 px-3 font-medium">Split</th>
                <th className="py-3 px-3 font-medium">Status</th>
                <th className="py-3 px-4 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
              {filtered.map((ds) => {
                const isExpanded = expandedId === ds.id;
                return (
                  <React.Fragment key={ds.id}>
                    <tr
                      className="hover:bg-slate-50 dark:hover:bg-white/[0.02] cursor-pointer"
                      onClick={() => setExpandedId(isExpanded ? null : ds.id)}
                    >
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          {isExpanded ? (
                            <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                          )}
                          <div>
                            <div className="font-medium text-slate-900 dark:text-slate-100">{ds.name}</div>
                            <div className="text-[11px] text-slate-500">
                              {ds.format} · {ds.templateType} · {formatBytes(ds.sizeBytes)}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="py-3 px-3 font-mono tabular-nums text-slate-600 dark:text-slate-300">
                        {ds.version}
                      </td>
                      <td className="py-3 px-3 font-mono tabular-nums text-slate-600 dark:text-slate-300">
                        {ds.rowCount} / ~{ds.estimatedTokens} tok
                      </td>
                      <td className="py-3 px-3 font-mono tabular-nums text-slate-500">
                        {ds.trainSplit}/{ds.valSplit}/{ds.testSplit}
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={
                            ds.status === 'Needs Cleaning'
                              ? 'text-amber-600 dark:text-amber-400 font-medium'
                              : 'text-emerald-600 dark:text-emerald-400 font-medium'
                          }
                        >
                          {ds.status}
                        </span>
                      </td>
                      <td
                        className="py-3 px-4 text-right whitespace-nowrap"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          onClick={() => handleClean(ds.id)}
                          className="p-1.5 text-slate-500 hover:text-emerald-500"
                          title="Deduplicate & clean"
                        >
                          <Sparkles className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() =>
                            downloadTextFile(`${ds.name.replace(/\s+/g, '_')}.jsonl`, ds.rawContent, 'application/jsonl')
                          }
                          className="p-1.5 text-slate-500 hover:text-slate-900 dark:hover:text-white"
                          title="Download dataset"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => handleDelete(ds.id)}
                          className="p-1.5 text-slate-500 hover:text-rose-500"
                          title="Delete dataset"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                    {isExpanded && (
                      <tr className="bg-slate-50/70 dark:bg-[#0e1118]">
                        <td colSpan={6} className="p-5">
                          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                            <div className="lg:col-span-3">
                              <h4 className="text-xs font-semibold mb-2">Field / Class Distribution</h4>
                              <div className="h-40">
                                <ResponsiveContainer width="100%" height="100%">
                                  <PieChart>
                                    <Pie
                                      data={ds.classDistribution}
                                      dataKey="count"
                                      nameKey="label"
                                      innerRadius={38}
                                      outerRadius={58}
                                      paddingAngle={2}
                                    >
                                      {ds.classDistribution.map((entry, idx) => (
                                        <Cell key={idx} fill={entry.color} />
                                      ))}
                                    </Pie>
                                    <Tooltip />
                                  </PieChart>
                                </ResponsiveContainer>
                              </div>
                              <div className="space-y-1 text-[11px] mt-1">
                                {ds.classDistribution.map((c) => (
                                  <div key={c.label} className="flex justify-between tabular-nums">
                                    <span className="text-slate-500 truncate">{c.label}</span>
                                    <span className="font-mono">{c.count}</span>
                                  </div>
                                ))}
                              </div>
                            </div>

                            <div className="lg:col-span-6 space-y-2">
                              <h4 className="text-xs font-semibold">Sample Rows & Validation</h4>
                              <div className="text-[11px] text-slate-500">
                                Duplicates: {ds.validationIssues.duplicates} · Missing: {ds.validationIssues.missingFields} · Invalid Lines: {ds.validationIssues.invalidLines}
                              </div>
                              <div className="space-y-2 max-h-52 overflow-y-auto">
                                {ds.sampleRows.slice(0, 3).map((row, idx) => (
                                  <pre
                                    key={idx}
                                    className="p-2.5 rounded bg-white dark:bg-[#141821] border border-slate-200 dark:border-white/[0.06] text-[11px] font-mono overflow-x-auto whitespace-pre-wrap"
                                  >
                                    {JSON.stringify(row, null, 2)}
                                  </pre>
                                ))}
                              </div>
                            </div>

                            <div className="lg:col-span-3 space-y-2">
                              <h4 className="text-xs font-semibold">Version History</h4>
                              <div className="space-y-2 text-[11px]">
                                {ds.versionHistory.map((vh) => (
                                  <div
                                    key={vh.version}
                                    className="border-b border-slate-200 dark:border-white/[0.06] pb-2"
                                  >
                                    <div className="font-mono text-slate-900 dark:text-slate-100">
                                      {vh.version} · {vh.timestamp}
                                    </div>
                                    <div className="text-slate-500">{vh.note}</div>
                                  </div>
                                ))}
                              </div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

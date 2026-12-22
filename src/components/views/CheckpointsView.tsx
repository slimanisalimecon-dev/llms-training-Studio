import React, { useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import type { CheckpointRecord, TrainingJob } from '../../types';

interface CheckpointsViewProps {
  projectId: string;
  checkpoints: CheckpointRecord[];
  jobs: TrainingJob[];
  onRefresh: () => void;
}

export const CheckpointsView: React.FC<CheckpointsViewProps> = ({
  projectId,
  checkpoints,
  jobs,
  onRefresh,
}) => {
  const [showAdd, setShowAdd] = useState(false);
  const [name, setName] = useState('');
  const [jobId, setJobId] = useState(jobs[0]?.id || '');
  const [step, setStep] = useState('120');
  const [sizeMb, setSizeMb] = useState('162');
  const [format, setFormat] = useState<CheckpointRecord['format']>('LoRA Adapter');

  async function addCheckpoint(e: React.FormEvent) {
    e.preventDefault();
    const job = jobs.find((j) => j.id === jobId);
    await fetch('/api/checkpoints', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        jobId,
        jobName: job?.name || 'Imported Run',
        name: name || `checkpoint-${step}`,
        step: Number(step),
        sizeMb: Number(sizeMb),
        format,
      }),
    });
    setShowAdd(false);
    setName('');
    onRefresh();
  }

  async function handleDelete(id: string) {
    await fetch(`/api/checkpoints/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  const totalMb = checkpoints.reduce((a, c) => a + c.sizeMb, 0);

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">Checkpoints</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 tabular-nums">
            Track imported LoRA adapters, safetensors, merged weights, and GGUF artifacts · Total cataloged: {(totalMb / 1024).toFixed(2)} GB
          </p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Import Checkpoint Metadata</span>
        </button>
      </div>

      {showAdd && (
        <form
          onSubmit={addCheckpoint}
          className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 grid grid-cols-1 md:grid-cols-5 gap-3 text-xs"
        >
          <input
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Checkpoint name"
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <select
            value={format}
            onChange={(e) => setFormat(e.target.value as CheckpointRecord['format'])}
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            <option>LoRA Adapter</option>
            <option>Safetensors</option>
            <option>Merged 16-bit</option>
            <option>GGUF Q4_K_M</option>
          </select>
          <input
            type="number"
            value={step}
            onChange={(e) => setStep(e.target.value)}
            placeholder="Step"
            className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <input
            type="number"
            value={sizeMb}
            onChange={(e) => setSizeMb(e.target.value)}
            placeholder="Size (MB)"
            className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white font-medium">
            Save Entry
          </button>
        </form>
      )}

      <div className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500">
              <th className="py-3 px-4 font-medium">Checkpoint</th>
              <th className="py-3 px-3 font-medium">Run</th>
              <th className="py-3 px-3 font-medium">Format</th>
              <th className="py-3 px-3 font-medium">Step</th>
              <th className="py-3 px-3 font-medium">Size</th>
              <th className="py-3 px-3 font-medium">Storage</th>
              <th className="py-3 px-4 font-medium text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
            {checkpoints.map((c) => (
              <tr key={c.id} className="hover:bg-slate-50 dark:hover:bg-white/[0.02]">
                <td className="py-3 px-4 font-mono font-medium text-slate-900 dark:text-slate-100">{c.name}</td>
                <td className="py-3 px-3 text-slate-500 font-mono">{c.jobName}</td>
                <td className="py-3 px-3">{c.format}</td>
                <td className="py-3 px-3 font-mono tabular-nums">{c.step}</td>
                <td className="py-3 px-3 font-mono tabular-nums">{c.sizeMb} MB</td>
                <td className="py-3 px-3 text-slate-500">{c.storageBackend}</td>
                <td className="py-3 px-4 text-right">
                  <button
                    onClick={() => handleDelete(c.id)}
                    className="p-1 text-slate-400 hover:text-rose-500"
                    title="Delete checkpoint metadata"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

import React, { useState } from 'react';
import { ExternalLink } from 'lucide-react';
import type { NavSection } from '../../types';

interface GpuResourcesViewProps {
  onNavigate: (nav: NavSection) => void;
}

const CLOUD_GPUS = [
  { name: 'NVIDIA T4 (Google Colab)', region: 'Global', speed: 'Notebook', vram: '16 GB', ram: '12.7 GB', availability: 'Free Quota', price: '$0.00/hr', provider: 'Google Colab' },
  { name: 'NVIDIA T4 x2 (Kaggle)', region: 'Global', speed: 'Notebook', vram: '32 GB', ram: '29 GB', availability: '30 hrs/wk', price: '$0.00/hr', provider: 'Kaggle' },
  { name: 'RTX 4090 (RunPod ref)', region: 'Europe', speed: '50 Mb/s', vram: '24 GB', ram: '29 GB', availability: 'Optional', price: '~$0.69/hr', provider: 'RunPod' },
  { name: 'RTX 6000 Ada (ref)', region: 'USA', speed: '100 Mb/s', vram: '48 GB', ram: '61 GB', availability: 'Optional', price: '~$0.99–3.99/hr', provider: 'RunPod' },
  { name: 'A100 80GB PCIe (ref)', region: 'USA', speed: '100 Mb/s', vram: '80 GB', ram: '125 GB', availability: 'Optional', price: '~$1.69/hr', provider: 'Vast.ai' },
  { name: 'H100 80GB SXM5 (ref)', region: 'Europe', speed: '100 Mb/s', vram: '80 GB', ram: '251 GB', availability: 'Optional', price: '~$2.99–5.69/hr', provider: 'Lambda / RunPod' },
];

function ArcGauge({ label, valueLabel, pct, color }: { label: string; valueLabel: string; pct: number; color: string }) {
  const r = 46;
  const circ = Math.PI * r;
  const dash = (Math.max(0, Math.min(100, pct)) / 100) * circ;
  return (
    <div className="flex flex-col items-center p-4 rounded-lg bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
      <svg viewBox="0 0 120 70" className="w-36 h-20">
        <path
          d="M 14 60 A 46 46 0 0 1 106 60"
          fill="none"
          stroke="rgba(148,163,184,0.2)"
          strokeWidth="10"
          strokeLinecap="round"
        />
        <path
          d="M 14 60 A 46 46 0 0 1 106 60"
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={`${dash} ${circ}`}
        />
      </svg>
      <div className="text-lg font-mono font-semibold tabular-nums -mt-3 text-slate-900 dark:text-white">
        {valueLabel}
      </div>
      <div className="text-[11px] text-slate-500 mt-1">{label}</div>
    </div>
  );
}

export const GpuResourcesView: React.FC<GpuResourcesViewProps> = ({ onNavigate }) => {
  const [regionFilter, setRegionFilter] = useState('All');

  const filtered = CLOUD_GPUS.filter(
    (g) => regionFilter === 'All' || g.region === regionFilter
  );

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div>
        <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">GPU Resources</h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Free-first compute powered by authorized Google Colab & Kaggle notebooks. Paid cloud GPU providers are optional reference adapters.
        </p>
      </div>

      {/* Free-First Provider Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-display font-semibold">Google Colab (Free Tier)</h2>
            <span className="text-[11px] text-emerald-600 dark:text-emerald-400 font-medium">Notebook Export/Import</span>
          </div>
          <p className="text-xs text-slate-500 leading-relaxed">
            Typical free runtime provides NVIDIA T4 (16 GB VRAM) subject to Google quota and session timeouts. Unsloth QLoRA fits 3B–8B 4-bit models comfortably.
          </p>
          <div className="flex items-center gap-2 pt-1">
            <button
              onClick={() => onNavigate('notebook-generator')}
              className="px-3 py-1.5 rounded-md bg-emerald-600 text-white text-xs font-medium"
            >
              Export Colab Notebook
            </button>
            <a
              href="https://colab.research.google.com/"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] text-xs"
            >
              <span>Open Colab</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </div>
        </div>

        <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-sky-500/30 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-display font-semibold">Kaggle Notebooks (Free Quota)</h2>
            <span className="text-[11px] text-sky-600 dark:text-sky-400 font-medium">Notebook Export/Import</span>
          </div>
          <p className="text-xs text-slate-500 leading-relaxed">
            Provides weekly GPU quota (T4 x2 or P100) for verified accounts. Ideal for longer SFT, DPO, and GRPO training jobs with persistent output zips.
          </p>
          <div className="flex items-center gap-2 pt-1">
            <button
              onClick={() => onNavigate('unsloth-training')}
              className="px-3 py-1.5 rounded-md bg-slate-900 dark:bg-[#1b2230] text-white text-xs font-medium"
            >
              Configure Kaggle Job
            </button>
            <a
              href="https://www.kaggle.com/code"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] text-xs"
            >
              <span>Open Kaggle</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </div>
        </div>
      </div>

      {/* Reference VRAM Budget Gauges (explicitly labeled) */}
      <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-display font-semibold">Typical Qwen2.5-7B QLoRA T4 Footprint (Reference Estimate)</h2>
          <span className="text-[11px] text-slate-500">Not live Colab telemetry</span>
        </div>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <ArcGauge label="Est. Compute Headroom" valueLabel="T4 16GB" pct={72} color="#10b981" />
          <ArcGauge label="Est. VRAM Usage" valueLabel="8.6 / 16 GB" pct={54} color="#3b82f6" />
          <ArcGauge label="Batch Eff. (2×4)" valueLabel="8 seq" pct={48} color="#06b6d4" />
          <ArcGauge label="Quantization" valueLabel="4-bit NF4" pct={88} color="#f59e0b" />
        </div>
      </div>

      {/* Optional Cloud GPU Reference Table */}
      <div className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-display font-semibold">Compute Options & Optional Cloud Adapters</h2>
          <select
            value={regionFilter}
            onChange={(e) => setRegionFilter(e.target.value)}
            className="px-2.5 py-1 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            <option value="All">All Regions</option>
            <option value="Global">Global (Free)</option>
            <option value="USA">USA</option>
            <option value="Europe">Europe</option>
          </select>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500">
                <th className="py-3 px-4 font-medium">GPU / Tier</th>
                <th className="py-3 px-3 font-medium">Region</th>
                <th className="py-3 px-3 font-medium">VRAM</th>
                <th className="py-3 px-3 font-medium">RAM</th>
                <th className="py-3 px-3 font-medium">Quota / Status</th>
                <th className="py-3 px-3 font-medium">Est. Price</th>
                <th className="py-3 px-4 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06] tabular-nums">
              {filtered.map((g) => (
                <tr key={g.name} className="hover:bg-slate-50 dark:hover:bg-white/[0.02]">
                  <td className="py-3 px-4 font-medium">{g.name}</td>
                  <td className="py-3 px-3 text-slate-500">{g.region}</td>
                  <td className="py-3 px-3 font-mono">{g.vram}</td>
                  <td className="py-3 px-3 font-mono text-slate-500">{g.ram}</td>
                  <td className="py-3 px-3">{g.availability}</td>
                  <td className="py-3 px-3 font-mono text-emerald-600 dark:text-emerald-400">{g.price}</td>
                  <td className="py-3 px-4 text-right">
                    <button
                      onClick={() => onNavigate(g.price === '$0.00/hr' ? 'unsloth-training' : 'api-connections')}
                      className="px-3 py-1 rounded bg-slate-900 dark:bg-blue-600 text-white text-[11px] font-medium hover:opacity-90"
                    >
                      {g.price === '$0.00/hr' ? 'Use Free' : 'Connect'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

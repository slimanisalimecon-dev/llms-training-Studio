import React, { useEffect, useState } from 'react';
import { Check, Copy, ExternalLink, Globe, Heart, Layers, Search, Sliders } from 'lucide-react';
import type { ModelCatalogItem } from '../../types';

interface ModelHubViewProps {
  onSelectForTraining: (model: ModelCatalogItem) => void;
}

const FAMILIES = [
  'All',
  'Qwen',
  'Llama',
  'DeepSeek',
  'Gemma',
  'Mistral',
  'Phi',
  'FLUX',
  'Stability',
  'MusicGen',
  'Whisper',
  'Orpheus',
  'Wan',
  'Chronos',
  'TimesFM',
  'FinBERT',
  'Aya',
];

const DOMAIN_FILTERS = [
  { id: 'All', label: 'All Domains' },
  { id: 'popular', label: 'Popular' },
  { id: 'music', label: 'Music' },
  { id: 'audio', label: 'Audio & Speech' },
  { id: 'image', label: 'Image Gen' },
  { id: 'video', label: 'Video Gen' },
  { id: 'coding', label: 'Coding' },
  { id: 'time-series', label: 'Time Series' },
  { id: 'trading', label: 'Trading & Quant' },
  { id: 'arabic', label: 'Arabic' },
  { id: 'vision', label: 'Vision-Language' },
  { id: 'reasoning', label: 'Reasoning' },
  { id: 'math', label: 'Math' },
  { id: 'agent-tools', label: 'Agents & Tools' },
  { id: 'finance', label: 'Finance' },
  { id: 'medical', label: 'Medical' },
  { id: 'legal', label: 'Legal' },
  { id: 'small-edge', label: 'Small (<4B)' },
];

export const ModelHubView: React.FC<ModelHubViewProps> = ({ onSelectForTraining }) => {
  const [mode, setMode] = useState<'catalog' | 'live'>('catalog');
  const [query, setQuery] = useState('');
  const [family, setFamily] = useState('All');
  const [domain, setDomain] = useState('All');
  const [quantFilter, setQuantFilter] = useState('All');
  const [onlyFavorites, setOnlyFavorites] = useState(false);
  const [models, setModels] = useState<ModelCatalogItem[]>([]);
  const [sourceLabel, setSourceLabel] = useState('');
  const [totalCatalog, setTotalCatalog] = useState<number | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function fetchModels(search: string, fam: string, dom: string, srcMode: 'catalog' | 'live') {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ q: search, family: fam, domain: dom, mode: srcMode });
      const res = await fetch(`/api/hf/models?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to load models');
      setModels(data.models || []);
      setSourceLabel(data.source || 'Hugging Face Hub');
      if (typeof data.totalCatalog === 'number') setTotalCatalog(data.totalCatalog);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load models');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchModels(query, family, domain, mode);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [family, domain, mode]);

  async function toggleFavorite(modelId: string) {
    const res = await fetch('/api/hf/favorite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId }),
    });
    if (res.ok) {
      const data = await res.json();
      const favSet = new Set<string>(data.favoriteModelIds || []);
      setModels((prev) => prev.map((m) => ({ ...m, favorite: favSet.has(m.id) })));
    }
  }

  function copyModelId(id: string) {
    navigator.clipboard?.writeText(id).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  }

  const visible = models.filter((m) => {
    if (onlyFavorites && !m.favorite) return false;
    if (quantFilter !== 'All' && !m.quantization.toLowerCase().includes(quantFilter.toLowerCase())) {
      return false;
    }
    return true;
  });

  return (
    <div className="max-w-7xl mx-auto space-y-4">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">Model Hub</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Discover {totalCatalog ?? '60+'} curated Hugging Face models (LLMs, Music, Audio, Image, Video, Coding, Time Series & Trading) + live Hub search.
            {sourceLabel && ` · ${sourceLabel}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 self-start md:self-auto">
          <div className="inline-flex rounded-md border border-slate-200 dark:border-white/[0.1] overflow-hidden text-xs">
            <button
              onClick={() => setMode('catalog')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 font-medium ${
                mode === 'catalog'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Curated ({totalCatalog ?? '63'})</span>
            </button>
            <button
              onClick={() => setMode('live')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 font-medium ${
                mode === 'live'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300'
              }`}
            >
              <Globe className="w-3.5 h-3.5" />
              <span>Live HF Hub</span>
            </button>
          </div>
          <button
            onClick={() => setOnlyFavorites((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
              onlyFavorites
                ? 'bg-emerald-600/15 border-emerald-500/40 text-emerald-600 dark:text-emerald-400'
                : 'border-slate-200 dark:border-white/[0.1] text-slate-600 dark:text-slate-300'
            }`}
          >
            <Heart className={`w-3.5 h-3.5 ${onlyFavorites ? 'fill-current' : ''}`} />
            <span>Favorites</span>
          </button>
        </div>
      </div>

      {/* Search & Quantization */}
      <div className="flex flex-col md:flex-row gap-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            fetchModels(query, family, domain, mode);
          }}
          className="flex-1 flex gap-2"
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search models (e.g. flux, musicgen, whisper, wan2.1, chronos, finbert, codestral, qwen3)..."
              className="w-full pl-9 pr-3 py-2 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] focus:outline-none focus:border-emerald-500"
            />
          </div>
          <button
            type="submit"
            className="px-4 py-2 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-500 text-white whitespace-nowrap"
          >
            {mode === 'live' ? 'Search HF Live' : 'Filter'}
          </button>
        </form>
        <select
          value={quantFilter}
          onChange={(e) => setQuantFilter(e.target.value)}
          className="px-3 py-2 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
        >
          <option value="All">All Quantizations</option>
          <option value="4-bit">4-bit NF4</option>
          <option value="8-bit">8-bit</option>
          <option value="FP16">FP16 / BF16</option>
        </select>
      </div>

      {/* Domain filter row */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {DOMAIN_FILTERS.map((d) => (
          <button
            key={d.id}
            onClick={() => setDomain(d.id)}
            className={`px-2.5 py-1 rounded text-[11px] font-medium whitespace-nowrap transition-colors border ${
              domain === d.id
                ? 'bg-emerald-600/15 border-emerald-500/50 text-emerald-600 dark:text-emerald-300'
                : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-400 border-slate-200 dark:border-white/[0.08] hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            {d.label}
          </button>
        ))}
      </div>

      {/* Family filter tabs */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {FAMILIES.map((f) => (
            <button
              key={f}
              onClick={() => setFamily(f)}
              className={`px-3 py-1 rounded-md text-xs font-medium whitespace-nowrap transition-colors ${
                family === f
                  ? 'bg-slate-900 text-white dark:bg-emerald-600 dark:text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-400 border border-slate-200 dark:border-white/[0.08] hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
        <span className="text-[11px] font-mono text-slate-500 tabular-nums">
          Showing {visible.length} models
        </span>
      </div>

      {error && (
        <div className="p-3 rounded-md bg-rose-500/10 border border-rose-500/20 text-xs text-rose-500">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[1, 2, 3, 4, 5, 6].map((n) => (
            <div
              key={n}
              className="h-48 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] animate-pulse"
            />
          ))}
        </div>
      ) : visible.length === 0 ? (
        <div className="p-10 text-center rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-xs text-slate-500 space-y-2">
          <div>No models matched your current filters.</div>
          <button
            onClick={() => {
              setQuery('');
              setFamily('All');
              setDomain('All');
              setQuantFilter('All');
              setOnlyFavorites(false);
            }}
            className="text-emerald-500 hover:underline font-medium"
          >
            Reset all filters
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {visible.map((m) => (
            <div
              key={m.id}
              className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col justify-between gap-4 hover:border-emerald-500/40 transition-colors"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-[11px] text-slate-500 dark:text-slate-400">
                      {m.family} · {m.paramsBillion}B · {m.quantization}
                    </div>
                    <h3 className="text-sm font-mono font-semibold text-slate-900 dark:text-slate-100 truncate mt-0.5">
                      {m.name}
                    </h3>
                  </div>
                  <button
                    onClick={() => toggleFavorite(m.id)}
                    className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                    aria-label="Toggle favorite"
                  >
                    <Heart className={`w-4 h-4 ${m.favorite ? 'fill-rose-500 text-rose-500' : ''}`} />
                  </button>
                </div>

                {m.domains && m.domains.length > 0 && (
                  <div className="text-[10px] font-mono text-emerald-600 dark:text-emerald-400 mt-1.5">
                    {m.domains.slice(0, 4).join(' · ')}
                  </div>
                )}

                <p className="text-xs text-slate-600 dark:text-slate-400 mt-1.5 line-clamp-2">
                  {m.description}
                </p>

                {m.useCase && (
                  <div className="text-[11px] text-slate-500 mt-1.5 line-clamp-1">
                    Best for: {m.useCase}
                  </div>
                )}

                <div className="mt-3 pt-3 border-t border-slate-200 dark:border-white/[0.06] grid grid-cols-3 gap-2 text-[11px] tabular-nums">
                  <div>
                    <div className="text-slate-500">QLoRA VRAM</div>
                    <div className="font-mono font-medium text-emerald-600 dark:text-emerald-400">
                      ~{m.estVramQloraGb} GB
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">LoRA VRAM</div>
                    <div className="font-mono font-medium text-slate-800 dark:text-slate-200">
                      ~{m.estVramLoraGb} GB
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Downloads</div>
                    <div className="font-mono font-medium text-slate-800 dark:text-slate-200">
                      {m.downloads >= 1_000_000
                        ? `${(m.downloads / 1_000_000).toFixed(1)}M`
                        : m.downloads >= 1_000
                          ? `${(m.downloads / 1_000).toFixed(1)}K`
                          : m.downloads}
                    </div>
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[11px] text-slate-500 flex items-center justify-between gap-2">
                  <span className="truncate">{m.pipelineTag} · {m.recommendedGpu}</span>
                  <span className="shrink-0">{m.license}</span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => onSelectForTraining(m)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>
                      {m.unslothCompatible === 'Verify Manually'
                        ? 'Configure Training'
                        : 'Train with Unsloth'}
                    </span>
                  </button>
                  <button
                    onClick={() => copyModelId(m.id)}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] text-slate-500 hover:text-slate-900 dark:hover:text-white"
                    title="Copy Hugging Face Repo ID"
                  >
                    {copiedId === m.id ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
                  </button>
                  <a
                    href={m.hfUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="p-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] text-slate-500 hover:text-slate-900 dark:hover:text-white"
                    title="Open on Hugging Face"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

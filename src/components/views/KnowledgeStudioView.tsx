import React, { useState } from 'react';
import { BookOpen, Plus, Search, Trash2 } from 'lucide-react';
import type { KnowledgeSource } from '../../types';
import { formatBytes } from '../../lib/download';

interface KnowledgeStudioViewProps {
  projectId: string;
  sources: KnowledgeSource[];
  onRefresh: () => void;
}

export const KnowledgeStudioView: React.FC<KnowledgeStudioViewProps> = ({
  projectId,
  sources,
  onRefresh,
}) => {
  const [name, setName] = useState('');
  const [text, setText] = useState('');
  const [chunkSize, setChunkSize] = useState(320);
  const [showAdd, setShowAdd] = useState(false);
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<{ sourceName: string; chunkIndex: number; text: string; score: number }[]>([]);

  async function addSource(e: React.FormEvent) {
    e.preventDefault();
    await fetch('/api/knowledge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ projectId, name, text, chunkSize, type: 'TXT' }),
    });
    setName('');
    setText('');
    setShowAdd(false);
    onRefresh();
  }

  async function runRetrieval(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    const res = await fetch('/api/knowledge/retrieve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    if (res.ok) {
      const data = await res.json();
      setResults(data.results || []);
    }
  }

  async function removeSource(id: string) {
    await fetch(`/api/knowledge/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">Knowledge Studio</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Chunk documents locally with zero mandatory paid embedding APIs and test cited RAG retrieval for Agent Studio.
          </p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Add Source</span>
        </button>
      </div>

      {showAdd && (
        <form
          onSubmit={addSource}
          className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-3 text-xs"
        >
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Document title"
              className="md:col-span-2 px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <input
              type="number"
              min={120}
              max={1500}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              placeholder="Chunk size"
              className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <textarea
            required
            rows={5}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste TXT, Markdown, notes, or CSV rows to chunk and index..."
            className="w-full p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowAdd(false)} className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]">
              Cancel
            </button>
            <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">
              Chunk & Index
            </button>
          </div>
        </form>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 space-y-3">
          {sources.map((s) => (
            <div
              key={s.id}
              className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <BookOpen className="w-4 h-4 text-emerald-500" />
                  <span>{s.name}</span>
                </div>
                <button onClick={() => removeSource(s.id)} className="text-slate-400 hover:text-rose-500">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="text-[11px] text-slate-500 tabular-nums">
                {s.chunkCount} chunks · {formatBytes(s.sizeBytes)} · {s.embeddingBackend}
              </div>
            </div>
          ))}
        </div>

        <div className="lg:col-span-6 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
          <h2 className="text-xs font-semibold">Retrieval Test (with Source Citations)</h2>
          <form onSubmit={runRetrieval} className="flex gap-2">
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Query indexed knowledge (e.g. Unsloth VRAM, elasticity)..."
                className="w-full pl-9 pr-3 py-2 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
            <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white text-xs font-medium">
              Retrieve
            </button>
          </form>
          <div className="space-y-2.5">
            {results.length === 0 ? (
              <div className="text-xs text-slate-500 py-4">
                Enter keywords above to retrieve ranked chunks from your indexed sources.
              </div>
            ) : (
              results.map((r, i) => (
                <div
                  key={i}
                  className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] text-xs space-y-1"
                >
                  <div className="flex justify-between text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                    <span>{r.sourceName} · Chunk #{r.chunkIndex}</span>
                    <span>score {r.score}</span>
                  </div>
                  <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{r.text}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

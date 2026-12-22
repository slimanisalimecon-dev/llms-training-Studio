import React, { useState } from 'react';
import { Check, Copy, Download, ExternalLink, FileCode2 } from 'lucide-react';
import type { NotebookRecord } from '../../types';
import { downloadTextFile, formatDateShort } from '../../lib/download';

interface NotebookGeneratorViewProps {
  notebooks: NotebookRecord[];
  selectedNotebookId?: string | null;
  onSelectNotebook: (id: string) => void;
  onOpenTraining: () => void;
}

export const NotebookGeneratorView: React.FC<NotebookGeneratorViewProps> = ({
  notebooks,
  selectedNotebookId,
  onSelectNotebook,
  onOpenTraining,
}) => {
  const [tab, setTab] = useState<'ipynb' | 'python' | 'config'>('ipynb');
  const [copied, setCopied] = useState(false);

  const active =
    notebooks.find((n) => n.id === selectedNotebookId) || notebooks[0] || null;

  const content = active
    ? tab === 'ipynb'
      ? active.ipynbJson
      : tab === 'python'
        ? active.pythonScript
        : active.configJson
    : '';

  function handleCopy() {
    if (!content) return;
    navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Notebook Generator
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Inspect and export syntactically valid Unsloth <code>.ipynb</code> notebooks for Google Colab, Kaggle, or local execution.
          </p>
        </div>
        <button
          onClick={onOpenTraining}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <FileCode2 className="w-3.5 h-3.5" />
          <span>New Notebook from Training Studio</span>
        </button>
      </div>

      {!active ? (
        <div className="p-12 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-center space-y-3">
          <FileCode2 className="w-8 h-8 text-slate-400 mx-auto" />
          <h2 className="text-sm font-semibold">No Notebooks Generated Yet</h2>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            Configure a base model, dataset, and QLoRA/LoRA/GRPO settings in Unsloth Training to produce an executable Colab or Kaggle notebook.
          </p>
          <button
            onClick={onOpenTraining}
            className="px-4 py-2 rounded-md bg-emerald-600 text-white text-xs font-medium"
          >
            Go to Unsloth Training
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* History sidebar */}
          <div className="lg:col-span-3 space-y-2">
            <div className="text-xs font-semibold text-slate-500 px-1">Generated Notebooks</div>
            {notebooks.map((nb) => (
              <button
                key={nb.id}
                onClick={() => onSelectNotebook(nb.id)}
                className={`w-full text-left p-3 rounded-lg border transition-colors ${
                  nb.id === active.id
                    ? 'bg-emerald-500/10 border-emerald-500/40'
                    : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08] hover:border-slate-300 dark:hover:border-white/20'
                }`}
              >
                <div className="text-xs font-medium truncate text-slate-900 dark:text-slate-100">
                  {nb.title}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">
                  {nb.target} · {nb.method}
                </div>
                <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                  {formatDateShort(nb.createdAt)}
                </div>
              </button>
            ))}
          </div>

          {/* Code Inspector */}
          <div className="lg:col-span-9 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden flex flex-col">
            <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1 bg-slate-100 dark:bg-[#181c26] p-1 rounded-md">
                {([
                  ['ipynb', 'Jupyter (.ipynb)'],
                  ['python', 'train.py'],
                  ['config', 'config.json'],
                ] as const).map(([id, label]) => (
                  <button
                    key={id}
                    onClick={() => setTab(id)}
                    className={`px-3 py-1 text-xs rounded transition-colors ${
                      tab === id
                        ? 'bg-white dark:bg-[#0b0d12] text-slate-900 dark:text-white shadow-sm'
                        : 'text-slate-500 hover:text-slate-900 dark:hover:text-white'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md border border-slate-200 dark:border-white/[0.1] hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  onClick={() =>
                    downloadTextFile(
                      tab === 'ipynb'
                        ? `${active.title.replace(/\s+/g, '_')}.ipynb`
                        : tab === 'python'
                          ? 'train.py'
                          : 'config.json',
                      content,
                      tab === 'python' ? 'text/x-python' : 'application/json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-500 text-white"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download</span>
                </button>
                <a
                  href={
                    active.target === 'kaggle'
                      ? 'https://www.kaggle.com/code'
                      : 'https://colab.research.google.com/'
                  }
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md border border-slate-200 dark:border-white/[0.1] hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Open {active.target === 'kaggle' ? 'Kaggle' : 'Colab'}</span>
                </a>
              </div>
            </div>

            <div className="px-4 py-2 bg-slate-50 dark:bg-[#0d1017] border-b border-slate-200 dark:border-white/[0.06] text-[11px] text-slate-500">
              {active.validationStatus} · Upload this .ipynb in {active.target === 'kaggle' ? 'Kaggle Notebooks (Enable GPU T4 x2 / P100)' : 'Google Colab (Runtime → Change runtime type → T4 GPU)'} to execute real Unsloth training.
            </div>

            <pre className="p-4 text-[12px] font-mono leading-relaxed overflow-auto max-h-[560px] bg-slate-950 text-slate-200">
              {content}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};

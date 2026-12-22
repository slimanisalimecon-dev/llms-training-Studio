import React, { useEffect, useState } from 'react';
import { Download, Plus, Trash2 } from 'lucide-react';
import type { Language, Project, ThemeMode } from '../../types';
import { downloadTextFile } from '../../lib/download';

interface BlueprintFile {
  path: string;
  language: string;
  description: string;
  content: string;
}

interface SettingsViewProps {
  projects: Project[];
  theme: ThemeMode;
  onToggleTheme: () => void;
  lang: Language;
  onToggleLang: () => void;
  onRefresh: () => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  projects,
  theme,
  onToggleTheme,
  lang,
  onToggleLang,
  onRefresh,
}) => {
  const [newName, setNewName] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [rustFiles, setRustFiles] = useState<BlueprintFile[]>([]);
  const [selectedFilePath, setSelectedFilePath] = useState<string>('');

  useEffect(() => {
    fetch('/api/rust-blueprint')
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.files)) {
          setRustFiles(d.files);
          setSelectedFilePath(d.files[0]?.path || '');
        }
      })
      .catch(() => {});
  }, []);

  async function addProject(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim()) return;
    await fetch('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: newName.trim(), description: newDesc.trim() }),
    });
    setNewName('');
    setNewDesc('');
    onRefresh();
  }

  async function deleteProject(id: string) {
    if (projects.length <= 1) return;
    await fetch(`/api/projects/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  const activeFile = rustFiles.find((f) => f.path === selectedFilePath) || rustFiles[0];

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
          Settings & Rust Monorepo Blueprint
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Manage appearance, language (EN/AR), cloud workspace projects, and inspect/download the production Rust Axum + PostgreSQL + Unsloth Worker scaffolding.
        </p>
      </div>

      {/* Preferences */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
          <div>
            <div className="text-sm font-semibold">Appearance</div>
            <div className="text-xs text-slate-500">Current: {theme === 'dark' ? 'Dark Obsidian' : 'Clean Light'}</div>
          </div>
          <button
            onClick={onToggleTheme}
            className="px-4 py-2 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium"
          >
            Switch to {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>

        <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
          <div>
            <div className="text-sm font-semibold">Interface Language</div>
            <div className="text-xs text-slate-500">Current: {lang === 'en' ? 'English (LTR)' : 'العربية (RTL)'}</div>
          </div>
          <button
            onClick={onToggleLang}
            className="px-4 py-2 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium"
          >
            Switch to {lang === 'en' ? 'Arabic' : 'English'}
          </button>
        </div>
      </div>

      {/* Projects Manager */}
      <section className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
        <h2 className="text-sm font-display font-semibold">Workspace Projects</h2>
        <form onSubmit={addProject} className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <input
            required
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="New project name"
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <input
            value={newDesc}
            onChange={(e) => setNewDesc(e.target.value)}
            placeholder="Short description"
            className="md:col-span-2 px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded bg-emerald-600 text-white font-medium"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Create Project</span>
          </button>
        </form>
        <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
          {projects.map((p) => (
            <div key={p.id} className="py-3 flex items-center justify-between gap-3">
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">{p.name}</div>
                <div className="text-slate-500">{p.description}</div>
              </div>
              {projects.length > 1 && (
                <button
                  onClick={() => deleteProject(p.id)}
                  className="p-1.5 text-slate-400 hover:text-rose-500"
                  title="Delete project"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* Rust Monorepo & Unsloth Worker Blueprint */}
      <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-display font-semibold">
              Production Rust Backend & Unsloth Worker Files
            </h2>
            <p className="text-[11px] text-slate-500">
              Downloadable Cargo workspace, Axum API server, PostgreSQL SQLx migrations, and isolated CUDA Dockerfile.
            </p>
          </div>
          {activeFile && (
            <button
              onClick={() =>
                downloadTextFile(
                  activeFile.path.split('/').pop() || 'file.txt',
                  activeFile.content
                )
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-emerald-600 text-white text-xs font-medium"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download File</span>
            </button>
          )}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12">
          <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-white/[0.08] p-3 space-y-1">
            {rustFiles.map((f) => (
              <button
                key={f.path}
                onClick={() => setSelectedFilePath(f.path)}
                className={`w-full text-left px-3 py-2 rounded text-xs font-mono truncate transition-colors ${
                  selectedFilePath === f.path
                    ? 'bg-emerald-500/12 text-emerald-600 dark:text-emerald-400'
                    : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-white/[0.04]'
                }`}
              >
                {f.path}
              </button>
            ))}
          </div>
          <div className="lg:col-span-8 bg-slate-950">
            {activeFile && (
              <>
                <div className="px-4 py-2 text-[11px] text-slate-400 border-b border-white/[0.08]">
                  {activeFile.description}
                </div>
                <pre className="p-4 text-[12px] font-mono text-slate-200 overflow-auto max-h-96 leading-relaxed">
                  {activeFile.content}
                </pre>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};

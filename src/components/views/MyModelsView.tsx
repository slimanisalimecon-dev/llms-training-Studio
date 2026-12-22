import React, { useState } from 'react';
import type { User } from 'firebase/auth';
import { Bot, Check, Copy, Play, Plus, Rocket, Upload } from 'lucide-react';
import { syncArtifactToCloud } from '../../lib/firestoreSync';
import type { NavSection, RegisteredModel, UnslothMethod } from '../../types';

interface MyModelsViewProps {
  projectId: string;
  models: RegisteredModel[];
  authUser?: User | null;
  onRefresh: () => void;
  onNavigate: (nav: NavSection) => void;
}

export const MyModelsView: React.FC<MyModelsViewProps> = ({
  projectId,
  models,
  authUser,
  onRefresh,
  onNavigate,
}) => {
  const [panel, setPanel] = useState<'none' | 'register' | 'import'>('none');
  const [name, setName] = useState('');
  const [baseModelId, setBaseModelId] = useState('unsloth/Qwen2.5-7B-Instruct-bnb-4bit');
  const [method, setMethod] = useState<UnslothMethod>('QLoRA');
  const [manifestText, setManifestText] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const [importOk, setImportOk] = useState<string | null>(null);

  // Post-training inference test panel
  const [testingModel, setTestingModel] = useState<RegisteredModel | null>(null);
  const [prompt, setPrompt] = useState('Explain how QLoRA reduces GPU VRAM usage in 2 sentences.');
  const [endpointUrl, setEndpointUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [usePreview, setUsePreview] = useState(false);
  const [busyTest, setBusyTest] = useState(false);
  const [testResult, setTestResult] = useState<{
    mode: string;
    output: string;
    latencyMs?: number;
    cliSnippet: string;
  } | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);

  async function handleRegister(e: React.FormEvent) {
    e.preventDefault();
    await fetch('/api/models/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: name || 'my-unsloth-adapter',
        baseModelId,
        method,
        formats: ['LoRA Adapter', 'Safetensors', 'GGUF Q4_K_M'],
      }),
    });
    setPanel('none');
    setName('');
    onRefresh();
  }

  async function handleImportArtifact(e: React.FormEvent) {
    e.preventDefault();
    setImportError(null);
    setImportOk(null);
    const res = await fetch('/api/models/import-artifact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: name.trim() || undefined,
        manifestJson: manifestText,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setImportError(data.error || 'Import failed');
      return;
    }
    if (authUser && data.model) {
      syncArtifactToCloud(authUser, projectId, data.model).catch(() => {});
    }
    setImportOk(
      `Imported "${data.model.name}" (${data.verifiedFilesCount} verified manifest file(s)).${
        authUser ? ' Synced to cloud workspace.' : ''
      }`
    );
    setManifestText('');
    setName('');
    setPanel('none');
    onRefresh();
  }

  function handleManifestUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setManifestText(String(reader.result || ''));
    reader.readAsText(file);
  }

  async function runInferenceTest(e: React.FormEvent) {
    e.preventDefault();
    if (!testingModel) return;
    setBusyTest(true);
    setTestError(null);
    setTestResult(null);
    try {
      const res = await fetch(`/api/models/${testingModel.id}/test-inference`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          endpointUrl: endpointUrl.trim(),
          apiKey: apiKey.trim(),
          usePreviewFallback: usePreview,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setTestError(data.error || 'Test inference failed');
        if (data.cliSnippet) {
          setTestResult({ mode: 'CLI Fallback', output: '', cliSnippet: data.cliSnippet });
        }
      } else {
        setTestResult(data);
      }
    } finally {
      setBusyTest(false);
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            My Models
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Import real Colab/Kaggle LoRA artifacts via <code>artifact_manifest.json</code> or PEFT <code>adapter_config.json</code>, then verify post-training inference.
          </p>
        </div>
        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            onClick={() => setPanel((p) => (p === 'import' ? 'none' : 'import'))}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md border border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/20 text-xs font-medium"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Import Real Artifact</span>
          </button>
          <button
            onClick={() => setPanel((p) => (p === 'register' ? 'none' : 'register'))}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Register Model</span>
          </button>
        </div>
      </div>

      {importOk && (
        <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-xs text-emerald-800 dark:text-emerald-200">
          {importOk}
        </div>
      )}

      {panel === 'import' && (
        <form
          onSubmit={handleImportArtifact}
          className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/40 space-y-3 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-semibold text-slate-900 dark:text-white">
                Import Trained Unsloth Artifact Manifest
              </h3>
              <p className="text-[11px] text-slate-500">
                Upload <code>outputs/artifact_manifest.json</code> (generated by Studio notebooks) or PEFT <code>adapter_config.json</code>.
              </p>
            </div>
            <label className="px-2.5 py-1.5 rounded border border-slate-200 dark:border-white/[0.15] cursor-pointer hover:bg-slate-50 dark:hover:bg-white/[0.05]">
              Upload JSON File
              <input type="file" accept=".json" onChange={handleManifestUpload} className="hidden" />
            </label>
          </div>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Optional custom model name (auto-derived if empty)"
            className="w-full px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <textarea
            required
            rows={5}
            value={manifestText}
            onChange={(e) => setManifestText(e.target.value)}
            placeholder='{"base_model_id": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "method": "QLoRA", "lora_rank": 16, "artifact_files": {...}}'
            className="w-full p-2.5 font-mono rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08]"
          />
          {importError && <div className="text-rose-500">{importError}</div>}
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setPanel('none')}
              className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]"
            >
              Cancel
            </button>
            <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">
              Verify & Import Model
            </button>
          </div>
        </form>
      )}

      {panel === 'register' && (
        <form
          onSubmit={handleRegister}
          className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 grid grid-cols-1 md:grid-cols-4 gap-3 text-xs"
        >
          <input
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Model name"
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <input
            value={baseModelId}
            onChange={(e) => setBaseModelId(e.target.value)}
            className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <select
            value={method}
            onChange={(e) => setMethod(e.target.value as UnslothMethod)}
            className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          >
            <option>QLoRA</option>
            <option>LoRA</option>
            <option>SFT</option>
            <option>DPO</option>
            <option>GRPO</option>
          </select>
          <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white font-medium">
            Save to Registry
          </button>
        </form>
      )}

      {/* Post-training Inference Test Drawer */}
      {testingModel && (
        <section className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/40 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
                Try Trained Model — <span className="font-mono text-emerald-500">{testingModel.name}</span>
              </h2>
              <p className="text-[11px] text-slate-500">
                Base: {testingModel.baseModelId} · Connect a live vLLM / llama.cpp / OpenAI-compatible server hosting your adapter, or run the generated <code>inference.py</code> command on your GPU runtime.
              </p>
            </div>
            <button
              onClick={() => {
                setTestingModel(null);
                setTestResult(null);
                setTestError(null);
              }}
              className="text-xs text-slate-400 hover:text-slate-200"
            >
              Close
            </button>
          </div>

          <form onSubmit={runInferenceTest} className="space-y-3 text-xs">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">
                  Live OpenAI-Compatible Endpoint (optional)
                </span>
                <input
                  value={endpointUrl}
                  onChange={(e) => setEndpointUrl(e.target.value)}
                  placeholder="https://your-vllm-host/v1/chat/completions"
                  className="w-full px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Bearer API Key (optional, not stored)</span>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="Optional token for your endpoint"
                  className="w-full px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </label>
            </div>

            <textarea
              required
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />

            <div className="flex flex-wrap items-center justify-between gap-3">
              <label className="inline-flex items-center gap-2 text-[11px] text-slate-500 cursor-pointer">
                <input
                  type="checkbox"
                  checked={usePreview}
                  onChange={(e) => setUsePreview(e.target.checked)}
                  className="accent-emerald-600"
                />
                <span>Use optional server LLM as config preview when no endpoint URL is set</span>
              </label>
              <button
                type="submit"
                disabled={busyTest}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5" />
                <span>{busyTest ? 'Running...' : 'Run Inference Check'}</span>
              </button>
            </div>
          </form>

          {testError && (
            <div className="p-3 rounded bg-rose-500/10 border border-rose-500/30 text-xs text-rose-400">
              {testError}
            </div>
          )}

          {testResult && (
            <div className="space-y-3">
              {testResult.output && (
                <div className="p-3 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08] space-y-1.5 text-xs">
                  <div className="flex items-center justify-between text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                    <span>{testResult.mode}</span>
                    {testResult.latencyMs !== undefined && <span>{testResult.latencyMs} ms</span>}
                  </div>
                  <p className="whitespace-pre-wrap text-slate-800 dark:text-slate-200">
                    {testResult.output}
                  </p>
                </div>
              )}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>Run directly on your GPU runtime</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(testResult.cliSnippet).catch(() => {});
                      setCopiedCli(true);
                      setTimeout(() => setCopiedCli(false), 1500);
                    }}
                    className="inline-flex items-center gap-1 hover:text-emerald-400"
                  >
                    {copiedCli ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedCli ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <pre className="p-2.5 rounded bg-slate-950 text-slate-200 font-mono text-[11px] overflow-x-auto">
                  {testResult.cliSnippet}
                </pre>
              </div>
            </div>
          )}
        </section>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {models.map((m) => (
          <div
            key={m.id}
            className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col justify-between gap-4"
          >
            <div>
              <div className="text-[11px] text-slate-500">
                {m.version} · {m.method} · {m.privacy} · {m.license}
              </div>
              <h3 className="text-sm font-mono font-semibold text-slate-900 dark:text-white mt-1">
                {m.name}
              </h3>
              <p className="text-xs text-slate-500 mt-1.5">{m.description}</p>
              <div className="text-[11px] text-slate-500 mt-3 pt-3 border-t border-slate-200 dark:border-white/[0.06]">
                Base: <span className="font-mono">{m.baseModelId}</span>
                <div className="mt-1">Exports: {m.formats.join(' · ')}</div>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => {
                  setTestingModel(m);
                  setTestResult(null);
                  setTestError(null);
                }}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs rounded-md bg-emerald-600 text-white hover:bg-emerald-500"
              >
                <Play className="w-3.5 h-3.5" />
                <span>Try Model</span>
              </button>
              <button
                onClick={() => onNavigate('agent-studio')}
                className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 text-xs rounded-md bg-emerald-600/15 text-emerald-700 dark:text-emerald-400 hover:bg-emerald-600/25"
                title="Use in Agent Studio"
              >
                <Bot className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => onNavigate('deployment')}
                className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 text-xs rounded-md border border-slate-200 dark:border-white/[0.1] hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                title="Deploy"
              >
                <Rocket className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

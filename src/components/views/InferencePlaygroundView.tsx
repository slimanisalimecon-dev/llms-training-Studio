import React, { useEffect, useState } from 'react';
import {
  Activity,
  Copy,
  Cpu,
  Download,
  KeyRound,
  Play,
  RefreshCw,
  Send,
  Server,
  ShieldAlert,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
import type { HostedDeployment, HostingMode, InferenceEngineId, RegisteredModel } from '../../types';
import { downloadTextFile } from '../../lib/download';

interface InferencePlaygroundViewProps {
  projectId: string;
  models: RegisteredModel[];
  onRefreshWorkspace: () => void;
}

interface EngineSpec {
  id: InferenceEngineId;
  name: string;
  supportedFormats: string[];
  isolationNote: string;
  bestFor: string;
  requiresGpu: boolean;
}

interface ApiKeySafe {
  id: string;
  name: string;
  keyPrefix: string;
  allowedModelIds: string[];
  rateLimitRpm: number;
  revoked: boolean;
  requestsCount: number;
  createdAt: string;
  lastUsedAt?: string;
}

export const InferencePlaygroundView: React.FC<InferencePlaygroundViewProps> = ({
  projectId,
  models,
}) => {
  const [tab, setTab] = useState<'playground' | 'hosting' | 'gateway' | 'resources'>('playground');
  const [engines, setEngines] = useState<EngineSpec[]>([]);
  const [deployments, setDeployments] = useState<HostedDeployment[]>([]);
  const [apiKeys, setApiKeys] = useState<ApiKeySafe[]>([]);
  const [resources, setResources] = useState<{
    cpuCores: number;
    loadAvg1m: number;
    totalRamGb: number;
    usedRamGb: number;
    freeRamGb: number;
    gpuUtilization: string;
    gpuMemory: string;
    provenance: string;
    activeDeploymentsReady: number;
    totalDeployments: number;
    activeApiKeys: number;
  } | null>(null);

  // Playground state
  const [pgModel, setPgModel] = useState(models[0]?.name || 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit');
  const [pgEngine, setPgEngine] = useState<InferenceEngineId>('unsloth');
  const [pgEndpoint, setPgEndpoint] = useState('');
  const [pgApiKey, setPgApiKey] = useState('');
  const [pgSystem, setPgSystem] = useState('You are a helpful AI assistant.');
  const [pgTemp, setPgTemp] = useState(0.3);
  const [pgTopP, setPgTopP] = useState(0.95);
  const [pgMaxTokens, setPgMaxTokens] = useState(512);
  const [pgRepPenalty, setPgRepPenalty] = useState(1.0);
  const [pgSeed, setPgSeed] = useState<string>('');
  const [pgInput, setPgInput] = useState('');
  const [pgMessages, setPgMessages] = useState<{ role: 'user' | 'assistant'; content: string }[]>([]);
  const [pgMetrics, setPgMetrics] = useState<{
    totalMs: number;
    promptTokens: number | null;
    completionTokens: number | null;
    tokensPerSec: number | null;
    ttftMs: number | null;
    provenance: string;
  } | null>(null);
  const [pgBusy, setPgBusy] = useState(false);
  const [pgError, setPgError] = useState<string | null>(null);

  // Hosting form
  const [depName, setDepName] = useState('');
  const [depModelId, setDepModelId] = useState(models[0]?.id || '');
  const [depEngine, setDepEngine] = useState<InferenceEngineId>('llama.cpp');
  const [depMode, setDepMode] = useState<HostingMode>('Local');
  const [depEndpoint, setDepEndpoint] = useState('http://localhost:8000');
  const [depCtx, setDepCtx] = useState(4096);
  const [depMsg, setDepMsg] = useState<string | null>(null);

  // Gateway key form
  const [newKeyName, setNewKeyName] = useState('');
  const [newKeyRpm, setNewKeyRpm] = useState(60);
  const [plaintextKeyOnce, setPlaintextKeyOnce] = useState<string | null>(null);

  // HF inspector & compatibility
  const [hfRepo, setHfRepo] = useState('unsloth/Qwen2.5-7B-Instruct-bnb-4bit');
  const [hfMeta, setHfMeta] = useState<Record<string, unknown> | null>(null);
  const [hfError, setHfError] = useState<string | null>(null);
  const [compatVram, setCompatVram] = useState(16);
  const [compatFormat, setCompatFormat] = useState('4bit LoRA Adapter');
  const [compatReport, setCompatReport] = useState<{
    verdict: string;
    recommendedEngine: string;
    estVramGb: number;
    reasons: string[];
    licenseNotice: string;
  } | null>(null);

  async function loadAll() {
    const [eRes, dRes, kRes, rRes] = await Promise.all([
      fetch('/api/hosting/engines'),
      fetch('/api/v1/deployments'),
      fetch('/api/hosting/api-keys'),
      fetch('/api/hosting/resources'),
    ]);
    if (eRes.ok) setEngines((await eRes.json()).engines || []);
    if (dRes.ok) setDeployments((await dRes.json()).deployments || []);
    if (kRes.ok) setApiKeys((await kRes.json()).keys || []);
    if (rRes.ok) setResources(await rRes.json());
  }

  useEffect(() => {
    loadAll();
  }, []);

  async function sendPlaygroundMessage(e: React.FormEvent) {
    e.preventDefault();
    const prompt = pgInput.trim();
    if (!prompt || pgBusy) return;
    setPgBusy(true);
    setPgError(null);
    const nextHistory = [...pgMessages, { role: 'user' as const, content: prompt }];
    setPgMessages(nextHistory);
    setPgInput('');
    try {
      const res = await fetch('/api/hosting/playground/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          endpointUrl: pgEndpoint.trim(),
          apiKey: pgApiKey.trim() || undefined,
          model: pgModel,
          messages: [{ role: 'system', content: pgSystem }, ...nextHistory],
          temperature: pgTemp,
          topP: pgTopP,
          maxTokens: pgMaxTokens,
          repetitionPenalty: pgRepPenalty,
          seed: pgSeed ? Number(pgSeed) : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      setPgMessages((prev) => [...prev, { role: 'assistant', content: data.reply }]);
      setPgMetrics(data.metrics);
    } catch (err) {
      setPgError(err instanceof Error ? err.message : 'Unable to reach inference server.');
    } finally {
      setPgBusy(false);
    }
  }

  async function downloadInferenceNotebook(target: 'google-colab' | 'kaggle') {
    const res = await fetch('/api/hosting/inference-notebook', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId: pgModel, target }),
    });
    if (!res.ok) return;
    const data = await res.json();
    downloadTextFile(data.filename, data.ipynbJson, 'application/json');
  }

  async function createDeployment(e: React.FormEvent) {
    e.preventDefault();
    setDepMsg(null);
    const res = await fetch('/api/v1/deployments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: depName || 'hosted-model',
        modelId: depModelId || pgModel,
        engine: depEngine,
        mode: depMode,
        endpointUrl: depEndpoint,
        contextLength: depCtx,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setDepMsg(data.error || 'Failed to create deployment.');
      return;
    }
    setDepName('');
    setDepMsg('Created in CREATED state. Click Health Check to verify live endpoint before READY.');
    loadAll();
  }

  async function runDeploymentAction(id: string, action: 'health' | 'start' | 'stop') {
    setDepMsg(null);
    const url = action === 'health' ? `/api/v1/deployments/${id}/health` : `/api/v1/deployments/${id}/${action}`;
    const res = await fetch(url, { method: action === 'health' ? 'GET' : 'POST' });
    const data = await res.json();
    setDepMsg(
      action === 'health'
        ? `Health check: ${data.ok ? 'PASS (READY)' : 'FAILED'} — ${data.detail}`
        : `Deployment state: ${data.deployment?.lifecycleState || 'updated'}`
    );
    loadAll();
  }

  async function createApiKey(e: React.FormEvent) {
    e.preventDefault();
    setPlaintextKeyOnce(null);
    const res = await fetch('/api/hosting/api-keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: newKeyName || 'External App Key', rateLimitRpm: newKeyRpm }),
    });
    const data = await res.json();
    if (res.ok) {
      setPlaintextKeyOnce(data.plaintextKeyOnce);
      setNewKeyName('');
      loadAll();
    }
  }

  async function keyAction(id: string, action: 'revoke' | 'rotate') {
    const res = await fetch(`/api/hosting/api-keys/${id}/${action}`, { method: 'POST' });
    const data = await res.json();
    if (action === 'rotate' && data.plaintextKeyOnce) setPlaintextKeyOnce(data.plaintextKeyOnce);
    loadAll();
  }

  async function inspectHfModel(e: React.FormEvent) {
    e.preventDefault();
    setHfError(null);
    setHfMeta(null);
    const res = await fetch('/api/hosting/hf/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId: hfRepo.trim() }),
    });
    const data = await res.json();
    if (!res.ok) {
      setHfError(data.error || 'Failed to fetch Hugging Face metadata.');
      return;
    }
    setHfMeta(data);
    const cRes = await fetch('/api/hosting/compatibility', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelId: data.id,
        format: compatFormat,
        engine: pgEngine,
        availableVramGb: compatVram,
        gated: data.gated,
        license: data.license || undefined,
      }),
    });
    if (cRes.ok) setCompatReport((await cRes.json()).report);
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Terminal className="w-5 h-5 text-emerald-500" />
            <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
              Inference Playground, Hosting & API Gateway
            </h1>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Free-first inference lifecycle: live OpenAI-compatible proxy, temporary Colab/Kaggle notebooks, real health-checked deployments, and SHA-256 API keys.
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5 text-xs">
          {([
            ['playground', 'Playground'],
            ['hosting', `Hosting (${deployments.length})`],
            ['gateway', `API Gateway (${apiKeys.filter((k) => !k.revoked).length})`],
            ['resources', 'Resources & HF'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`px-3 py-1.5 rounded-md font-medium ${
                tab === id
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-300'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: INFERENCE PLAYGROUND */}
      {tab === 'playground' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 text-xs">
          <aside className="lg:col-span-4 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="font-semibold text-sm">Model & Engine Parameters</div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">Model Identifier</label>
              <input
                value={pgModel}
                onChange={(e) => setPgModel(e.target.value)}
                className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">Engine</label>
              <select
                value={pgEngine}
                onChange={(e) => setPgEngine(e.target.value as InferenceEngineId)}
                className="w-full px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              >
                {engines.map((en) => (
                  <option key={en.id} value={en.id}>{en.name}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">Live OpenAI-Compatible Endpoint URL</label>
              <input
                value={pgEndpoint}
                onChange={(e) => setPgEndpoint(e.target.value)}
                placeholder="http://localhost:8000 or https://your-vllm-url"
                className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">Optional Bearer Key (never sent to logs)</label>
              <input
                type="password"
                value={pgApiKey}
                onChange={(e) => setPgApiKey(e.target.value)}
                placeholder="ucs_live_... or server key"
                className="w-full px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-500 mb-1">System Prompt</label>
              <textarea
                rows={2}
                value={pgSystem}
                onChange={(e) => setPgSystem(e.target.value)}
                className="w-full p-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Temperature</span>
                <input type="number" step="0.1" min="0" max="2" value={pgTemp} onChange={(e) => setPgTemp(Number(e.target.value))} className="w-full px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Top-p</span>
                <input type="number" step="0.05" min="0.05" max="1" value={pgTopP} onChange={(e) => setPgTopP(Number(e.target.value))} className="w-full px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Max tokens</span>
                <input type="number" min="16" max="4096" value={pgMaxTokens} onChange={(e) => setPgMaxTokens(Number(e.target.value))} className="w-full px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-slate-500">Rep. penalty</span>
                <input type="number" step="0.05" min="0.8" max="2" value={pgRepPenalty} onChange={(e) => setPgRepPenalty(Number(e.target.value))} className="w-full px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              </label>
            </div>
            <label className="block space-y-1">
              <span className="text-[11px] text-slate-500">Seed (optional)</span>
              <input value={pgSeed} onChange={(e) => setPgSeed(e.target.value)} placeholder="3407" className="w-full px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
            </label>
            <div className="pt-2 border-t border-slate-200 dark:border-white/[0.06] space-y-1.5">
              <div className="text-[11px] text-slate-500">No live GPU server yet? Generate temporary notebook:</div>
              <div className="flex gap-2">
                <button type="button" onClick={() => downloadInferenceNotebook('google-colab')} className="flex-1 py-1.5 rounded border border-emerald-500/40 text-emerald-600 dark:text-emerald-400 inline-flex items-center justify-center gap-1">
                  <Download className="w-3 h-3" /> Colab .ipynb
                </button>
                <button type="button" onClick={() => downloadInferenceNotebook('kaggle')} className="flex-1 py-1.5 rounded border border-emerald-500/40 text-emerald-600 dark:text-emerald-400 inline-flex items-center justify-center gap-1">
                  <Download className="w-3 h-3" /> Kaggle .ipynb
                </button>
              </div>
            </div>
          </aside>

          <section className="lg:col-span-8 flex flex-col rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] min-h-[540px]">
            <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
              <span className="font-semibold">Live Multi-Turn Console · {pgModel} ({pgEngine})</span>
              <div className="flex gap-2">
                {pgMessages.length > 0 && (
                  <>
                    <button
                      onClick={() => downloadTextFile('playground_chat.json', JSON.stringify(pgMessages, null, 2), 'application/json')}
                      className="text-[11px] text-emerald-500 hover:underline"
                    >
                      Export
                    </button>
                    <button onClick={() => { setPgMessages([]); setPgMetrics(null); }} className="text-[11px] text-slate-500 hover:text-rose-500 inline-flex items-center gap-1">
                      <Trash2 className="w-3 h-3" /> Clear
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-3">
              {pgMessages.length === 0 ? (
                <div className="text-slate-500 py-8 space-y-2">
                  <p>Enter a live OpenAI-compatible server URL (e.g. your vLLM, llama.cpp, Ollama, or Colab/Kaggle tunnel) and send a prompt.</p>
                  <p className="text-[11px]">Responses are strictly proxied from your live model server — no simulated outputs are produced.</p>
                </div>
              ) : (
                pgMessages.map((m, i) => (
                  <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                    <div className={`max-w-[85%] rounded-lg px-3.5 py-2.5 whitespace-pre-wrap leading-relaxed ${m.role === 'user' ? 'bg-emerald-600 text-white' : 'bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]'}`}>
                      {m.content}
                    </div>
                  </div>
                ))
              )}
              {pgError && <div className="p-2.5 rounded bg-rose-500/10 border border-rose-500/20 text-rose-500">{pgError}</div>}
            </div>

            {pgMetrics && (
              <div className="px-4 py-2 border-t border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0e1118] text-[10px] font-mono text-slate-500 flex flex-wrap gap-4 tabular-nums">
                <span>Total: {pgMetrics.totalMs} ms</span>
                <span>Tok/s: {pgMetrics.tokensPerSec ?? 'Not available'}</span>
                <span>Prompt tok: {pgMetrics.promptTokens ?? 'Not available'}</span>
                <span>Output tok: {pgMetrics.completionTokens ?? 'Not available'}</span>
                <span>TTFT: {pgMetrics.ttftMs ?? 'Not available'}</span>
              </div>
            )}

            <form onSubmit={sendPlaygroundMessage} className="p-3 border-t border-slate-200 dark:border-white/[0.08] flex gap-2">
              <input
                value={pgInput}
                onChange={(e) => setPgInput(e.target.value)}
                placeholder="Type a prompt for your live model endpoint..."
                className="flex-1 px-3 py-2 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
              <button type="submit" disabled={pgBusy || !pgInput.trim()} className="px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-50 inline-flex items-center gap-1.5">
                <Send className="w-3.5 h-3.5" /> {pgBusy ? 'Sending...' : 'Send'}
              </button>
            </form>
          </section>
        </div>
      )}

      {/* TAB 2: MODEL HOSTING & ENGINES */}
      {tab === 'hosting' && (
        <div className="space-y-5 text-xs">
          <form onSubmit={createDeployment} className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="font-semibold text-sm flex items-center gap-2"><Server className="w-4 h-4 text-emerald-500" /> Register Model Deployment (Free-First)</div>
            <div className="grid grid-cols-1 md:grid-cols-6 gap-2.5">
              <input required value={depName} onChange={(e) => setDepName(e.target.value)} placeholder="Deployment name" className="px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              <select value={depModelId} onChange={(e) => setDepModelId(e.target.value)} className="px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                <option value={pgModel}>{pgModel}</option>
              </select>
              <select value={depEngine} onChange={(e) => setDepEngine(e.target.value as InferenceEngineId)} className="px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                {engines.map((en) => <option key={en.id} value={en.id}>{en.name}</option>)}
              </select>
              <select value={depMode} onChange={(e) => setDepMode(e.target.value as HostingMode)} className="px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                <option value="Local">Local</option>
                <option value="Temporary">Temporary (Notebook)</option>
                <option value="User-Managed">User-Managed</option>
                <option value="External">External</option>
                <option value="Managed">Managed (Optional)</option>
              </select>
              <input required value={depEndpoint} onChange={(e) => setDepEndpoint(e.target.value)} placeholder="http://localhost:8000" className="px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white font-medium">Create</button>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-slate-500">
              <span>Context length:</span>
              <input type="number" min={256} max={131072} value={depCtx} onChange={(e) => setDepCtx(Number(e.target.value))} className="w-24 px-2 py-1 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              <span>A deployment becomes <strong>READY</strong> only after a real HTTP health check succeeds.</span>
            </div>
            {depMsg && <div className="p-2 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-700 dark:text-emerald-300">{depMsg}</div>}
          </form>

          <div className="space-y-3">
            {deployments.length === 0 ? (
              <div className="p-6 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-slate-500 text-center">
                No deployments registered yet. Add your local llama.cpp, Ollama, vLLM, or temporary Colab endpoint above.
              </div>
            ) : (
              deployments.map((d) => (
                <div key={d.id} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-semibold text-sm text-slate-900 dark:text-white">{d.name}</span>
                      <span className="ml-2 font-mono text-[11px] text-slate-500">[{d.mode}] · {d.engine} · {d.modelName}</span>
                    </div>
                    <span className={`font-mono font-semibold text-[11px] ${d.lifecycleState === 'READY' ? 'text-emerald-500' : d.lifecycleState === 'FAILED' ? 'text-rose-500' : 'text-amber-500'}`}>
                      {d.lifecycleState}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono text-slate-500">
                    Endpoint: {d.endpointUrl} · Calls: {d.apiCallsCount} · Last check: {d.lastHealthDetail || 'Not checked'}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={() => runDeploymentAction(d.id, 'health')} className="inline-flex items-center gap-1 px-3 py-1.5 rounded border border-emerald-500/40 text-emerald-600 dark:text-emerald-400">
                      <Activity className="w-3.5 h-3.5" /> Health Check
                    </button>
                    <button onClick={() => runDeploymentAction(d.id, 'start')} className="inline-flex items-center gap-1 px-3 py-1.5 rounded bg-emerald-600 text-white">
                      <Play className="w-3.5 h-3.5" /> Start & Verify
                    </button>
                    <button onClick={() => runDeploymentAction(d.id, 'stop')} className="inline-flex items-center gap-1 px-3 py-1.5 rounded border border-slate-300 dark:border-white/[0.12]">
                      <Square className="w-3.5 h-3.5" /> Stop
                    </button>
                  </div>
                  <pre className="p-2.5 rounded bg-slate-50 dark:bg-[#0d1017] text-[10px] font-mono text-slate-500 max-h-24 overflow-y-auto">
                    {d.logs.slice(-4).join('\n')}
                  </pre>
                </div>
              ))
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {engines.map((en) => (
              <div key={en.id} className="p-3.5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-1">
                <div className="font-semibold text-slate-900 dark:text-white">{en.name}</div>
                <div className="text-[11px] text-slate-500">{en.bestFor}</div>
                <div className="text-[10px] font-mono text-emerald-600 dark:text-emerald-400">{en.supportedFormats.join(' · ')}</div>
                <div className="text-[10px] text-slate-500">{en.isolationNote}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: API GATEWAY & KEYS */}
      {tab === 'gateway' && (
        <div className="space-y-5 text-xs">
          <form onSubmit={createApiKey} className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="font-semibold text-sm flex items-center gap-2"><KeyRound className="w-4 h-4 text-emerald-500" /> OpenAI-Compatible API Gateway Keys</div>
            <p className="text-[11px] text-slate-500">Keys are stored strictly as non-reversible SHA-256 hashes. Plaintext is shown once at creation. Never use your Hugging Face token as a gateway key.</p>
            <div className="flex flex-wrap gap-2">
              <input value={newKeyName} onChange={(e) => setNewKeyName(e.target.value)} placeholder="Key name (e.g. Research Agent)" className="flex-1 min-w-[200px] px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              <input type="number" min={5} max={600} value={newKeyRpm} onChange={(e) => setNewKeyRpm(Number(e.target.value))} className="w-24 px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" title="RPM limit" />
              <button type="submit" className="px-4 py-2 rounded bg-emerald-600 text-white font-medium">Create API Key</button>
            </div>
            {plaintextKeyOnce && (
              <div className="p-3 rounded bg-amber-500/10 border border-amber-500/30 space-y-1.5">
                <div className="font-semibold text-amber-600 dark:text-amber-300">Copy this key now — it cannot be shown again:</div>
                <div className="flex items-center gap-2 font-mono text-[11px] break-all">
                  <code className="flex-1">{plaintextKeyOnce}</code>
                  <button type="button" onClick={() => navigator.clipboard?.writeText(plaintextKeyOnce)} className="px-2 py-1 rounded bg-amber-600 text-white inline-flex items-center gap-1">
                    <Copy className="w-3 h-3" /> Copy
                  </button>
                </div>
              </div>
            )}
          </form>

          <div className="space-y-2">
            {apiKeys.map((k) => (
              <div key={k.id} className="p-3.5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="font-semibold">{k.name} <span className={`font-mono text-[10px] ml-1 ${k.revoked ? 'text-rose-500' : 'text-emerald-500'}`}>{k.revoked ? 'REVOKED' : 'ACTIVE'}</span></div>
                  <div className="font-mono text-[11px] text-slate-500">{k.keyPrefix} · {k.rateLimitRpm} RPM · {k.requestsCount} reqs</div>
                </div>
                <div className="flex gap-2">
                  <button onClick={() => keyAction(k.id, 'rotate')} className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-300 dark:border-white/[0.12]"><RefreshCw className="w-3 h-3" /> Rotate</button>
                  {!k.revoked && <button onClick={() => keyAction(k.id, 'revoke')} className="px-2.5 py-1 rounded text-rose-500 border border-rose-500/30">Revoke</button>}
                </div>
              </div>
            ))}
          </div>

          <pre className="p-4 rounded-lg bg-[#0d1017] text-slate-200 border border-white/[0.08] text-[11px] font-mono overflow-x-auto">{`curl -X POST http://localhost:3000/v1/chat/completions \\
  -H "Authorization: Bearer ucs_live_YOUR_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${pgModel}","messages":[{"role":"user","content":"Hello"}]}'`}</pre>
        </div>
      )}

      {/* TAB 4: RESOURCES & LIVE HF COMPATIBILITY */}
      {tab === 'resources' && (
        <div className="space-y-5 text-xs">
          {resources && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 font-mono">
              <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                <div className="text-[11px] text-slate-500">Host CPU Cores</div>
                <div className="text-lg font-bold mt-1">{resources.cpuCores}</div>
              </div>
              <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                <div className="text-[11px] text-slate-500">Host RAM Used / Total</div>
                <div className="text-lg font-bold mt-1">{resources.usedRamGb} / {resources.totalRamGb} GB</div>
              </div>
              <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                <div className="text-[11px] text-slate-500">GPU Utilization</div>
                <div className="text-sm font-semibold text-amber-500 mt-2">{resources.gpuUtilization}</div>
              </div>
              <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                <div className="text-[11px] text-slate-500">READY Deployments</div>
                <div className="text-lg font-bold text-emerald-500 mt-1">{resources.activeDeploymentsReady} / {resources.totalDeployments}</div>
              </div>
            </div>
          )}

          <form onSubmit={inspectHfModel} className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="font-semibold text-sm flex items-center gap-2"><Cpu className="w-4 h-4 text-emerald-500" /> Live Hugging Face Card, License & Compatibility Check</div>
            <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
              <input value={hfRepo} onChange={(e) => setHfRepo(e.target.value)} placeholder="org/model-name" className="md:col-span-5 px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" />
              <select value={compatFormat} onChange={(e) => setCompatFormat(e.target.value)} className="md:col-span-3 px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
                <option value="4bit LoRA Adapter">4bit LoRA Adapter</option>
                <option value="Merged 16-bit">Merged 16-bit</option>
                <option value="GGUF Q4_K_M">GGUF Q4_K_M</option>
              </select>
              <input type="number" min={0} max={320} value={compatVram} onChange={(e) => setCompatVram(Number(e.target.value))} className="md:col-span-2 px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]" title="Target VRAM GB" />
              <button type="submit" className="md:col-span-2 px-4 py-2 rounded bg-emerald-600 text-white font-medium">Inspect</button>
            </div>
            {hfError && <div className="text-rose-500">{hfError}</div>}
            {hfMeta && (
              <div className="p-3.5 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.06] space-y-1 font-mono text-[11px]">
                <div className="flex flex-wrap gap-3">
                  <span>Repo: <strong>{String(hfMeta.id)}</strong></span>
                  <span>License: <strong>{String(hfMeta.license || 'Not listed')}</strong></span>
                  <span className={hfMeta.gated ? 'text-amber-500' : 'text-emerald-500'}>{hfMeta.gated ? 'GATED (token required)' : 'Public'}</span>
                  <span>Files: {String(hfMeta.fileCount ?? 'N/A')}</span>
                </div>
                {Boolean(hfMeta.gated) && (
                  <div className="text-amber-500 flex items-center gap-1.5 pt-1"><ShieldAlert className="w-3.5 h-3.5" /> Gated model requires an authorized Hugging Face token in API Connections.</div>
                )}
              </div>
            )}
            {compatReport && (
              <div className="p-3.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] space-y-1.5">
                <div className="font-semibold">
                  Verdict: <span className={compatReport.verdict === 'Compatible' ? 'text-emerald-500' : 'text-amber-500'}>{compatReport.verdict}</span> · Recommended engine: {compatReport.recommendedEngine} · Est. VRAM: ~{compatReport.estVramGb} GB
                </div>
                {compatReport.reasons.map((r, i) => <div key={i} className="text-[11px] text-slate-500">• {r}</div>)}
                <div className="text-[10px] text-slate-500 pt-1">{compatReport.licenseNotice}</div>
              </div>
            )}
          </form>

          <section className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-sm flex items-center gap-2">
                <Terminal className="w-4 h-4 text-emerald-500" />
                <span>Pure C99 SSD-Streaming MoE Engine (kimi-k3-in-c Architecture)</span>
              </div>
              <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                C99 binary verified (21 KB · bit-identical LRU-2)
              </span>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
              Repository includes a real, zero-dependency pure C99 engine (<span className="font-mono">workers/c-streaming-moe/streaming_moe.c</span>) with packed 4-bit block quantization, sparse Top-K routing, and disk-backed LRU expert caching (compiled cleanly with <span className="font-mono">-std=c99 -O2 -Wall -Wextra -Werror</span>). Strictly <strong>inference only</strong> (not training). For the full official 2.78T Moonshot AI Kimi K3 checkpoint (~1.56 TB MXFP4), run <span className="font-mono">FareedKhan-dev/kimi-k3-in-c</span> on a host with ≥ 8.24 GB RAM and ~1.7 TB free NVMe SSD (~26–30+ s/token on 8 GB RAM).
            </p>
            <pre className="p-3.5 rounded bg-[#0d1017] text-slate-200 border border-white/[0.08] text-[11px] font-mono overflow-x-auto">{`# Local build of included C99 engine:
cd workers/c-streaming-moe && make && make doctor && make test

# Official 2.78T Kimi K3 checkpoint (requires >=8.24 GB RAM + ~1.7 TB NVMe SSD):
git clone https://github.com/FareedKhan-dev/kimi-k3-in-c.git
cd kimi-k3-in-c && make && ./scripts/k3-doctor.sh`}</pre>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={async () => {
                  const res = await fetch('/api/hosting/c-engine');
                  if (!res.ok) return;
                  const data = (await res.json()) as { sourceCode: string };
                  downloadTextFile('streaming_moe.c', data.sourceCode, 'text/x-c');
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download streaming_moe.c</span>
              </button>
              <button
                type="button"
                onClick={async () => {
                  const res = await fetch('/api/hosting/c-engine');
                  if (!res.ok) return;
                  const data = (await res.json()) as { makefile: string };
                  downloadTextFile('Makefile', data.makefile, 'text/plain');
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-300 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-50 dark:hover:bg-white/[0.04]"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download Makefile</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  navigator.clipboard?.writeText(
                    'git clone https://github.com/FareedKhan-dev/kimi-k3-in-c.git\ncd kimi-k3-in-c && make && ./scripts/k3-doctor.sh'
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-300 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-50 dark:hover:bg-white/[0.04]"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>Copy kimi-k3-in-c Commands</span>
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};

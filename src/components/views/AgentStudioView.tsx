import React, { useEffect, useState } from 'react';
import {
  BookmarkCheck,
  Bot,
  CheckCircle2,
  Cpu,
  Database,
  Plus,
  Search,
  Send,
  Sparkles,
  Trash2,
  Wrench,
  XCircle,
} from 'lucide-react';
import type {
  AgentMemoryEntry,
  AgentRecord,
  AgentTemplate,
  KnowledgeSource,
  RegisteredModel,
} from '../../types';

interface AgentStudioViewProps {
  projectId: string;
  agents: AgentRecord[];
  models: RegisteredModel[];
  knowledgeSources: KnowledgeSource[];
  onRefresh: () => void;
}

interface CompatibilityReport {
  modelName: string;
  baseModelId: string;
  verifiedArtifact: boolean;
  engines: { engine: string; compatible: boolean; reason: string }[];
  note: string;
}

interface AgentToolTrace {
  tool: string;
  arguments: Record<string, unknown>;
  resultSummary: string;
  matched: boolean;
}

interface AgentRetrievedChunk {
  sourceName: string;
  origin: string;
  chunkIndex: number;
  score: number;
  text: string;
}

interface AgentTestResponse {
  agentId: string;
  agentName: string;
  modelLabel: string;
  mode: 'rag-tool' | 'endpoint' | 'gemini';
  provenance: string;
  latencyMs: number;
  reply: string;
  retrievedChunks: AgentRetrievedChunk[];
  memoryHits: AgentMemoryEntry[];
  toolTraces: AgentToolTrace[];
}

export const AgentStudioView: React.FC<AgentStudioViewProps> = ({
  projectId,
  agents,
  models,
  knowledgeSources,
  onRefresh,
}) => {
  const [selectedId, setSelectedId] = useState(agents[0]?.id || '');
  const [showCreate, setShowCreate] = useState(false);
  const [templates, setTemplates] = useState<AgentTemplate[]>([]);
  const [templateCat, setTemplateCat] = useState('All');
  const [templateQuery, setTemplateQuery] = useState('');
  const [agentQuery, setAgentQuery] = useState('');
  const [installingTplId, setInstallingTplId] = useState<string | null>(null);

  // Create form state
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [description, setDescription] = useState('');
  const [systemPrompt, setSystemPrompt] = useState('');
  const [modelId, setModelId] = useState(models[0]?.id || '');
  const [temperature, setTemperature] = useState(0.2);
  const [linkedKs, setLinkedKs] = useState<string[]>([]);
  const [toolsInput, setToolsInput] = useState('knowledge_search');

  // Active agent tabs
  const [detailTab, setDetailTab] = useState<'test' | 'memory' | 'compatibility'>('test');

  // Test console state
  const [testMode, setTestMode] = useState<'rag-tool' | 'endpoint' | 'gemini'>('rag-tool');
  const [includeAllWorkspaceKnowledge, setIncludeAllWorkspaceKnowledge] = useState(true);
  const [endpointUrl, setEndpointUrl] = useState('http://localhost:8000/v1/chat/completions');
  const [endpointApiKey, setEndpointApiKey] = useState('');
  const [endpointModelOverride, setEndpointModelOverride] = useState('');
  const [testInput, setTestInput] = useState('');
  const [testResult, setTestResult] = useState<AgentTestResponse | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [savingEval, setSavingEval] = useState(false);
  const [evalSavedMsg, setEvalSavedMsg] = useState<string | null>(null);

  // Memory state
  const [memories, setMemories] = useState<AgentMemoryEntry[]>([]);
  const [memType, setMemType] = useState<AgentMemoryEntry['memoryType']>('Workspace');
  const [memKey, setMemKey] = useState('');
  const [memValue, setMemValue] = useState('');

  // Compatibility state
  const [compatReport, setCompatReport] = useState<CompatibilityReport | null>(null);
  const [compatLoading, setCompatLoading] = useState(false);

  const active = agents.find((a) => a.id === selectedId) || agents[0];

  useEffect(() => {
    fetch('/api/research/agent-templates')
      .then((r) => r.json())
      .then((d) => setTemplates(d.templates || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!active) return;
    fetch(`/api/research/memory/${encodeURIComponent(active.id)}`)
      .then((r) => r.json())
      .then((d) => setMemories(d.memories || []))
      .catch(() => setMemories([]));
    setCompatReport(null);
    setTestResult(null);
    setTestError(null);
    setEvalSavedMsg(null);
    setIncludeAllWorkspaceKnowledge(active.knowledgeSourceIds.length === 0);
  }, [active?.id]);

  const categories = ['All', ...Array.from(new Set(templates.map((t) => t.category)))];
  const visibleTemplates = templates.filter((t) => {
    const matchCat = templateCat === 'All' || t.category === templateCat;
    const q = templateQuery.trim().toLowerCase();
    const matchQ =
      !q ||
      t.name.toLowerCase().includes(q) ||
      t.role.toLowerCase().includes(q) ||
      t.category.toLowerCase().includes(q) ||
      t.description.toLowerCase().includes(q);
    return matchCat && matchQ;
  });

  const filteredAgents = agents.filter((a) => {
    const q = agentQuery.trim().toLowerCase();
    if (!q) return true;
    return (
      a.name.toLowerCase().includes(q) ||
      a.role.toLowerCase().includes(q) ||
      a.modelLabel.toLowerCase().includes(q) ||
      a.description.toLowerCase().includes(q)
    );
  });

  async function installTemplateDirectly(t: AgentTemplate) {
    setInstallingTplId(t.id);
    try {
      const model = models.find((m) => m.id === modelId);
      const res = await fetch('/api/agents', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          name: t.name,
          role: `${t.category} · ${t.role}`,
          description: t.description,
          systemPrompt: t.systemPrompt,
          modelId: model?.id || '',
          modelLabel: model?.name || 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
          isFineTuned: Boolean(model),
          improvementMethod: model ? 'QLoRA Fine-Tuned' : 'Prompt Only',
          knowledgeSourceIds: linkedKs,
          tools: t.recommendedTools,
          temperature: t.suggestedTemp,
          memoryEnabled: true,
        }),
      });
      if (res.ok) {
        const created = (await res.json()) as AgentRecord;
        setSelectedId(created.id);
        setShowCreate(false);
        onRefresh();
      }
    } finally {
      setInstallingTplId(null);
    }
  }

  async function createAgent(e: React.FormEvent) {
    e.preventDefault();
    const model = models.find((m) => m.id === modelId);
    const res = await fetch('/api/agents', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: name || 'Custom Agent',
        role: role || 'Assistant',
        description,
        systemPrompt: systemPrompt || 'You are a helpful specialist agent.',
        modelId,
        modelLabel: model?.name || 'Base Model',
        isFineTuned: Boolean(model),
        improvementMethod: model ? 'QLoRA Fine-Tuned' : linkedKs.length ? 'RAG Grounded' : 'Prompt Only',
        knowledgeSourceIds: linkedKs,
        tools: toolsInput
          .split(',')
          .map((t) => t.trim())
          .filter(Boolean),
        temperature,
        memoryEnabled: true,
      }),
    });
    if (res.ok) {
      const created = (await res.json()) as AgentRecord;
      setSelectedId(created.id);
    }
    setShowCreate(false);
    setName('');
    setRole('');
    setDescription('');
    setSystemPrompt('');
    onRefresh();
  }

  async function deleteAgent(agentId: string) {
    if (agents.length <= 1) return;
    const res = await fetch(`/api/v1/agents/${encodeURIComponent(agentId)}`, { method: 'DELETE' });
    if (res.ok) {
      if (selectedId === agentId) {
        const next = agents.find((a) => a.id !== agentId);
        setSelectedId(next?.id || '');
      }
      onRefresh();
    }
  }

  async function executeTest(promptOverride?: string, modeOverride?: 'rag-tool' | 'endpoint' | 'gemini') {
    const query = (promptOverride ?? testInput).trim();
    const runMode = modeOverride ?? testMode;
    if (!active || !query) return;
    if (promptOverride !== undefined) setTestInput(promptOverride);
    if (modeOverride !== undefined) setTestMode(modeOverride);

    setTesting(true);
    setTestError(null);
    setTestResult(null);
    setEvalSavedMsg(null);
    try {
      const res = await fetch(`/api/agents/${encodeURIComponent(active.id)}/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: query,
          mode: runMode,
          includeAllWorkspaceKnowledge,
          endpointUrl: runMode === 'endpoint' ? endpointUrl : undefined,
          apiKey: runMode === 'endpoint' && endpointApiKey.trim() ? endpointApiKey.trim() : undefined,
          modelOverride:
            runMode === 'endpoint' && endpointModelOverride.trim() ? endpointModelOverride.trim() : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}: Agent test failed`);
      setTestResult(data as AgentTestResponse);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : 'Unable to execute agent test');
    } finally {
      setTesting(false);
    }
  }

  async function testAgent(e: React.FormEvent) {
    e.preventDefault();
    await executeTest();
  }

  async function saveResultToEvalLab() {
    if (!active || !testResult) return;
    setSavingEval(true);
    setEvalSavedMsg(null);
    try {
      const primaryTool = testResult.toolTraces[0];
      const res = await fetch('/api/agent-evals', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          agentId: active.id,
          taskName: `Test Console · ${active.name}`,
          inputPrompt: testInput.trim(),
          modelResponse: testResult.provenance,
          selectedTool: primaryTool?.tool || 'knowledge_search',
          toolArguments: JSON.stringify(primaryTool?.arguments || {}),
          toolResult: primaryTool?.resultSummary || 'Executed via Agent Factory Test Console.',
          finalAnswer: testResult.reply,
          taskCompleted: true,
          toolCorrect: testResult.toolTraces.every((t) => t.matched),
          latencyMs: testResult.latencyMs,
          tokensUsed: Math.max(24, Math.round(testResult.reply.length / 4)),
        }),
      });
      if (res.ok) {
        setEvalSavedMsg('Saved trace to Agent Performance Lab.');
        onRefresh();
      }
    } finally {
      setSavingEval(false);
    }
  }

  async function addMemory(e: React.FormEvent) {
    e.preventDefault();
    if (!active || !memKey.trim() || !memValue.trim()) return;
    const res = await fetch('/api/research/memory', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        agentId: active.id,
        memoryType: memType,
        key: memKey.trim(),
        value: memValue.trim(),
      }),
    });
    if (res.ok) {
      const data = await res.json();
      setMemories((prev) => [data.memory, ...prev]);
      setMemKey('');
      setMemValue('');
    }
  }

  async function deleteMemory(id: string) {
    await fetch(`/api/research/memory/${id}`, { method: 'DELETE' });
    setMemories((prev) => prev.filter((m) => m.id !== id));
  }

  async function checkCompatibility() {
    if (!active?.modelId) return;
    setCompatLoading(true);
    try {
      const res = await fetch(
        `/api/research/models/${encodeURIComponent(active.modelId)}/check-compatibility`,
        { method: 'POST' }
      );
      if (res.ok) setCompatReport(await res.json());
      else setCompatReport(null);
    } finally {
      setCompatLoading(false);
    }
  }

  const quickPrompts = active
    ? [
        `Summarize available sources and tools for ${active.role}`,
        active.knowledgeSourceIds.length > 0 || knowledgeSources.length > 0
          ? 'Search workspace knowledge for Unsloth QLoRA and elasticity metrics'
          : `Validate readiness of ${active.modelLabel} with tools: ${active.tools.slice(0, 2).join(', ') || 'knowledge_search'}`,
      ]
    : [];

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Agent Factory
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Build and test AI agents from {templates.length || 42} editable domain templates across Programming, Music, Video, Audio, Images, Writing, Tracking, Math, Physics, Medicine, Economics, Law & Games.
          </p>
        </div>
        <button
          onClick={() => setShowCreate((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Agent / Templates ({templates.length || 42})</span>
        </button>
      </div>

      {showCreate && (
        <form
          onSubmit={createAgent}
          className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-4 text-xs"
        >
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-900 dark:text-white">
                {templates.length} Editable Domain Templates
              </span>
              <div className="relative w-full sm:w-64">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={templateQuery}
                  onChange={(e) => setTemplateQuery(e.target.value)}
                  placeholder="Search music, math, law, games..."
                  className="w-full pl-8 pr-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08] text-[11px]"
                />
              </div>
            </div>
            <div className="flex flex-wrap gap-1">
              {categories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setTemplateCat(cat)}
                  className={`px-2 py-0.5 rounded text-[11px] transition-colors ${
                    templateCat === cat
                      ? 'bg-emerald-600 text-white'
                      : 'bg-slate-100 dark:bg-[#181d27] text-slate-500 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 max-h-64 overflow-y-auto pr-1">
              {visibleTemplates.map((t) => (
                <div
                  key={t.id}
                  className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] hover:border-emerald-500/40 transition-colors flex flex-col justify-between gap-2"
                >
                  <button
                    type="button"
                    onClick={() => {
                      setName(t.name);
                      setRole(`${t.category} · ${t.role}`);
                      setDescription(t.description);
                      setSystemPrompt(t.systemPrompt);
                      setToolsInput(t.recommendedTools.join(', '));
                      setTemperature(t.suggestedTemp);
                    }}
                    className="text-left"
                  >
                    <div className="text-[10px] text-emerald-600 dark:text-emerald-400 font-medium">
                      {t.category}
                    </div>
                    <div className="font-medium text-slate-900 dark:text-slate-100 truncate mt-0.5">
                      {t.name}
                    </div>
                    <div className="text-[10px] text-slate-500 mt-0.5 line-clamp-2">{t.description}</div>
                  </button>
                  <div className="flex items-center justify-between gap-2 pt-1 border-t border-slate-200/70 dark:border-white/[0.05]">
                    <button
                      type="button"
                      onClick={() => {
                        setName(t.name);
                        setRole(`${t.category} · ${t.role}`);
                        setDescription(t.description);
                        setSystemPrompt(t.systemPrompt);
                        setToolsInput(t.recommendedTools.join(', '));
                        setTemperature(t.suggestedTemp);
                      }}
                      className="text-[10px] text-slate-500 hover:text-slate-900 dark:hover:text-slate-200"
                    >
                      Customize
                    </button>
                    <button
                      type="button"
                      disabled={installingTplId === t.id}
                      onClick={() => installTemplateDirectly(t)}
                      className="px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[10px] font-medium disabled:opacity-50"
                    >
                      {installingTplId === t.id ? 'Adding...' : '+ Add'}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Agent Name"
              className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <input
              value={role}
              onChange={(e) => setRole(e.target.value)}
              placeholder="Role"
              className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>{m.name} ({m.method})</option>
              ))}
              <option value="">Base / External Prompt Only</option>
            </select>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <input
              value={toolsInput}
              onChange={(e) => setToolsInput(e.target.value)}
              placeholder="Tools (comma-separated)"
              className="md:col-span-2 px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <div className="flex items-center gap-2 px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]">
              <span className="text-slate-500">Temp</span>
              <input
                type="number"
                step="0.05"
                min="0"
                max="1.5"
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full bg-transparent font-mono focus:outline-none"
              />
            </div>
          </div>
          <textarea
            rows={3}
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
            placeholder="System prompt and behavior instructions..."
            className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-slate-500">Knowledge Sources:</span>
            {knowledgeSources.map((ks) => (
              <label key={ks.id} className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={linkedKs.includes(ks.id)}
                  onChange={(e) =>
                    setLinkedKs((prev) =>
                      e.target.checked ? [...prev, ks.id] : prev.filter((id) => id !== ks.id)
                    )
                  }
                />
                <span>{ks.name}</span>
              </label>
            ))}
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowCreate(false)} className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]">
              Cancel
            </button>
            <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">
              Create Agent
            </button>
          </div>
        </form>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-4 space-y-2.5">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={agentQuery}
              onChange={(e) => setAgentQuery(e.target.value)}
              placeholder={`Search ${agents.length} domain agents...`}
              className="w-full pl-8 pr-3 py-2 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-xs"
            />
          </div>
          <div className="space-y-2 max-h-[680px] overflow-y-auto pr-1">
          {filteredAgents.map((a) => (
            <div
              key={a.id}
              className={`w-full rounded-lg border transition-colors ${
                active?.id === a.id
                  ? 'bg-emerald-500/10 border-emerald-500/40'
                  : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08]'
              }`}
            >
              <div className="p-4 flex items-start justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setSelectedId(a.id)}
                  className="flex-1 text-left min-w-0"
                >
                  <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-slate-100">
                    <Bot className="w-4 h-4 text-emerald-500 shrink-0" />
                    <span className="truncate">{a.name}</span>
                  </div>
                  <div className="text-[11px] text-slate-500 mt-1">
                    {a.role} · {a.improvementMethod}
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-0.5 truncate">
                    {a.modelLabel}
                  </div>
                </button>
                {agents.length > 1 && (
                  <button
                    type="button"
                    onClick={() => deleteAgent(a.id)}
                    title="Delete agent"
                    className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          ))}
          </div>
        </div>

        <div className="lg:col-span-8 space-y-4">
          {active && (
            <>
              <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-display font-semibold">{active.name}</h2>
                  <span className="text-slate-500">
                    Method: <strong className="text-emerald-600 dark:text-emerald-400">{active.improvementMethod}</strong>
                  </span>
                </div>
                <p className="text-slate-500">{active.description || active.role}</p>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#171b24] font-mono text-[11px] leading-relaxed">
                  {active.systemPrompt}
                </div>
                <div className="text-[11px] text-slate-500 flex flex-wrap gap-3">
                  <span>Tools: {active.tools.join(', ') || 'None'}</span>
                  <span>·</span>
                  <span>Knowledge: {active.knowledgeSourceIds.length}</span>
                  <span>·</span>
                  <span>Memories: {memories.length}</span>
                  <span>·</span>
                  <span>Temp: {active.temperature}</span>
                </div>
              </div>

              <div className="flex gap-1.5 text-xs">
                {([
                  ['test', 'Test Console'],
                  ['memory', `Agent Memory (${memories.length})`],
                  ['compatibility', 'Model Compatibility'],
                ] as const).map(([tabId, label]) => (
                  <button
                    key={tabId}
                    type="button"
                    onClick={() => {
                      setDetailTab(tabId);
                      if (tabId === 'compatibility' && !compatReport) checkCompatibility();
                    }}
                    className={`px-3.5 py-1.5 rounded-md font-medium ${
                      detailTab === tabId
                        ? 'bg-emerald-600 text-white'
                        : 'bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {detailTab === 'test' && (
                <form
                  onSubmit={testAgent}
                  className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3.5 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">
                      Execution Runtime
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {([
                        ['rag-tool', 'RAG + Memory + Tools'],
                        ['endpoint', 'Live Model Endpoint'],
                        ['gemini', 'Cloud Gemini'],
                      ] as const).map(([modeId, modeLabel]) => (
                        <button
                          key={modeId}
                          type="button"
                          onClick={() => {
                            setTestMode(modeId);
                            setTestError(null);
                          }}
                          className={`px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
                            testMode === modeId
                              ? 'bg-emerald-600 border-emerald-600 text-white'
                              : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-300'
                          }`}
                        >
                          {modeLabel}
                        </button>
                      ))}
                    </div>
                  </div>

                  <p className="text-[11px] text-slate-500">
                    {testMode === 'rag-tool' &&
                      'Runs real workspace RAG retrieval, agent memory lookup, and declared tool execution locally with zero paid API dependency.'}
                    {testMode === 'endpoint' &&
                      'Sends your agent system prompt, retrieved knowledge, and memories to a live OpenAI-compatible server (vLLM, llama.cpp, Ollama, or Colab tunnel).'}
                    {testMode === 'gemini' &&
                      'Routes prompt + RAG context + memories through server-side Gemini Interactions API when active billing/quota is available.'}
                  </p>

                  {testMode === 'endpoint' && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2 p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
                      <input
                        value={endpointUrl}
                        onChange={(e) => setEndpointUrl(e.target.value)}
                        placeholder="http://localhost:8000/v1/chat/completions"
                        className="md:col-span-2 px-2.5 py-1.5 font-mono text-[11px] rounded bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
                      />
                      <input
                        value={endpointModelOverride}
                        onChange={(e) => setEndpointModelOverride(e.target.value)}
                        placeholder={`Model (${active.modelLabel})`}
                        className="px-2.5 py-1.5 font-mono text-[11px] rounded bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
                      />
                      <input
                        type="password"
                        value={endpointApiKey}
                        onChange={(e) => setEndpointApiKey(e.target.value)}
                        placeholder="Optional Bearer token for external OpenAI endpoint"
                        className="md:col-span-3 px-2.5 py-1.5 font-mono text-[11px] rounded bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
                      />
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                      <input
                        type="checkbox"
                        checked={includeAllWorkspaceKnowledge}
                        onChange={(e) => setIncludeAllWorkspaceKnowledge(e.target.checked)}
                      />
                      <span>Include project Knowledge & Research documents if agent has 0 linked sources</span>
                    </label>
                    <div className="flex flex-wrap gap-1.5">
                      {quickPrompts.map((qp, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => executeTest(qp)}
                          className="px-2 py-0.5 rounded bg-slate-100 dark:bg-[#171b24] hover:border-emerald-500/40 border border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-300 text-[10px]"
                        >
                          Quick Test {idx + 1}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex gap-2">
                    <input
                      value={testInput}
                      onChange={(e) => setTestInput(e.target.value)}
                      placeholder="Ask this agent a question..."
                      className="flex-1 px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                    <button
                      type="submit"
                      disabled={testing || !testInput.trim()}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50"
                    >
                      <Send className="w-3.5 h-3.5" />
                      <span>{testing ? 'Running...' : 'Test'}</span>
                    </button>
                  </div>

                  {testError && (
                    <div className="p-3 rounded bg-rose-500/10 border border-rose-500/30 text-xs text-rose-500 space-y-2">
                      <div>{testError}</div>
                      {testMode !== 'rag-tool' && (
                        <button
                          type="button"
                          onClick={() => executeTest(undefined, 'rag-tool')}
                          className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-emerald-600 text-white text-[11px] font-medium"
                        >
                          <Sparkles className="w-3 h-3" />
                          <span>Run with Local RAG + Memory + Tools instead</span>
                        </button>
                      )}
                    </div>
                  )}

                  {testResult && (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded bg-emerald-500/10 border border-emerald-500/25 text-[11px]">
                        <div className="flex flex-wrap items-center gap-2 text-emerald-700 dark:text-emerald-300 font-medium">
                          <span>{testResult.provenance}</span>
                          <span>·</span>
                          <span className="font-mono">{testResult.latencyMs} ms</span>
                          <span>·</span>
                          <span>{testResult.retrievedChunks.length} RAG chunk(s)</span>
                          <span>·</span>
                          <span>{testResult.memoryHits.length} memory hit(s)</span>
                        </div>
                        <button
                          type="button"
                          onClick={saveResultToEvalLab}
                          disabled={savingEval}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-600 text-white text-[11px] font-medium disabled:opacity-50"
                        >
                          <BookmarkCheck className="w-3 h-3" />
                          <span>{savingEval ? 'Saving...' : 'Save to Eval Lab'}</span>
                        </button>
                      </div>

                      {evalSavedMsg && (
                        <div className="text-[11px] text-emerald-600 dark:text-emerald-400">
                          {evalSavedMsg}
                        </div>
                      )}

                      <pre className="p-3.5 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.06] text-xs whitespace-pre-wrap leading-relaxed font-mono">
                        {testResult.reply}
                      </pre>

                      {(testResult.toolTraces.length > 0 || testResult.retrievedChunks.length > 0) && (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
                          <div className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] space-y-1.5">
                            <div className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-slate-100">
                              <Wrench className="w-3.5 h-3.5 text-emerald-500" />
                              <span>Executed Tools ({testResult.toolTraces.length})</span>
                            </div>
                            {testResult.toolTraces.map((tr, i) => (
                              <div key={i} className="border-t border-slate-200 dark:border-white/[0.06] pt-1.5">
                                <div className="font-mono text-emerald-600 dark:text-emerald-400">{tr.tool}</div>
                                <div className="text-slate-500 mt-0.5">{tr.resultSummary}</div>
                              </div>
                            ))}
                          </div>

                          <div className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] space-y-1.5">
                            <div className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-slate-100">
                              <Database className="w-3.5 h-3.5 text-emerald-500" />
                              <span>Retrieved Passages ({testResult.retrievedChunks.length})</span>
                            </div>
                            {testResult.retrievedChunks.length === 0 ? (
                              <div className="text-slate-500 pt-1">
                                No matching passages found for this query.
                              </div>
                            ) : (
                              testResult.retrievedChunks.map((ch, i) => (
                                <div key={i} className="border-t border-slate-200 dark:border-white/[0.06] pt-1.5">
                                  <div className="font-mono text-slate-700 dark:text-slate-300">
                                    {ch.sourceName} #{ch.chunkIndex} (score {ch.score})
                                  </div>
                                  <div className="text-slate-500 line-clamp-2 mt-0.5">{ch.text}</div>
                                </div>
                              ))
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </form>
              )}

              {detailTab === 'memory' && (
                <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4 text-xs">
                  <p className="text-[11px] text-slate-500">
                    Inspect, add, and delete workspace-isolated memories. Never store passwords, API keys, or sensitive personal data in agent memory.
                  </p>
                  <form onSubmit={addMemory} className="grid grid-cols-1 md:grid-cols-12 gap-2">
                    <select
                      value={memType}
                      onChange={(e) => setMemType(e.target.value as AgentMemoryEntry['memoryType'])}
                      className="md:col-span-3 px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    >
                      <option value="Workspace">Workspace</option>
                      <option value="Conversation">Conversation</option>
                      <option value="Session">Session</option>
                      <option value="Long-Term Knowledge">Long-Term Knowledge</option>
                      <option value="User Preference">User Preference</option>
                    </select>
                    <input
                      required
                      value={memKey}
                      onChange={(e) => setMemKey(e.target.value)}
                      placeholder="Key (e.g. citation_style)"
                      className="md:col-span-3 px-2.5 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                    <input
                      required
                      value={memValue}
                      onChange={(e) => setMemValue(e.target.value)}
                      placeholder="Memory value..."
                      className="md:col-span-4 px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                    <button type="submit" className="md:col-span-2 px-3 py-2 rounded bg-emerald-600 text-white font-medium">
                      Save
                    </button>
                  </form>
                  <div className="space-y-2">
                    {memories.length === 0 ? (
                      <div className="text-slate-500">No memory entries saved for this agent yet.</div>
                    ) : (
                      memories.map((m) => (
                        <div
                          key={m.id}
                          className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] flex items-start justify-between gap-3"
                        >
                          <div className="space-y-0.5 min-w-0">
                            <div className="font-mono text-[11px] text-emerald-600 dark:text-emerald-400">
                              [{m.memoryType}] {m.key}
                            </div>
                            <div className="text-slate-700 dark:text-slate-300 break-words">{m.value}</div>
                          </div>
                          <button
                            type="button"
                            onClick={() => deleteMemory(m.id)}
                            className="text-slate-400 hover:text-rose-500 shrink-0"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}

              {detailTab === 'compatibility' && (
                <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 font-semibold">
                      <Cpu className="w-4 h-4 text-emerald-500" />
                      <span>Adapter & Inference Engine Compatibility</span>
                    </div>
                    <button
                      type="button"
                      onClick={checkCompatibility}
                      disabled={compatLoading || !active.modelId}
                      className="px-3 py-1 rounded bg-slate-100 dark:bg-[#171b24] hover:text-emerald-500"
                    >
                      {compatLoading ? 'Checking...' : 'Re-check'}
                    </button>
                  </div>
                  {!compatReport ? (
                    <div className="text-slate-500">
                      Link a registered Unsloth model to validate adapter compatibility across Transformers, vLLM, and llama.cpp.
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      <div className="text-[11px] font-mono text-slate-500">
                        Model: {compatReport.modelName} · Base: {compatReport.baseModelId} · Verified Artifact:{' '}
                        {compatReport.verifiedArtifact ? 'Yes' : 'Reference/Unverified'}
                      </div>
                      {compatReport.engines.map((eng) => (
                        <div
                          key={eng.engine}
                          className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] flex items-start gap-2.5"
                        >
                          {eng.compatible ? (
                            <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                          )}
                          <div>
                            <div className="font-semibold text-slate-900 dark:text-slate-100">{eng.engine}</div>
                            <div className="text-[11px] text-slate-500 mt-0.5">{eng.reason}</div>
                          </div>
                        </div>
                      ))}
                      <p className="text-[11px] text-slate-500">{compatReport.note}</p>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};

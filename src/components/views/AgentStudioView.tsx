import React, { useEffect, useState } from 'react';
import { Bot, CheckCircle2, Cpu, Plus, Send, Trash2, XCircle } from 'lucide-react';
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
  const [testInput, setTestInput] = useState('');
  const [testReply, setTestReply] = useState('');
  const [testError, setTestError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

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
  }, [active?.id]);

  const categories = ['All', ...Array.from(new Set(templates.map((t) => t.category)))];
  const visibleTemplates =
    templateCat === 'All' ? templates : templates.filter((t) => t.category === templateCat);

  async function createAgent(e: React.FormEvent) {
    e.preventDefault();
    const model = models.find((m) => m.id === modelId);
    await fetch('/api/agents', {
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
    setShowCreate(false);
    setName('');
    setRole('');
    setDescription('');
    setSystemPrompt('');
    onRefresh();
  }

  async function testAgent(e: React.FormEvent) {
    e.preventDefault();
    if (!active || !testInput.trim()) return;
    setTesting(true);
    setTestError(null);
    setTestReply('');
    try {
      let context = '';
      if (active.knowledgeSourceIds.length > 0) {
        const kr = await fetch('/api/knowledge/retrieve', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: testInput, sourceIds: active.knowledgeSourceIds }),
        });
        if (kr.ok) {
          const kd = await kr.json();
          if (kd.results?.length) {
            context = kd.results
              .map((r: { sourceName: string; chunkIndex: number; text: string }) => `[${r.sourceName} #${r.chunkIndex}] ${r.text}`)
              .join('\n');
          }
        }
      }
      const memContext = memories.length
        ? `\nWorkspace Memory:\n${memories.slice(0, 6).map((m) => `- ${m.key}: ${m.value}`).join('\n')}`
        : '';
      const res = await fetch('/api/assistant/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: testInput,
          context: (context ? `Retrieved Knowledge:\n${context}` : '') + memContext || undefined,
          systemPrompt: `${active.systemPrompt}\n\nNote: Testing agent configuration "${active.name}" (${active.modelLabel}).`,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Agent test failed');
      setTestReply(data.reply + (context ? `\n\n---\nSources consulted:\n${context}` : ''));
    } catch (err) {
      setTestError(err instanceof Error ? err.message : 'Unable to execute test');
    } finally {
      setTesting(false);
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

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Agent Factory
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Build AI agents from 16 editable templates bound to Unsloth adapters, RAG knowledge bases, and configurable agent memory.
          </p>
        </div>
        <button
          onClick={() => setShowCreate((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Agent / Templates</span>
        </button>
      </div>

      {showCreate && (
        <form
          onSubmit={createAgent}
          className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-4 text-xs"
        >
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-900 dark:text-white">
                16 Editable Agent Factory Templates
              </span>
              <div className="flex flex-wrap gap-1">
                {categories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setTemplateCat(cat)}
                    className={`px-2 py-0.5 rounded text-[11px] ${
                      templateCat === cat
                        ? 'bg-emerald-600 text-white'
                        : 'bg-slate-100 dark:bg-[#181d27] text-slate-500'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 max-h-48 overflow-y-auto pr-1">
              {visibleTemplates.map((t) => (
                <button
                  type="button"
                  key={t.id}
                  onClick={() => {
                    setName(t.name);
                    setRole(t.role);
                    setDescription(t.description);
                    setSystemPrompt(t.systemPrompt);
                    setToolsInput(t.recommendedTools.join(', '));
                    setTemperature(t.suggestedTemp);
                  }}
                  className="text-left p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] hover:border-emerald-500/50 transition-colors"
                >
                  <div className="font-medium text-slate-900 dark:text-slate-100 truncate">
                    {t.name}
                  </div>
                  <div className="text-[10px] text-slate-500 mt-0.5 line-clamp-1">{t.role}</div>
                </button>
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
        <div className="lg:col-span-4 space-y-2">
          {agents.map((a) => (
            <button
              key={a.id}
              onClick={() => setSelectedId(a.id)}
              className={`w-full text-left p-4 rounded-lg border transition-colors ${
                active?.id === a.id
                  ? 'bg-emerald-500/10 border-emerald-500/40'
                  : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08]'
              }`}
            >
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-slate-100">
                <Bot className="w-4 h-4 text-emerald-500" />
                <span>{a.name}</span>
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                {a.role} · {a.improvementMethod}
              </div>
              <div className="text-[11px] font-mono text-slate-500 mt-0.5 truncate">
                {a.modelLabel}
              </div>
            </button>
          ))}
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
                  className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3"
                >
                  <p className="text-[11px] text-slate-500">
                    Retrieves matching knowledge chunks and active workspace memory entries. (Prompt/RAG edits do not alter underlying fine-tuned weights.)
                  </p>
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
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 text-white text-xs font-medium disabled:opacity-50"
                    >
                      <Send className="w-3.5 h-3.5" />
                      <span>{testing ? 'Running...' : 'Test'}</span>
                    </button>
                  </div>
                  {testError && <div className="text-xs text-rose-500">{testError}</div>}
                  {testReply && (
                    <pre className="p-3 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.06] text-xs whitespace-pre-wrap leading-relaxed">
                      {testReply}
                    </pre>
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

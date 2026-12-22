import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  Package,
  Plus,
  Search,
  ShieldCheck,
  Store,
  Trash2,
  Upload,
  Wrench,
  XCircle,
} from 'lucide-react';
import type {
  KnowledgeSource,
  MarketplaceAgentPackage,
  MarketplaceCompatibilityReport,
  NavSection,
  RegisteredModel,
  SkillDefinition,
} from '../../types';
import { downloadTextFile } from '../../lib/download';

interface MarketplaceViewProps {
  projectId: string;
  models: RegisteredModel[];
  knowledgeSources: KnowledgeSource[];
  onRefreshWorkspace: () => void;
  onNavigate: (nav: NavSection) => void;
}

export const MarketplaceView: React.FC<MarketplaceViewProps> = ({
  projectId,
  models,
  knowledgeSources,
  onRefreshWorkspace,
  onNavigate,
}) => {
  const [tab, setTab] = useState<'agents' | 'skills' | 'packages'>('agents');
  const [skills, setSkills] = useState<SkillDefinition[]>([]);
  const [agents, setAgents] = useState<MarketplaceAgentPackage[]>([]);
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState('All');
  const [selectedAgentId, setSelectedAgentId] = useState('');

  // Install / Compatibility state
  const [selectedModelId, setSelectedModelId] = useState(models[0]?.id || '');
  const [selectedKsIds, setSelectedKsIds] = useState<string[]>([]);
  const [customAttachedSkills, setCustomAttachedSkills] = useState<string[]>([]);
  const [compatReport, setCompatReport] = useState<MarketplaceCompatibilityReport | null>(null);
  const [approveSensitive, setApproveSensitive] = useState(false);
  const [actionMessage, setActionMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  // Create custom skill state
  const [showSkillForm, setShowSkillForm] = useState(false);
  const [skName, setSkName] = useState('');
  const [skCat, setSkCat] = useState('Custom');
  const [skDesc, setSkDesc] = useState('');
  const [skInstructions, setSkInstructions] = useState('');
  const [skTools, setSkTools] = useState('knowledge_search');
  const [skPerms, setSkPerms] = useState('knowledge_read');
  const [skTimeout, setSkTimeout] = useState(30);

  // Import / Export state
  const [importJson, setImportJson] = useState('');
  const [importScan, setImportScan] = useState<{
    status: 'Pass' | 'Review Required' | 'Blocked';
    findings: string[];
    sensitivePermissions: string[];
  } | null>(null);
  const [importApprove, setImportApprove] = useState(false);

  async function loadCatalog() {
    const res = await fetch('/api/marketplace/catalog');
    if (!res.ok) return;
    const data = await res.json();
    setSkills(data.skills || []);
    setAgents(data.agents || []);
    if (!selectedAgentId && data.agents?.length) {
      setSelectedAgentId(data.agents[0].id);
      setCustomAttachedSkills(data.agents[0].attachedSkillIds || []);
    }
  }

  useEffect(() => {
    loadCatalog();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const activeAgent = agents.find((a) => a.id === selectedAgentId) || agents[0];

  useEffect(() => {
    if (activeAgent) {
      setCustomAttachedSkills(activeAgent.attachedSkillIds || []);
      setCompatReport(null);
      setApproveSensitive(false);
      setActionMessage(null);
    }
  }, [activeAgent?.id]);

  const categories = [
    'All',
    ...Array.from(new Set((tab === 'skills' ? skills : agents).map((x) => x.category))),
  ];

  const filteredAgents = agents.filter(
    (a) =>
      (category === 'All' || a.category === category) &&
      (a.name.toLowerCase().includes(search.toLowerCase()) ||
        a.description.toLowerCase().includes(search.toLowerCase()))
  );

  const filteredSkills = skills.filter(
    (s) =>
      (category === 'All' || s.category === category) &&
      (s.name.toLowerCase().includes(search.toLowerCase()) ||
        s.description.toLowerCase().includes(search.toLowerCase()))
  );

  async function runCompatibility() {
    if (!activeAgent) return;
    const res = await fetch(`/api/marketplace/agents/${activeAgent.id}/check-compatibility`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId: selectedModelId || undefined }),
    });
    if (res.ok) {
      const data = await res.json();
      setCompatReport(data.report);
    }
  }

  async function installAgent() {
    if (!activeAgent) return;
    setActionMessage(null);
    const res = await fetch(`/api/marketplace/agents/${activeAgent.id}/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        modelId: selectedModelId || undefined,
        knowledgeSourceIds: selectedKsIds,
        attachedSkillIds: customAttachedSkills,
        approveSensitivePermissions: approveSensitive,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      if (data.report) setCompatReport(data.report);
      setActionMessage({ type: 'err', text: data.error || 'Installation failed.' });
      return;
    }
    onRefreshWorkspace();
    setActionMessage({
      type: 'ok',
      text: `Installed "${data.agent.name}" (v${data.agent.version}) into your active workspace.`,
    });
  }

  async function duplicateAgent() {
    if (!activeAgent) return;
    const res = await fetch(`/api/marketplace/agents/${activeAgent.id}/duplicate`, {
      method: 'POST',
    });
    const data = await res.json();
    if (res.ok) {
      await loadCatalog();
      setSelectedAgentId(data.agent.id);
      setActionMessage({ type: 'ok', text: `Created editable custom copy "${data.agent.name}".` });
    }
  }

  async function exportItem(type: 'agent' | 'skill' | 'workspace-bundle', id = 'all') {
    const res = await fetch(`/api/marketplace/export/${type}/${encodeURIComponent(id)}`);
    if (!res.ok) return;
    const data = await res.json();
    downloadTextFile(
      `${data.name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.ucs.json`,
      JSON.stringify(data, null, 2),
      'application/json'
    );
  }

  async function createCustomSkill(e: React.FormEvent) {
    e.preventDefault();
    setActionMessage(null);
    const res = await fetch('/api/marketplace/skills', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: skName,
        category: skCat,
        description: skDesc,
        executionInstructions: skInstructions,
        requiredTools: skTools.split(',').map((t) => t.trim()).filter(Boolean),
        permissions: skPerms.split(',').map((p) => p.trim()).filter(Boolean),
        timeoutSec: skTimeout,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setActionMessage({
        type: 'err',
        text: data.error || 'Skill creation rejected by security scanner.',
      });
      return;
    }
    setSkName('');
    setSkDesc('');
    setSkInstructions('');
    setShowSkillForm(false);
    await loadCatalog();
    setActionMessage({ type: 'ok', text: `Registered skill "${data.skill.name}" (security: ${data.skill.securityStatus}).` });
  }

  async function deleteCustomSkill(id: string) {
    await fetch(`/api/marketplace/skills/${id}`, { method: 'DELETE' });
    await loadCatalog();
  }

  async function scanImportPackage(dryRunOnly: boolean) {
    setActionMessage(null);
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(importJson);
    } catch {
      setActionMessage({ type: 'err', text: 'Invalid JSON package syntax.' });
      return;
    }
    const res = await fetch('/api/marketplace/import', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        packageJson: parsed,
        approveSensitivePermissions: importApprove,
        dryRunScanOnly: dryRunOnly,
      }),
    });
    const data = await res.json();
    if (data.scan) setImportScan(data.scan);
    if (!res.ok) {
      setActionMessage({ type: 'err', text: data.error || 'Import blocked.' });
      return;
    }
    if (dryRunOnly) {
      setActionMessage({
        type: 'ok',
        text: `Scan complete (${data.scan.status}): ${data.agentsCount} agent(s), ${data.skillsCount} skill(s).`,
      });
    } else {
      setImportJson('');
      setImportApprove(false);
      await loadCatalog();
      setActionMessage({
        type: 'ok',
        text: `Imported ${data.importedAgents} agent(s) and ${data.importedSkills} skill(s) safely.`,
      });
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Store className="w-5 h-5 text-emerald-500" />
            <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
              AI Skills Marketplace & Agent Library
            </h1>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Install reusable agents, attach validated skills, inspect permission scans, and export credential-free portable packages.
          </p>
        </div>
        <div className="flex gap-1.5 text-xs">
          {([
            ['agents', `Agents (${agents.length})`],
            ['skills', `Skills (${skills.length})`],
            ['packages', 'Import / Export'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              onClick={() => {
                setTab(id);
                setCategory('All');
                setActionMessage(null);
              }}
              className={`px-3.5 py-1.5 rounded-md font-medium ${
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

      {actionMessage && (
        <div
          className={`p-3 rounded-lg text-xs border flex items-center justify-between gap-3 ${
            actionMessage.type === 'ok'
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
              : 'bg-rose-500/10 border-rose-500/30 text-rose-600 dark:text-rose-400'
          }`}
        >
          <span>{actionMessage.text}</span>
          {actionMessage.type === 'ok' && tab === 'agents' && (
            <button onClick={() => onNavigate('agent-studio')} className="underline font-medium shrink-0">
              Open Agent Factory →
            </button>
          )}
        </div>
      )}

      {tab !== 'packages' && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={`Search ${tab}...`}
              className="w-full pl-9 pr-3 py-1.5 rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <div className="flex flex-wrap gap-1">
            {categories.map((cat) => (
              <button
                key={cat}
                onClick={() => setCategory(cat)}
                className={`px-2.5 py-1 rounded-md text-[11px] font-medium ${
                  category === cat
                    ? 'bg-emerald-600 text-white'
                    : 'bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-slate-500'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
          {tab === 'skills' && (
            <button
              onClick={() => setShowSkillForm((v) => !v)}
              className="ml-auto inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-600 text-white font-medium"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>Create Skill</span>
            </button>
          )}
        </div>
      )}

      {/* TAB 1: AGENT LIBRARY */}
      {tab === 'agents' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 space-y-2.5">
            {filteredAgents.map((a) => (
              <button
                key={a.id}
                onClick={() => setSelectedAgentId(a.id)}
                className={`w-full text-left p-4 rounded-lg border transition-colors ${
                  activeAgent?.id === a.id
                    ? 'bg-emerald-500/10 border-emerald-500/40'
                    : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08]'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="font-semibold text-xs text-slate-900 dark:text-white">{a.name}</div>
                  <span
                    className={`text-[10px] font-mono ${
                      a.securityStatus === 'Pass'
                        ? 'text-emerald-500'
                        : a.securityStatus === 'Review Required'
                          ? 'text-amber-500'
                          : 'text-rose-500'
                    }`}
                  >
                    v{a.version}
                  </span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1 line-clamp-2">{a.description}</div>
                <div className="text-[10px] font-mono text-slate-500 mt-2">
                  {a.category} · {a.attachedSkillIds.length} skill(s) · {a.source}
                </div>
              </button>
            ))}
          </div>

          <div className="lg:col-span-8">
            {activeAgent && (
              <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4 text-xs">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-base font-display font-bold text-slate-900 dark:text-white">
                      {activeAgent.name}
                    </h2>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      {activeAgent.role} · {activeAgent.category} · v{activeAgent.version} ({activeAgent.source})
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      onClick={duplicateAgent}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 dark:border-white/[0.1] hover:border-emerald-500/40"
                    >
                      <Copy className="w-3.5 h-3.5" />
                      <span>Duplicate</span>
                    </button>
                    <button
                      onClick={() => exportItem('agent', activeAgent.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 dark:border-white/[0.1] hover:border-emerald-500/40"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>Export JSON</span>
                    </button>
                  </div>
                </div>

                <p className="text-slate-600 dark:text-slate-300 leading-relaxed">{activeAgent.documentation}</p>

                <div className="p-3 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.06] font-mono text-[11px] leading-relaxed">
                  {activeAgent.systemPrompt}
                </div>

                <div className="space-y-2">
                  <div className="font-semibold text-slate-800 dark:text-slate-200">
                    Attach / Detach Reusable Skills ({customAttachedSkills.length})
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {skills.map((sk) => {
                      const attached = customAttachedSkills.includes(sk.id);
                      return (
                        <button
                          key={sk.id}
                          type="button"
                          onClick={() =>
                            setCustomAttachedSkills((prev) =>
                              attached ? prev.filter((id) => id !== sk.id) : [...prev, sk.id]
                            )
                          }
                          className={`px-2.5 py-1 rounded text-[11px] border transition-colors ${
                            attached
                              ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-700 dark:text-emerald-300'
                              : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.06] text-slate-500'
                          }`}
                        >
                          {sk.name}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-200 dark:border-white/[0.06]">
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">Target Model</label>
                    <select
                      value={selectedModelId}
                      onChange={(e) => setSelectedModelId(e.target.value)}
                      className="w-full px-2.5 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    >
                      {models.map((m) => (
                        <option key={m.id} value={m.id}>{m.name} ({m.method})</option>
                      ))}
                      <option value="">Prompt / RAG Mode (No registered model)</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">Link Knowledge Bases</label>
                    <div className="flex flex-wrap gap-2 py-1.5">
                      {knowledgeSources.map((ks) => (
                        <label key={ks.id} className="inline-flex items-center gap-1.5 text-[11px]">
                          <input
                            type="checkbox"
                            checked={selectedKsIds.includes(ks.id)}
                            onChange={(e) =>
                              setSelectedKsIds((prev) =>
                                e.target.checked ? [...prev, ks.id] : prev.filter((id) => id !== ks.id)
                              )
                            }
                          />
                          <span className="truncate max-w-[160px]">{ks.name}</span>
                        </label>
                      ))}
                    </div>
                  </div>
                </div>

                {activeAgent.evaluationTests.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="font-semibold text-slate-800 dark:text-slate-200">
                      Included Evaluation Tests
                    </div>
                    {activeAgent.evaluationTests.map((t) => (
                      <div key={t.name} className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] text-[11px]">
                        <span className="font-semibold">{t.name}:</span> {t.input} —{' '}
                        <span className="text-slate-500">{t.expectedCriteria}</span>
                      </div>
                    ))}
                  </div>
                )}

                {activeAgent.sensitivePermissions.length > 0 && (
                  <label className="flex items-start gap-2 p-3 rounded bg-amber-500/10 border border-amber-500/25 text-[11px] text-amber-700 dark:text-amber-300">
                    <input
                      type="checkbox"
                      checked={approveSensitive}
                      onChange={(e) => setApproveSensitive(e.target.checked)}
                      className="mt-0.5"
                    />
                    <span>
                      I explicitly approve sensitive permissions for this agent:{' '}
                      <strong>{activeAgent.sensitivePermissions.join(', ')}</strong>
                    </span>
                  </label>
                )}

                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={runCompatibility}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md border border-slate-300 dark:border-white/[0.14] font-medium hover:border-emerald-500/50"
                  >
                    <ShieldCheck className="w-4 h-4 text-emerald-500" />
                    <span>Run Compatibility Check</span>
                  </button>
                  <button
                    onClick={installAgent}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-medium"
                  >
                    <Package className="w-4 h-4" />
                    <span>Install into Active Project</span>
                  </button>
                </div>

                {compatReport && (
                  <div className="p-3.5 rounded-lg bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08] space-y-2">
                    <div className="flex items-center justify-between font-semibold">
                      <span>Compatibility Engine Result</span>
                      <span
                        className={
                          compatReport.status === 'Compatible'
                            ? 'text-emerald-500'
                            : compatReport.status === 'Warnings'
                              ? 'text-amber-500'
                              : 'text-rose-500'
                        }
                      >
                        {compatReport.status}
                      </span>
                    </div>
                    <div className="space-y-1">
                      {compatReport.checks.map((c, idx) => (
                        <div key={idx} className="flex items-start gap-2 text-[11px]">
                          {c.status === 'pass' ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500 shrink-0 mt-0.5" />
                          ) : c.status === 'warn' ? (
                            <AlertTriangle className="w-3.5 h-3.5 text-amber-500 shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-3.5 h-3.5 text-rose-500 shrink-0 mt-0.5" />
                          )}
                          <span>
                            <strong>{c.label}:</strong> {c.detail}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: SKILLS LIBRARY */}
      {tab === 'skills' && (
        <div className="space-y-4">
          {showSkillForm && (
            <form
              onSubmit={createCustomSkill}
              className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-3 text-xs"
            >
              <div className="font-semibold">Create Reusable Skill (Security Scanned)</div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <input
                  required
                  value={skName}
                  onChange={(e) => setSkName(e.target.value)}
                  placeholder="Skill Name"
                  className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <input
                  value={skCat}
                  onChange={(e) => setSkCat(e.target.value)}
                  placeholder="Category"
                  className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <input
                  type="number"
                  min={5}
                  max={300}
                  value={skTimeout}
                  onChange={(e) => setSkTimeout(Number(e.target.value))}
                  placeholder="Timeout (sec)"
                  className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <input
                required
                value={skDesc}
                onChange={(e) => setSkDesc(e.target.value)}
                placeholder="Description..."
                className="w-full px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
              <textarea
                required
                rows={3}
                value={skInstructions}
                onChange={(e) => setSkInstructions(e.target.value)}
                placeholder="Execution instructions (no eval/exec/shell commands or API keys)..."
                className="w-full p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <input
                  value={skTools}
                  onChange={(e) => setSkTools(e.target.value)}
                  placeholder="Required tools (comma-separated)"
                  className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <input
                  value={skPerms}
                  onChange={(e) => setSkPerms(e.target.value)}
                  placeholder="Permissions (e.g. knowledge_read)"
                  className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
              </div>
              <div className="flex justify-end gap-2">
                <button type="button" onClick={() => setShowSkillForm(false)} className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]">
                  Cancel
                </button>
                <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">
                  Save Skill
                </button>
              </div>
            </form>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {filteredSkills.map((sk) => (
              <div
                key={sk.id}
                className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2.5 text-xs"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-slate-900 dark:text-white">
                    <Wrench className="w-3.5 h-3.5 text-emerald-500" />
                    <span>{sk.name}</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[10px] text-slate-500">v{sk.version}</span>
                    {sk.source !== 'built-in' && (
                      <button onClick={() => deleteCustomSkill(sk.id)} className="text-slate-400 hover:text-rose-500">
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
                <p className="text-[11px] text-slate-500 leading-relaxed">{sk.description}</p>
                <div className="text-[10px] font-mono text-slate-500 space-y-0.5">
                  <div>Tools: {sk.requiredTools.join(', ') || 'none'}</div>
                  <div>
                    Timeout: {sk.timeoutSec}s · Security:{' '}
                    <span className={sk.securityStatus === 'Pass' ? 'text-emerald-500' : 'text-amber-500'}>
                      {sk.securityStatus}
                    </span>
                  </div>
                </div>
                <div className="flex items-center justify-between pt-2 border-t border-slate-200 dark:border-white/[0.06]">
                  <span className="text-[10px] text-slate-500">{sk.category} · {sk.source}</span>
                  <button
                    onClick={() => exportItem('skill', sk.id)}
                    className="inline-flex items-center gap-1 text-[11px] text-emerald-500 hover:underline"
                  >
                    <Download className="w-3 h-3" />
                    <span>Export</span>
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: IMPORT / EXPORT PORTABLE PACKAGES */}
      {tab === 'packages' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4">
            <div className="flex items-center gap-2 font-semibold text-sm">
              <Download className="w-4 h-4 text-emerald-500" />
              <span>Export Portable Bundle (ucs.package/v1)</span>
            </div>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Exports custom agent definitions, skill definitions, workflow graphs, configuration schemas, documentation, and evaluation tests. All API keys, tokens, and private credentials are stripped automatically.
            </p>
            <button
              onClick={() => exportItem('workspace-bundle')}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white font-medium"
            >
              <Download className="w-4 h-4" />
              <span>Download Workspace Package (.ucs.json)</span>
            </button>
          </div>

          <div className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="flex items-center gap-2 font-semibold text-sm">
              <Upload className="w-4 h-4 text-emerald-500" />
              <span>Import Untrusted Package (Security Scanned)</span>
            </div>
            <textarea
              rows={7}
              value={importJson}
              onChange={(e) => {
                setImportJson(e.target.value);
                setImportScan(null);
              }}
              placeholder='Paste a "ucs.package/v1" JSON bundle here...'
              className="w-full p-3 font-mono text-[11px] rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08]"
            />
            {importScan && (
              <div className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] space-y-1 text-[11px]">
                <div>
                  Security Scan:{' '}
                  <strong
                    className={
                      importScan.status === 'Pass'
                        ? 'text-emerald-500'
                        : importScan.status === 'Review Required'
                          ? 'text-amber-500'
                          : 'text-rose-500'
                    }
                  >
                    {importScan.status}
                  </strong>
                </div>
                {importScan.findings.map((f, i) => (
                  <div key={i} className="text-slate-500">• {f}</div>
                ))}
              </div>
            )}
            <label className="flex items-center gap-2 text-[11px] text-slate-500">
              <input
                type="checkbox"
                checked={importApprove}
                onChange={(e) => setImportApprove(e.target.checked)}
              />
              <span>Approve declared sensitive permissions if flagged during scan.</span>
            </label>
            <div className="flex gap-2">
              <button
                onClick={() => scanImportPackage(true)}
                disabled={!importJson.trim()}
                className="flex-1 py-2 rounded border border-emerald-500/40 text-emerald-600 dark:text-emerald-400 font-medium disabled:opacity-50"
              >
                Dry-Run Security Scan
              </button>
              <button
                onClick={() => scanImportPackage(false)}
                disabled={!importJson.trim()}
                className="flex-1 py-2 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-50"
              >
                Validate & Import
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

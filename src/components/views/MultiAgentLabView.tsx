import React, { useCallback, useEffect, useState } from 'react';
import {
  addEdge,
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  Position,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import {
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  Layers,
  LayoutGrid,
  Network,
  Play,
  Plus,
  Save,
  Search,
  Send,
  Server,
  ShieldCheck,
  Sliders,
  Square,
  TestTube2,
  Wrench,
} from 'lucide-react';
import type {
  AgentRecord,
  Language,
  NavSection,
  UnslothMethod,
  WorkflowNodeData,
  WorkflowRecord,
} from '../../types';
import type { TrainingPreset } from './UnslothTrainingView';

interface WorkflowBlueprint {
  id: string;
  title: string;
  titleAr: string;
  category: 'training' | 'evaluation' | 'agent-training';
  domain: string;
  domainAr: string;
  recommendedModelId: string;
  method: UnslothMethod;
  learningRate: number;
  loraRank: number;
  maxSeqLength: number;
  vramEstimateGb: number;
  targetGpu: string;
  difficulty: 'Beginner' | 'Intermediate' | 'Advanced';
  description: string;
  descriptionAr: string;
  steps: string[];
}

interface LibraryCounts {
  all: number;
  training: number;
  evaluation: number;
  agentTraining: number;
}

const NODE_STYLE_MAP: Record<
  WorkflowNodeData['nodeType'],
  { icon: React.ElementType; ring: string; iconBg: string }
> = {
  agent: { icon: Bot, ring: 'border-emerald-500/60', iconBg: 'bg-emerald-500/15 text-emerald-400' },
  tool: { icon: Wrench, ring: 'border-sky-500/50', iconBg: 'bg-sky-500/15 text-sky-400' },
  mcp: { icon: Server, ring: 'border-rose-500/50', iconBg: 'bg-rose-500/15 text-rose-400' },
  knowledge: { icon: BookOpen, ring: 'border-blue-500/50', iconBg: 'bg-blue-500/15 text-blue-400' },
  condition: { icon: GitBranch, ring: 'border-amber-500/50', iconBg: 'bg-amber-500/15 text-amber-400' },
  approval: { icon: ShieldCheck, ring: 'border-amber-400/50', iconBg: 'bg-amber-400/15 text-amber-300' },
  end: { icon: Square, ring: 'border-emerald-400/50', iconBg: 'bg-emerald-400/15 text-emerald-300' },
  note: { icon: BookOpen, ring: 'border-slate-500/40', iconBg: 'bg-slate-500/15 text-slate-300' },
};

function StudioNode({ data, selected }: NodeProps<Node<WorkflowNodeData>>) {
  const cfg = NODE_STYLE_MAP[data.nodeType] || NODE_STYLE_MAP.agent;
  const Icon = cfg.icon;
  return (
    <div
      className={`min-w-[180px] px-3.5 py-2.5 rounded-xl bg-[#131720] border ${
        selected ? 'border-emerald-400 ring-2 ring-emerald-500/30' : cfg.ring
      } text-slate-100 shadow-lg`}
    >
      <Handle type="target" position={Position.Top} className="!w-2 !h-2 !bg-slate-400" />
      <div className="flex items-center gap-2.5">
        <div className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${cfg.iconBg}`}>
          <Icon className="w-3.5 h-3.5" />
        </div>
        <div className="min-w-0">
          <div className="text-xs font-semibold truncate">{data.label}</div>
          {data.subtitle && (
            <div className="text-[10px] text-slate-400 truncate">{data.subtitle}</div>
          )}
        </div>
      </div>
      <Handle type="source" position={Position.Bottom} className="!w-2 !h-2 !bg-emerald-400" />
    </div>
  );
}

const nodeTypes = { studioNode: StudioNode };

interface TreeAgent {
  id: string;
  title: string;
  role: string;
  domain: 'coord' | 'arch' | 'data' | 'train' | 'eval';
  state: 'Ready' | 'Waiting' | 'Approval Required';
  workspace: string;
  description: string;
  children?: TreeAgent[];
  accentBorder: string;
  iconBg: string;
  icon: React.ElementType;
}

const DEFAULT_AGENT_TREE: TreeAgent = {
  id: 'coord-pm',
  title: 'Orchestrator Agent',
  role: 'Coordinator',
  domain: 'coord',
  state: 'Ready',
  workspace: 'main',
  description: 'Coordinates model discovery, dataset validation, Unsloth training jobs, and evaluation gates.',
  accentBorder: 'border-indigo-500/50',
  iconBg: 'bg-indigo-500/15 text-indigo-400',
  icon: Bot,
  children: [
    {
      id: 'domain-arch',
      title: 'Model & Arch Agent',
      role: 'Model Discovery',
      domain: 'arch',
      state: 'Ready',
      workspace: 'branch/models',
      description: 'Selects Hugging Face base models and checks VRAM fit before QLoRA.',
      accentBorder: 'border-sky-500/50',
      iconBg: 'bg-sky-500/15 text-sky-400',
      icon: Layers,
      children: [
        {
          id: 'sub-hf',
          title: 'HF Hub Scanner',
          role: 'Catalog Sync',
          domain: 'arch',
          state: 'Ready',
          workspace: 'branch/hf-sync',
          description: 'Queries live Hugging Face Hub repositories and license tags.',
          accentBorder: 'border-sky-500/40',
          iconBg: 'bg-sky-500/15 text-sky-400',
          icon: Server,
        },
      ],
    },
    {
      id: 'domain-data',
      title: 'Dataset & RAG Agent',
      role: 'Data Engine',
      domain: 'data',
      state: 'Ready',
      workspace: 'branch/datasets',
      description: 'Validates JSONL schema, deduplicates samples, and builds SFT/DPO datasets.',
      accentBorder: 'border-emerald-500/50',
      iconBg: 'bg-emerald-500/15 text-emerald-400',
      icon: Database,
      children: [
        {
          id: 'sub-clean',
          title: 'JSONL Validator',
          role: 'Schema Check',
          domain: 'data',
          state: 'Ready',
          workspace: 'branch/validate',
          description: 'Detects malformed rows, duplicates, and missing instruction fields.',
          accentBorder: 'border-emerald-500/40',
          iconBg: 'bg-emerald-500/15 text-emerald-400',
          icon: Wrench,
        },
      ],
    },
    {
      id: 'domain-train',
      title: 'Unsloth Trainer Agent',
      role: 'QLoRA Engine',
      domain: 'train',
      state: 'Waiting',
      workspace: 'branch/qlora',
      description: 'Generates Colab/Kaggle notebooks and awaits verified artifact imports.',
      accentBorder: 'border-violet-500/50',
      iconBg: 'bg-violet-500/15 text-violet-400',
      icon: Cpu,
      children: [
        {
          id: 'sub-nb',
          title: 'Notebook Builder',
          role: 'nbformat 4.5',
          domain: 'train',
          state: 'Ready',
          workspace: 'branch/notebooks',
          description: 'Produces AST-verified .ipynb files exporting artifact_manifest.json.',
          accentBorder: 'border-violet-500/40',
          iconBg: 'bg-violet-500/15 text-violet-400',
          icon: BookOpen,
        },
      ],
    },
    {
      id: 'domain-eval',
      title: 'QA & Eval Agent',
      role: 'Quality Gate',
      domain: 'eval',
      state: 'Approval Required',
      workspace: 'branch/eval',
      description: 'Runs artifact verification, inference tests, and comparative loss reports.',
      accentBorder: 'border-rose-500/50',
      iconBg: 'bg-rose-500/15 text-rose-400',
      icon: TestTube2,
      children: [
        {
          id: 'sub-gate',
          title: 'Artifact Gate',
          role: 'SHA-256 Check',
          domain: 'eval',
          state: 'Approval Required',
          workspace: 'branch/checksum',
          description: 'Blocks COMPLETED transition until verified model metadata is imported.',
          accentBorder: 'border-rose-500/40',
          iconBg: 'bg-rose-500/15 text-rose-400',
          icon: ShieldCheck,
        },
      ],
    },
  ],
};

interface MultiAgentLabViewProps {
  projectId?: string;
  lang?: Language;
  workflows: WorkflowRecord[];
  agents?: AgentRecord[];
  onRefresh: () => void;
  onLaunchTrainingPreset?: (preset: TrainingPreset) => void;
  onNavigate?: (nav: NavSection) => void;
}

const PALETTE: { type: WorkflowNodeData['nodeType']; label: string; subtitle: string }[] = [
  { type: 'agent', label: 'Agent', subtitle: 'Fine-tuned or prompt' },
  { type: 'mcp', label: 'MCP Server', subtitle: 'External tool server' },
  { type: 'tool', label: 'Function Tool', subtitle: 'Deterministic action' },
  { type: 'knowledge', label: 'Knowledge Base', subtitle: 'RAG vector source' },
  { type: 'condition', label: 'Condition', subtitle: 'Branch logic' },
  { type: 'approval', label: 'User Approval', subtitle: 'Human-in-the-loop' },
  { type: 'end', label: 'End Output', subtitle: 'Final result' },
];

const CATEGORY_META: Record<WorkflowBlueprint['category'], { label: string; labelAr: string; accent: string }> = {
  training: { label: 'Training Workflow', labelAr: 'مسار تدريب', accent: 'text-emerald-600 dark:text-emerald-400' },
  evaluation: { label: 'Testing & Practice', labelAr: 'اختبار وتدرب', accent: 'text-sky-600 dark:text-sky-400' },
  'agent-training': { label: 'HF Agent Training', labelAr: 'تدريب وكيل HF', accent: 'text-amber-600 dark:text-amber-400' },
};

export const MultiAgentLabView: React.FC<MultiAgentLabViewProps> = ({
  projectId,
  lang = 'en',
  workflows,
  agents = [],
  onRefresh,
  onLaunchTrainingPreset,
  onNavigate,
}) => {
  const [activeWfId, setActiveWfId] = useState(workflows[0]?.id || '');
  const wf = workflows.find((w) => w.id === activeWfId) || workflows[0];

  const [viewMode, setViewMode] = useState<'library' | 'tree' | 'canvas'>('library');
  const [selectedTreeAgent, setSelectedTreeAgent] = useState<TreeAgent>(DEFAULT_AGENT_TREE);
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [promptMap, setPromptMap] = useState<Record<string, string>>({});
  const [chatHistory, setChatHistory] = useState<
    Record<string, { role: 'user' | 'agent'; text: string }[]>
  >({});
  const [busyAgentId, setBusyAgentId] = useState<string | null>(null);

  // Workflow Library state
  const [libCategory, setLibCategory] = useState<'All' | 'training' | 'evaluation' | 'agent-training'>('All');
  const [libDomain, setLibDomain] = useState('All');
  const [libQuery, setLibQuery] = useState('');
  const [libCounts, setLibCounts] = useState<LibraryCounts>({ all: 0, training: 0, evaluation: 0, agentTraining: 0 });
  const [libDomains, setLibDomains] = useState<string[]>([]);
  const [blueprints, setBlueprints] = useState<WorkflowBlueprint[]>([]);
  const [libLoading, setLibLoading] = useState(false);
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [libNotice, setLibNotice] = useState<string | null>(null);

  const [nodes, setNodes, onNodesChange] = useNodesState<Node<WorkflowNodeData>>(
    (wf?.nodes || []) as Node<WorkflowNodeData>[]
  );
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(
    (wf?.edges || []).map((e) => ({
      ...e,
      style: { stroke: '#64748b', strokeDasharray: '5 4', strokeWidth: 1.5 },
    }))
  );
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [traceLogs, setTraceLogs] = useState(wf?.executionLogs || []);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!wf) return;
    setNodes((wf.nodes || []) as Node<WorkflowNodeData>[]);
    setEdges(
      (wf.edges || []).map((e) => ({
        ...e,
        style: { stroke: '#64748b', strokeDasharray: '5 4', strokeWidth: 1.5 },
      }))
    );
    setTraceLogs(wf.executionLogs || []);
    setSelectedNodeId(null);
  }, [wf?.id, setNodes, setEdges]);

  useEffect(() => {
    let cancelled = false;
    setLibLoading(true);
    const params = new URLSearchParams({
      category: libCategory,
      domain: libDomain,
      q: libQuery,
    });
    fetch(`/api/workflows/library?${params.toString()}`)
      .then((r) => r.json())
      .then((d) => {
        if (cancelled) return;
        setBlueprints(d.workflows || []);
        if (d.counts) setLibCounts(d.counts);
        if (Array.isArray(d.domains)) setLibDomains(d.domains);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLibLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [libCategory, libDomain, libQuery]);

  async function installAndOpenBlueprint(bp: WorkflowBlueprint) {
    setInstallingId(bp.id);
    setLibNotice(null);
    try {
      const res = await fetch('/api/workflows/install-template', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ templateId: bp.id, projectId }),
      });
      const data = await res.json();
      if (!res.ok) {
        setLibNotice(data.error || 'Failed to install workflow.');
        return;
      }
      const installed = data.workflow as WorkflowRecord;
      setNodes((installed.nodes || []) as Node<WorkflowNodeData>[]);
      setEdges(
        (installed.edges || []).map((e) => ({
          ...e,
          style: { stroke: '#64748b', strokeDasharray: '5 4', strokeWidth: 1.5 },
        }))
      );
      setTraceLogs(installed.executionLogs || []);
      setActiveWfId(installed.id);
      setViewMode('canvas');
      onRefresh();
    } finally {
      setInstallingId(null);
    }
  }

  const onConnect = useCallback(
    (connection: Connection) =>
      setEdges((eds) =>
        addEdge(
          {
            ...connection,
            animated: true,
            style: { stroke: '#10b981', strokeDasharray: '5 4', strokeWidth: 1.5 },
          },
          eds
        )
      ),
    [setEdges]
  );

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) || null;

  function addNode(type: WorkflowNodeData['nodeType'], label: string, subtitle: string) {
    const id = `node-${Date.now().toString(36)}`;
    const newNode: Node<WorkflowNodeData> = {
      id,
      type: 'studioNode',
      position: { x: 200 + (nodes.length % 3) * 140, y: 120 + (nodes.length % 4) * 90 },
      data: { label, nodeType: type, subtitle, instructions: '' },
    };
    setNodes((prev) => [...prev, newNode]);
    setSelectedNodeId(id);
  }

  function updateSelectedData(patch: Partial<WorkflowNodeData>) {
    if (!selectedNodeId) return;
    setNodes((prev) =>
      prev.map((n) => (n.id === selectedNodeId ? { ...n, data: { ...n.data, ...patch } } : n))
    );
  }

  async function saveWorkflow() {
    if (!wf) return;
    const res = await fetch(`/api/workflows/${wf.id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        nodes,
        edges: edges.map((e) => ({
          id: e.id,
          source: e.source,
          target: e.target,
          label: typeof e.label === 'string' ? e.label : undefined,
          animated: e.animated,
        })),
        executionLogs: traceLogs,
      }),
    });
    if (res.ok) {
      setSaveNotice('Workflow saved.');
      setTimeout(() => setSaveNotice(null), 1800);
      onRefresh();
    } else {
      const errData = await res.json().catch(() => ({}));
      setSaveNotice(errData.error || 'Invalid workflow graph.');
    }
  }

  function runTracePreview() {
    const ts = new Date().toLocaleTimeString();
    const ordered = nodes.map((n) => ({
      timestamp: ts,
      node: n.data.label,
      status: n.data.nodeType === 'approval' ? 'Approval Required' : 'Traced',
      detail: n.data.instructions || n.data.expression || n.data.subtitle || 'Connected in DAG',
    }));
    setTraceLogs(ordered);
  }

  async function dispatchPrompt(agent: TreeAgent) {
    const text = (promptMap[agent.id] || '').trim();
    if (!text) return;
    setBusyAgentId(agent.id);
    setSelectedTreeAgent(agent);
    setPromptMap((p) => ({ ...p, [agent.id]: '' }));
    setChatHistory((prev) => ({
      ...prev,
      [agent.id]: [...(prev[agent.id] || []), { role: 'user', text }],
    }));

    try {
      const targetRealAgent = agents[0];
      const endpoint = targetRealAgent ? `/api/v1/agents/${targetRealAgent.id}/run` : '/api/assistant/chat';
      const body = targetRealAgent
        ? {
            input: `[${agent.title} · ${agent.role}] ${text}`,
            mode: 'rag-tool',
            includeAllWorkspaceKnowledge: true,
          }
        : { message: text, systemPrompt: `${agent.title} (${agent.role}): ${agent.description}` };
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      const reply = res.ok
        ? data.output || data.reply || 'No output returned.'
        : data.error || 'Agent provider not configured.';
      setChatHistory((prev) => ({
        ...prev,
        [agent.id]: [...(prev[agent.id] || []), { role: 'agent', text: reply }],
      }));
    } catch {
      setChatHistory((prev) => ({
        ...prev,
        [agent.id]: [
          ...(prev[agent.id] || []),
          { role: 'agent', text: 'Unable to reach agent execution endpoint.' },
        ],
      }));
    } finally {
      setBusyAgentId(null);
    }
  }

  const allTreeAgents: TreeAgent[] = [
    DEFAULT_AGENT_TREE,
    ...(DEFAULT_AGENT_TREE.children || []),
    ...(DEFAULT_AGENT_TREE.children || []).flatMap((c) => c.children || []),
  ];

  const renderTreeCard = (agent: TreeAgent, compact = false) => {
    const Icon = agent.icon;
    const isSelected = selectedTreeAgent.id === agent.id;
    const isCollapsed = Boolean(collapsed[agent.id]);
    return (
      <div
        key={agent.id}
        onClick={() => setSelectedTreeAgent(agent)}
        className={`rounded-xl bg-white dark:bg-[#111726] border ${
          isSelected ? 'border-emerald-400 ring-1 ring-emerald-500/30' : agent.accentBorder
        } p-3 cursor-pointer transition-colors space-y-2.5`}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 ${agent.iconBg}`}>
              <Icon className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="text-xs font-semibold text-slate-900 dark:text-white truncate">
                {agent.title}
              </div>
              <div className="text-[10px] font-mono text-slate-500">
                {agent.role} · {agent.state}
              </div>
            </div>
          </div>
          {agent.children && agent.children.length > 0 && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setCollapsed((prev) => ({ ...prev, [agent.id]: !prev[agent.id] }));
              }}
              className="p-1 text-slate-400 hover:text-slate-200"
              aria-label="Toggle branch"
            >
              {isCollapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
            </button>
          )}
        </div>
        <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-snug">
          {agent.description}
        </p>
        <div className="text-[10px] font-mono text-slate-500">
          scope: {agent.workspace}
        </div>
        {!compact && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              dispatchPrompt(agent);
            }}
            onClick={(e) => e.stopPropagation()}
            className="flex gap-1.5"
          >
            <input
              value={promptMap[agent.id] || ''}
              onChange={(e) => setPromptMap((p) => ({ ...p, [agent.id]: e.target.value }))}
              placeholder="Send prompt to agent..."
              className="flex-1 min-w-0 px-2.5 py-1.5 text-[11px] rounded bg-slate-50 dark:bg-[#0b101b] border border-slate-200 dark:border-white/[0.1] text-slate-900 dark:text-slate-100"
            />
            <button
              type="submit"
              disabled={busyAgentId === agent.id}
              className="px-2 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50"
              aria-label="Send prompt"
            >
              <Send className="w-3 h-3" />
            </button>
          </form>
        )}
      </div>
    );
  };

  return (
    <div className="max-w-[1440px] mx-auto space-y-4">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            {viewMode === 'library'
              ? lang === 'ar'
                ? 'مكتبة مسارات العمل (Workflows)'
                : 'Workflow Library & Multi-Agent Studio'
              : wf?.name || 'Multi-Agent Workspace'}
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {lang === 'ar'
              ? `${libCounts.all || 42} مسار عمل جاهز في كل المجالات: التدريب، اختبار النماذج المعدّلة، وتدريب وكلاء Hugging Face.`
              : `${libCounts.all || 42} domain workflows covering fine-tuning, model testing/evaluation, and Hugging Face agent training.`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-slate-200 dark:border-white/[0.1] overflow-hidden text-xs">
            <button
              onClick={() => setViewMode('library')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 font-medium ${
                viewMode === 'library'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300'
              }`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
              <span>{lang === 'ar' ? `المكتبة (${libCounts.all || 42})` : `Workflow Library (${libCounts.all || 42})`}</span>
            </button>
            <button
              onClick={() => setViewMode('tree')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 font-medium ${
                viewMode === 'tree'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300'
              }`}
            >
              <Network className="w-3.5 h-3.5" />
              <span>{lang === 'ar' ? 'شجرة الوكلاء' : 'Agent Tree'}</span>
            </button>
            <button
              onClick={() => setViewMode('canvas')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 font-medium ${
                viewMode === 'canvas'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300'
              }`}
            >
              <GitBranch className="w-3.5 h-3.5" />
              <span>{lang === 'ar' ? 'المخطط التفاعلي' : 'Graph Canvas'}</span>
            </button>
          </div>

          {viewMode === 'canvas' && (
            <>
              {workflows.length > 1 && (
                <select
                  value={wf?.id || ''}
                  onChange={(e) => setActiveWfId(e.target.value)}
                  className="px-2.5 py-1.5 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.12] max-w-[220px]"
                >
                  {workflows.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.name}
                    </option>
                  ))}
                </select>
              )}
              {saveNotice && <span className="text-xs text-emerald-500">{saveNotice}</span>}
              <button
                onClick={runTracePreview}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06]"
              >
                <Play className="w-3.5 h-3.5 text-emerald-500" />
                <span>Run Trace</span>
              </button>
              <button
                onClick={saveWorkflow}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                <Save className="w-3.5 h-3.5" />
                <span>Save Workflow</span>
              </button>
            </>
          )}
        </div>
      </div>

      {viewMode === 'library' ? (
        <div className="space-y-4">
          {/* Category tabs + Search */}
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ['All', lang === 'ar' ? `الكل (${libCounts.all})` : `All (${libCounts.all})`],
                  ['training', lang === 'ar' ? `للتدريب (${libCounts.training})` : `Training (${libCounts.training})`],
                  ['evaluation', lang === 'ar' ? `اختبار وتدرب (${libCounts.evaluation})` : `Testing & Practice (${libCounts.evaluation})`],
                  ['agent-training', lang === 'ar' ? `تدريب وكلاء HF (${libCounts.agentTraining})` : `HF Agent Training (${libCounts.agentTraining})`],
                ] as const
              ).map(([cat, label]) => (
                <button
                  key={cat}
                  onClick={() => setLibCategory(cat)}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
                    libCategory === cat
                      ? 'bg-slate-900 text-white border-slate-900 dark:bg-emerald-600 dark:border-emerald-500'
                      : 'bg-white dark:bg-[#12151d] text-slate-600 dark:text-slate-300 border-slate-200 dark:border-white/[0.08] hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="relative w-full lg:w-80">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                value={libQuery}
                onChange={(e) => setLibQuery(e.target.value)}
                placeholder={lang === 'ar' ? 'ابحث بالمجال أو النموذج أو الطريقة...' : 'Search domain, model, or method...'}
                className="w-full pl-8 pr-3 py-1.5 text-xs rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] focus:outline-none focus:border-emerald-500"
              />
            </div>
          </div>

          {/* Domain filter strip */}
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
            {['All', ...libDomains].map((dom) => (
              <button
                key={dom}
                onClick={() => setLibDomain(dom)}
                className={`px-2.5 py-1 rounded text-[11px] font-medium whitespace-nowrap border transition-colors ${
                  libDomain === dom
                    ? 'bg-emerald-600/15 border-emerald-500/40 text-emerald-600 dark:text-emerald-300'
                    : 'bg-white dark:bg-[#12151d] text-slate-500 dark:text-slate-400 border-slate-200 dark:border-white/[0.08]'
                }`}
              >
                {dom}
              </button>
            ))}
          </div>

          {libNotice && (
            <div className="p-3 rounded-md bg-rose-500/10 border border-rose-500/20 text-xs text-rose-500">
              {libNotice}
            </div>
          )}

          {libLoading ? (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {[1, 2, 3, 4, 5, 6].map((n) => (
                <div
                  key={n}
                  className="h-52 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] animate-pulse"
                />
              ))}
            </div>
          ) : blueprints.length === 0 ? (
            <div className="p-10 text-center rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] text-xs text-slate-500">
              {lang === 'ar' ? 'لا توجد مسارات عمل مطابقة للفلتر.' : 'No workflows matched your filter.'}
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {blueprints.map((bp) => {
                const cat = CATEGORY_META[bp.category];
                const isInstalled = workflows.some((w) => w.id === bp.id);
                return (
                  <div
                    key={bp.id}
                    className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col justify-between gap-3 hover:border-emerald-500/40 transition-colors"
                  >
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2 text-[11px] font-medium">
                        <span className={cat.accent}>
                          {lang === 'ar' ? cat.labelAr : cat.label}
                        </span>
                        <span className="text-slate-500 font-mono">
                          {lang === 'ar' ? bp.domainAr : bp.domain} · {bp.difficulty}
                        </span>
                      </div>

                      <h3 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100 leading-snug">
                        {lang === 'ar' ? bp.titleAr : bp.title}
                      </h3>
                      <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed line-clamp-2">
                        {lang === 'ar' ? bp.descriptionAr : bp.description}
                      </p>

                      <div className="pt-2 border-t border-slate-200 dark:border-white/[0.06] space-y-1 text-[11px] font-mono tabular-nums">
                        <div className="flex justify-between gap-2">
                          <span className="text-slate-500">HF Model</span>
                          <span className="text-slate-800 dark:text-slate-200 truncate max-w-[200px]">
                            {bp.recommendedModelId.split('/').pop()}
                          </span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-slate-500">Method / VRAM</span>
                          <span className="text-emerald-600 dark:text-emerald-400">
                            {bp.method} · ~{bp.vramEstimateGb} GB
                          </span>
                        </div>
                      </div>

                      <ol className="text-[11px] text-slate-500 dark:text-slate-400 space-y-0.5 pt-1">
                        {bp.steps.slice(0, 4).map((s, idx) => (
                          <li key={idx} className="truncate">
                            {idx + 1}. {s}
                          </li>
                        ))}
                      </ol>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-200 dark:border-white/[0.06]">
                      <button
                        disabled={installingId === bp.id}
                        onClick={() => installAndOpenBlueprint(bp)}
                        className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50"
                      >
                        <GitBranch className="w-3.5 h-3.5" />
                        <span>
                          {installingId === bp.id
                            ? '...'
                            : isInstalled
                              ? lang === 'ar'
                                ? 'فتح المخطط'
                                : 'Open DAG'
                              : lang === 'ar'
                                ? 'تثبيت وفتح'
                                : 'Open in Canvas'}
                        </span>
                      </button>

                      {bp.category === 'evaluation' && onNavigate ? (
                        <button
                          onClick={() => onNavigate('evaluation')}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs hover:border-sky-500/50"
                        >
                          <FlaskConical className="w-3.5 h-3.5 text-sky-500" />
                          <span>{lang === 'ar' ? 'اختبار' : 'Eval Lab'}</span>
                        </button>
                      ) : (
                        onLaunchTrainingPreset && (
                          <button
                            onClick={() =>
                              onLaunchTrainingPreset({
                                title: bp.title,
                                baseModelId: bp.recommendedModelId,
                                method: bp.method,
                                lr: bp.learningRate,
                                rank: bp.loraRank,
                                seq: bp.maxSeqLength,
                              })
                            }
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs hover:border-emerald-500/50"
                          >
                            <Sliders className="w-3.5 h-3.5 text-emerald-500" />
                            <span>{lang === 'ar' ? 'تدريب' : 'Train'}</span>
                          </button>
                        )
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : viewMode === 'tree' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Hierarchical Tree Panel */}
          <div className="lg:col-span-8 space-y-4">
            {/* Root Orchestrator */}
            <div className="max-w-md mx-auto">{renderTreeCard(DEFAULT_AGENT_TREE)}</div>

            {/* Connector line */}
            {!collapsed[DEFAULT_AGENT_TREE.id] && (
              <>
                <div className="hidden md:block h-5 border-b border-x border-slate-300 dark:border-white/[0.12] w-3/4 mx-auto rounded-b" />

                {/* 4 Domain Branches */}
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
                  {(DEFAULT_AGENT_TREE.children || []).map((branch) => (
                    <div key={branch.id} className="space-y-3">
                      {renderTreeCard(branch)}
                      {!collapsed[branch.id] &&
                        (branch.children || []).map((sub) => (
                          <div key={sub.id} className="pl-3 border-l border-slate-300 dark:border-white/[0.12]">
                            {renderTreeCard(sub, true)}
                          </div>
                        ))}
                    </div>
                  ))}
                </div>
              </>
            )}

            {/* Dependencies & Flow SVG Diagram */}
            <section className="p-4 rounded-xl bg-white dark:bg-[#111726] border border-slate-200 dark:border-white/[0.08] space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-display font-semibold text-slate-900 dark:text-white">
                  Dependencies &amp; Flow
                </span>
                <span className="text-[11px] font-mono text-slate-500">
                  {allTreeAgents.length} agents registered · real execution via /api/v1/agents/:id/run
                </span>
              </div>
              <div className="overflow-x-auto">
                <svg viewBox="0 0 760 110" className="w-full min-w-[560px] h-auto">
                  <defs>
                    <marker id="flowArrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                      <path d="M0,0 L7,3.5 L0,7 z" fill="#10b981" />
                    </marker>
                  </defs>
                  {[
                    { x: 10, label: 'Orchestrator', stroke: '#6366f1' },
                    { x: 160, label: 'Model Hub', stroke: '#0ea5e9' },
                    { x: 310, label: 'Dataset Check', stroke: '#10b981' },
                    { x: 460, label: 'Unsloth NB', stroke: '#8b5cf6' },
                    { x: 610, label: 'Artifact Gate', stroke: '#f43f5e' },
                  ].map((n, i) => (
                    <g key={n.label}>
                      <rect
                        x={n.x}
                        y={32}
                        width={130}
                        height={44}
                        rx={8}
                        fill="#0b101b"
                        stroke={n.stroke}
                        strokeWidth={1.3}
                      />
                      <text
                        x={n.x + 65}
                        y={58}
                        textAnchor="middle"
                        fill="#e2e8f0"
                        fontSize="11"
                        fontWeight="600"
                      >
                        {n.label}
                      </text>
                      {i < 4 && (
                        <line
                          x1={n.x + 130}
                          y1={54}
                          x2={n.x + 148}
                          y2={54}
                          stroke="#10b981"
                          strokeWidth="1.4"
                          markerEnd="url(#flowArrow)"
                        />
                      )}
                    </g>
                  ))}
                </svg>
              </div>
            </section>
          </div>

          {/* Right Agent Inspector & Live Chat */}
          <aside className="lg:col-span-4 rounded-xl bg-white dark:bg-[#111726] border border-slate-200 dark:border-white/[0.08] flex flex-col max-h-[680px]">
            <div className="p-4 border-b border-slate-200 dark:border-white/[0.08]">
              <div className="flex items-center gap-2.5">
                <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${selectedTreeAgent.iconBg}`}>
                  <selectedTreeAgent.icon className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <h3 className="text-sm font-display font-semibold text-slate-900 dark:text-white truncate">
                    {selectedTreeAgent.title}
                  </h3>
                  <div className="text-[11px] font-mono text-slate-500">
                    {selectedTreeAgent.role} · {selectedTreeAgent.state}
                  </div>
                </div>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-2">
                {selectedTreeAgent.description}
              </p>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-2.5 text-xs">
              {(chatHistory[selectedTreeAgent.id] || []).length === 0 ? (
                <div className="text-slate-500 text-center py-8">
                  Send a prompt to this agent node to test its role using your configured server provider.
                </div>
              ) : (
                (chatHistory[selectedTreeAgent.id] || []).map((msg, idx) => (
                  <div
                    key={idx}
                    className={`p-2.5 rounded-lg whitespace-pre-wrap ${
                      msg.role === 'user'
                        ? 'bg-emerald-600/15 text-slate-900 dark:text-slate-100 ml-6'
                        : 'bg-slate-100 dark:bg-[#0b101b] text-slate-700 dark:text-slate-300 mr-4'
                    }`}
                  >
                    {msg.text}
                  </div>
                ))
              )}
              {busyAgentId === selectedTreeAgent.id && (
                <div className="text-[11px] text-slate-400">Running agent request...</div>
              )}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                dispatchPrompt(selectedTreeAgent);
              }}
              className="p-3 border-t border-slate-200 dark:border-white/[0.08] flex gap-2"
            >
              <input
                value={promptMap[selectedTreeAgent.id] || ''}
                onChange={(e) =>
                  setPromptMap((p) => ({ ...p, [selectedTreeAgent.id]: e.target.value }))
                }
                placeholder={`Ask ${selectedTreeAgent.title}...`}
                className="flex-1 px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#0b101b] border border-slate-200 dark:border-white/[0.1]"
              />
              <button
                type="submit"
                disabled={busyAgentId === selectedTreeAgent.id}
                className="px-3 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" />
              </button>
            </form>
          </aside>
        </div>
      ) : (
        /* Interactive React Flow Graph Canvas */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 h-[620px]">
          <aside className="lg:col-span-2 p-3 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-y-auto space-y-2">
            <div className="text-[11px] font-semibold text-slate-500 mb-2">Add Node</div>
            {PALETTE.map((item) => {
              const cfg = NODE_STYLE_MAP[item.type];
              const Icon = cfg.icon;
              return (
                <button
                  key={item.type}
                  onClick={() => addNode(item.type, item.label, item.subtitle)}
                  className="w-full flex items-center gap-2 p-2 rounded-md text-left bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] hover:border-emerald-500/40 transition-colors"
                >
                  <Icon className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-medium truncate">{item.label}</div>
                  </div>
                  <Plus className="w-3 h-3 text-slate-400 shrink-0" />
                </button>
              );
            })}
          </aside>

          <div className="lg:col-span-7 rounded-lg overflow-hidden border border-slate-200 dark:border-white/[0.08] bg-[#0b0d12]">
            <ReactFlow
              nodes={nodes}
              edges={edges}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onConnect={onConnect}
              onNodeClick={(_e, node) => setSelectedNodeId(node.id)}
              nodeTypes={nodeTypes}
              fitView
            >
              <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#283044" />
              <Controls />
            </ReactFlow>
          </div>

          <aside className="lg:col-span-3 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-y-auto flex flex-col gap-4">
            <div>
              <h3 className="text-xs font-semibold mb-3">Properties Inspector</h3>
              {!selectedNode ? (
                <div className="text-xs text-slate-500 py-6 text-center">
                  Select any node on the canvas to edit its name, model, or instructions.
                </div>
              ) : (
                <div className="space-y-3 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1">Node Name</label>
                    <input
                      value={selectedNode.data.label}
                      onChange={(e) => updateSelectedData({ label: e.target.value })}
                      className="w-full px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Subtitle / Role</label>
                    <input
                      value={selectedNode.data.subtitle || ''}
                      onChange={(e) => updateSelectedData({ subtitle: e.target.value })}
                      className="w-full px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Instructions / Rule</label>
                    <textarea
                      rows={4}
                      value={selectedNode.data.instructions || selectedNode.data.expression || ''}
                      onChange={(e) => updateSelectedData({ instructions: e.target.value })}
                      className="w-full p-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                    />
                  </div>
                  <button
                    onClick={() => {
                      setNodes((prev) => prev.filter((n) => n.id !== selectedNode.id));
                      setEdges((prev) =>
                        prev.filter((e) => e.source !== selectedNode.id && e.target !== selectedNode.id)
                      );
                      setSelectedNodeId(null);
                    }}
                    className="w-full py-1.5 rounded border border-rose-500/30 text-rose-500 hover:bg-rose-500/10"
                  >
                    Delete Node
                  </button>
                </div>
              )}
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-white/[0.08]">
              <h4 className="text-xs font-semibold mb-2">Execution Trace</h4>
              <div className="space-y-2 text-[11px]">
                {traceLogs.map((l, i) => (
                  <div key={i} className="p-2 rounded bg-slate-50 dark:bg-[#171b24]">
                    <div className="flex justify-between font-mono text-slate-700 dark:text-slate-200">
                      <span>{l.node}</span>
                      <span className="text-emerald-500">{l.status}</span>
                    </div>
                    <div className="text-slate-500 mt-0.5">{l.detail}</div>
                  </div>
                ))}
              </div>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
};

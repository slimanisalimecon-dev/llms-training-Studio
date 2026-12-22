import React, { useEffect, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { downloadTextFile } from '../../lib/download';

interface OpenApiSpec {
  openapi: string;
  info: { title: string; version: string; description: string };
  paths: Record<string, Record<string, { summary?: string; tags?: string[] }>>;
}

interface GateItem {
  area: string;
  status: string;
  detail: string;
}

type SnippetLang = 'curl' | 'rust' | 'python';

function buildSnippet(lang: SnippetLang, method: string, path: string): string {
  const m = method.toUpperCase();
  const base = 'https://your-studio-host';
  if (lang === 'curl') {
    return `curl -X ${m} "${base}${path}" \\\n  -H "Content-Type: application/json"`;
  }
  if (lang === 'python') {
    return `import requests\n\nresp = requests.${method.toLowerCase()}("${base}${path}")\nprint(resp.status_code, resp.json())`;
  }
  return `// Rust (reqwest + tokio)\nlet client = reqwest::Client::new();\nlet res = client.${method.toLowerCase()}("${base}${path}")\n    .send().await?;\nprintln!("{}", res.text().await?);`;
}

interface McpManifest {
  server: { name: string; title: string; version: string; author: string; slogan: string };
  transports: { http: { url: string } };
  toolsCount: number;
  resourcesCount: number;
  promptsCount: number;
  tools: Array<{ name: string; description: string }>;
  clientConfigs: Record<string, unknown>;
}

export const DeveloperApiView: React.FC = () => {
  const [spec, setSpec] = useState<OpenApiSpec | null>(null);
  const [gates, setGates] = useState<GateItem[]>([]);
  const [mcpManifest, setMcpManifest] = useState<McpManifest | null>(null);
  const [mcpPlatform, setMcpPlatform] = useState<'claudeDesktop' | 'cursor' | 'vscode' | 'windsurf' | 'zed' | 'cline' | 'http'>('claudeDesktop');
  const [snippetLang, setSnippetLang] = useState<SnippetLang>('curl');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/openapi.json')
      .then((r) => r.json())
      .then((d) => setSpec(d as OpenApiSpec))
      .catch(() => {});
    fetch('/api/release-readiness')
      .then((r) => r.json())
      .then((d) => setGates((d as { gates: GateItem[] }).gates || []))
      .catch(() => {});
    fetch('/api/mcp/manifest')
      .then((r) => r.json())
      .then((d) => setMcpManifest(d as McpManifest))
      .catch(() => {});
  }, []);

  const endpoints = spec
    ? Object.entries(spec.paths).flatMap(([p, methods]) =>
        Object.entries(methods).map(([m, meta]) => ({
          path: p,
          method: m.toUpperCase(),
          summary: meta.summary || '',
          tag: meta.tags?.[0] || 'Core',
        }))
      )
    : [];

  function copyText(key: string, text: string) {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1500);
  }

  return (
    <div className="max-w-[1440px] mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Developer API & System Architecture
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            OpenAPI {spec?.openapi || '3.1'} contract, client snippets, architecture diagrams, and honest release readiness report.
          </p>
        </div>
        <button
          disabled={!spec}
          onClick={() =>
            spec &&
            downloadTextFile('openapi.json', JSON.stringify(spec, null, 2), 'application/json')
          }
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-50 self-start sm:self-auto"
        >
          <Download className="w-3.5 h-3.5" />
          <span>Download openapi.json</span>
        </button>
      </div>

      {/* System Architecture SVG Diagram */}
      <section className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
        <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
          System Architecture & Free-First Workflow
        </h2>
        <div className="overflow-x-auto">
          <svg viewBox="0 0 920 190" className="w-full min-w-[680px] h-auto">
            <defs>
              <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" fill="#10b981" />
              </marker>
            </defs>
            {/* Row 1: Architecture */}
            {[
              { x: 10, y: 20, w: 155, title: 'React 19 Studio', sub: 'Bilingual · Dark/Light' },
              { x: 200, y: 20, w: 165, title: 'Control Plane API', sub: 'Express / Rust Axum BP' },
              { x: 400, y: 20, w: 155, title: 'State & Vault', sub: 'JSON DB / PG Blueprint' },
              { x: 590, y: 20, w: 150, title: 'Notebook Engine', sub: 'Unsloth .ipynb / .py' },
              { x: 775, y: 20, w: 135, title: 'External GPU', sub: 'Colab · Kaggle Free' },
            ].map((b, i) => (
              <g key={b.title}>
                <rect
                  x={b.x}
                  y={b.y}
                  width={b.w}
                  height={56}
                  rx={8}
                  fill="#171b24"
                  stroke="rgba(16,185,129,0.45)"
                />
                <text
                  x={b.x + b.w / 2}
                  y={b.y + 24}
                  textAnchor="middle"
                  fill="#f1f5f9"
                  fontSize="12"
                  fontWeight="600"
                >
                  {b.title}
                </text>
                <text
                  x={b.x + b.w / 2}
                  y={b.y + 42}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="10"
                >
                  {b.sub}
                </text>
                {i < 4 && (
                  <line
                    x1={b.x + b.w}
                    y1={b.y + 28}
                    x2={b.x + b.w + 32}
                    y2={b.y + 28}
                    stroke="#10b981"
                    strokeWidth="1.5"
                    markerEnd="url(#arrow)"
                  />
                )}
              </g>
            ))}

            {/* Row 2: 7-Step Training Pipeline */}
            {[
              '1. Model',
              '2. Dataset',
              '3. Unsloth CFG',
              '4. VRAM Check',
              '5. Export .ipynb',
              '6. Train GPU',
              '7. Import Metrics',
            ].map((label, i) => {
              const x = 10 + i * 130;
              return (
                <g key={label}>
                  <rect
                    x={x}
                    y={114}
                    width={114}
                    height={40}
                    rx={6}
                    fill="rgba(16,185,129,0.08)"
                    stroke="rgba(16,185,129,0.3)"
                  />
                  <text
                    x={x + 57}
                    y={138}
                    textAnchor="middle"
                    fill="#10b981"
                    fontSize="11"
                    fontWeight="500"
                  >
                    {label}
                  </text>
                  {i < 6 && (
                    <line
                      x1={x + 114}
                      y1={134}
                      x2={x + 128}
                      y2={134}
                      stroke="#10b981"
                      strokeWidth="1.2"
                      markerEnd="url(#arrow)"
                    />
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </section>

      {/* OpenAPI Endpoints */}
      <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
            OpenAPI Endpoints ({endpoints.length})
          </h2>
          <div className="inline-flex rounded border border-slate-200 dark:border-white/[0.1] overflow-hidden text-[11px]">
            {(['curl', 'rust', 'python'] as SnippetLang[]).map((l) => (
              <button
                key={l}
                onClick={() => setSnippetLang(l)}
                className={`px-2.5 py-1 font-mono uppercase ${
                  snippetLang === l
                    ? 'bg-emerald-600 text-white'
                    : 'bg-white dark:bg-[#171b24] text-slate-500'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
        <div className="divide-y divide-slate-200 dark:divide-white/[0.06]">
          {endpoints.map((ep) => {
            const key = `${ep.method}-${ep.path}`;
            const code = buildSnippet(snippetLang, ep.method, ep.path);
            return (
              <div key={key} className="p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="font-mono text-[11px] font-bold text-emerald-600 dark:text-emerald-400 w-14">
                      {ep.method}
                    </span>
                    <span className="font-mono text-xs text-slate-900 dark:text-slate-100 truncate">
                      {ep.path}
                    </span>
                    <span className="text-[11px] text-slate-500 hidden sm:inline">
                      · {ep.summary}
                    </span>
                  </div>
                  <button
                    onClick={() => copyText(key, code)}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded border border-slate-200 dark:border-white/[0.1] text-[11px] hover:bg-slate-100 dark:hover:bg-white/[0.05] shrink-0"
                  >
                    {copiedKey === key ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-500" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
                <pre className="p-2.5 rounded bg-slate-950 text-slate-200 font-mono text-[11px] overflow-x-auto">
                  {code}
                </pre>
              </div>
            );
          })}
        </div>
      </section>

      {/* Universal MCP (Model Context Protocol) Integration */}
      {mcpManifest && (
        <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
                Universal MCP Server — Connect Any AI Platform
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                {mcpManifest.toolsCount} tools · {mcpManifest.resourcesCount} resources · {mcpManifest.promptsCount} prompts · Supports stdio &amp; HTTP JSON-RPC ({mcpManifest.transports.http.url})
              </p>
            </div>
            <button
              onClick={() => {
                const payload =
                  mcpPlatform === 'http'
                    ? JSON.stringify({ url: mcpManifest.transports.http.url, method: 'POST', protocol: 'JSON-RPC 2.0' }, null, 2)
                    : JSON.stringify(mcpManifest.clientConfigs[mcpPlatform], null, 2);
                copyText('mcp-config', payload);
              }}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-slate-200 dark:border-white/[0.1] text-[11px] hover:bg-slate-100 dark:hover:bg-white/[0.05] self-start sm:self-auto"
            >
              {copiedKey === 'mcp-config' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
              <span>{copiedKey === 'mcp-config' ? 'Copied' : 'Copy Config'}</span>
            </button>
          </div>
          <div className="p-4 space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  ['claudeDesktop', 'Claude Desktop / Code'],
                  ['cursor', 'Cursor'],
                  ['vscode', 'VS Code / Copilot'],
                  ['windsurf', 'Windsurf'],
                  ['zed', 'Zed'],
                  ['cline', 'Cline / Roo Code'],
                  ['http', 'HTTP / ChatGPT / n8n'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setMcpPlatform(id)}
                  className={`px-2.5 py-1 rounded text-xs font-medium ${
                    mcpPlatform === id
                      ? 'bg-emerald-600 text-white'
                      : 'bg-slate-100 dark:bg-white/[0.05] text-slate-600 dark:text-slate-300'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <pre className="p-3 rounded bg-slate-950 text-slate-200 font-mono text-[11px] overflow-x-auto">
              {mcpPlatform === 'http'
                ? JSON.stringify(
                    {
                      endpoint: mcpManifest.transports.http.url,
                      transport: 'HTTP POST JSON-RPC 2.0 / SSE GET',
                      exampleInitialize: { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-03-26' } },
                    },
                    null,
                    2
                  )
                : JSON.stringify(mcpManifest.clientConfigs[mcpPlatform], null, 2)}
            </pre>
          </div>
        </section>
      )}

      {/* Release Readiness Quality Gate */}
      <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08]">
          <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">
            Release Readiness Quality Gate
          </h2>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            Honest distinction between live in-app capabilities, external free-first runtimes, and exported Rust blueprints.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500">
              <tr className="text-left">
                <th className="py-2.5 px-4 font-medium">Area</th>
                <th className="py-2.5 px-3 font-medium">Status</th>
                <th className="py-2.5 px-4 font-medium">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
              {gates.map((g) => (
                <tr key={g.area}>
                  <td className="py-2.5 px-4 font-medium text-slate-900 dark:text-slate-100">
                    {g.area}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-[11px] text-emerald-600 dark:text-emerald-400">
                    {g.status}
                  </td>
                  <td className="py-2.5 px-4 text-slate-600 dark:text-slate-300">{g.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};

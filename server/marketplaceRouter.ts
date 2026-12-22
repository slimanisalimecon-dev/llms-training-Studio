import crypto from 'node:crypto';
import { Router, type Request, type Response } from 'express';
import { z } from 'zod';
import {
  AVAILABLE_PLATFORM_TOOLS,
  buildPortablePackage,
  BUILTIN_MARKETPLACE_AGENTS,
  BUILTIN_SKILLS,
  evaluateCompatibility,
  scanPackageSecurity,
} from './marketplaceCatalog.ts';
import { loadDb, saveDb } from './store.ts';
import type { AgentRecord, MarketplaceAgentPackage, SkillDefinition } from '../src/types.ts';

export const marketplaceRouter = Router();

function ensureMarketplaceState(db: ReturnType<typeof loadDb>) {
  if (!Array.isArray(db.customSkills)) db.customSkills = [];
  if (!Array.isArray(db.customMarketplaceAgents)) db.customMarketplaceAgents = [];
}

function getAllSkills(db: ReturnType<typeof loadDb>): SkillDefinition[] {
  ensureMarketplaceState(db);
  return [...(db.customSkills || []), ...BUILTIN_SKILLS];
}

function getAllAgentPackages(db: ReturnType<typeof loadDb>): MarketplaceAgentPackage[] {
  ensureMarketplaceState(db);
  return [...(db.customMarketplaceAgents || []), ...BUILTIN_MARKETPLACE_AGENTS];
}

function pushAudit(db: ReturnType<typeof loadDb>, action: string, target: string) {
  db.auditLogs.unshift({
    id: `aud-${crypto.randomBytes(4).toString('hex')}`,
    actor: 'workspace',
    action,
    target,
    createdAt: new Date().toISOString(),
  });
  db.auditLogs = db.auditLogs.slice(0, 120);
}

// ---------- Catalog ----------
marketplaceRouter.get('/catalog', (_req: Request, res: Response) => {
  const db = loadDb();
  res.json({
    skills: getAllSkills(db),
    agents: getAllAgentPackages(db),
    availableTools: Array.from(AVAILABLE_PLATFORM_TOOLS),
  });
});

// ---------- Skills CRUD ----------
const createSkillSchema = z.object({
  name: z.string().min(2).max(120),
  category: z.string().min(2).max(60).default('Custom'),
  version: z.string().min(1).max(30).default('1.0.0'),
  description: z.string().min(4).max(500),
  executionInstructions: z.string().min(4).max(4000),
  inputSchema: z.record(z.string(), z.string()).default({ input: 'string' }),
  outputSchema: z.record(z.string(), z.string()).default({ output: 'string' }),
  requiredTools: z.array(z.string()).default([]),
  requiredCapabilities: z.array(z.string()).default(['text-generation']),
  permissions: z.array(z.string()).default(['knowledge_read']),
  timeoutSec: z.number().int().min(5).max(300).default(30),
  errorHandling: z.string().max(400).default('Return structured error and halt safely.'),
});

marketplaceRouter.post('/skills', (req: Request, res: Response) => {
  const parsed = createSkillSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const scan = scanPackageSecurity(
    `${parsed.data.name}\n${parsed.data.description}\n${parsed.data.executionInstructions}`,
    parsed.data.permissions
  );
  if (scan.status === 'Blocked') {
    res.status(400).json({ error: 'Skill blocked by security scanner.', findings: scan.findings });
    return;
  }

  const db = loadDb();
  ensureMarketplaceState(db);
  const slug = parsed.data.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '') || `skill-${Date.now()}`;
  const skill: SkillDefinition = {
    id: `skill-cust-${crypto.randomBytes(4).toString('hex')}`,
    slug,
    name: parsed.data.name,
    category: parsed.data.category,
    version: parsed.data.version,
    source: 'custom',
    description: parsed.data.description,
    inputSchema: parsed.data.inputSchema,
    outputSchema: parsed.data.outputSchema,
    executionInstructions: parsed.data.executionInstructions,
    requiredTools: parsed.data.requiredTools,
    requiredCapabilities: parsed.data.requiredCapabilities,
    permissions: parsed.data.permissions,
    sensitivePermissions: scan.sensitivePermissions,
    timeoutSec: parsed.data.timeoutSec,
    errorHandling: parsed.data.errorHandling,
    securityStatus: scan.status,
    securityFindings: scan.findings,
    createdAt: new Date().toISOString(),
  };

  db.customSkills!.unshift(skill);
  pushAudit(db, 'MARKETPLACE_SKILL_CREATED', `${skill.name} v${skill.version}`);
  saveDb(db);
  res.status(201).json({ skill });
});

marketplaceRouter.delete('/skills/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureMarketplaceState(db);
  const prev = db.customSkills!.length;
  db.customSkills = db.customSkills!.filter((s) => s.id !== req.params.id);
  if (db.customSkills.length === prev) {
    res.status(404).json({ error: 'Only custom/imported skills can be deleted.' });
    return;
  }
  pushAudit(db, 'MARKETPLACE_SKILL_DELETED', req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

// ---------- Compatibility Engine ----------
marketplaceRouter.post('/agents/:id/check-compatibility', (req: Request, res: Response) => {
  const db = loadDb();
  const pkg = getAllAgentPackages(db).find((a) => a.id === req.params.id);
  if (!pkg) {
    res.status(404).json({ error: 'Agent package not found' });
    return;
  }
  const model = req.body.modelId
    ? db.registeredModels.find((m) => m.id === req.body.modelId) || null
    : null;
  const report = evaluateCompatibility(pkg, getAllSkills(db), model);
  res.json({ report });
});

// ---------- Install Agent into Active Project ----------
marketplaceRouter.post('/agents/:id/install', (req: Request, res: Response) => {
  const db = loadDb();
  const skills = getAllSkills(db);
  const pkg = getAllAgentPackages(db).find((a) => a.id === req.params.id);
  if (!pkg) {
    res.status(404).json({ error: 'Agent package not found' });
    return;
  }
  const model = req.body.modelId
    ? db.registeredModels.find((m) => m.id === req.body.modelId) || null
    : null;
  const report = evaluateCompatibility(pkg, skills, model);

  if (!report.compatible) {
    res.status(400).json({ error: 'Installation blocked by security scan.', report });
    return;
  }
  if (report.sensitivePermissions.length > 0 && !req.body.approveSensitivePermissions) {
    res.status(403).json({
      error: `Explicit approval required for sensitive permissions: ${report.sensitivePermissions.join(', ')}`,
      report,
    });
    return;
  }

  const now = new Date().toISOString();
  const projectId = String(req.body.projectId || db.projects[0]?.id || 'proj-econ-ar');
  const knowledgeSourceIds = Array.isArray(req.body.knowledgeSourceIds)
    ? req.body.knowledgeSourceIds.map(String)
    : [];
  const attachedSkillIds = Array.isArray(req.body.attachedSkillIds)
    ? req.body.attachedSkillIds.map(String)
    : pkg.attachedSkillIds;
  const availableOnlyTools = pkg.requiredTools.filter((t) => AVAILABLE_PLATFORM_TOOLS.has(t));

  const installed: AgentRecord = {
    id: `agent-${crypto.randomBytes(4).toString('hex')}`,
    projectId,
    name: typeof req.body.customName === 'string' && req.body.customName.trim() ? req.body.customName.trim() : pkg.name,
    role: pkg.role,
    description: pkg.description,
    objectives: pkg.documentation,
    systemPrompt: typeof req.body.systemPrompt === 'string' && req.body.systemPrompt.trim() ? req.body.systemPrompt.trim() : pkg.systemPrompt,
    modelId: model?.id || '',
    modelLabel: model?.name || `${pkg.defaultModelHint} (unlinked)`,
    isFineTuned: Boolean(model),
    tools: availableOnlyTools,
    knowledgeSourceIds,
    memoryEnabled: true,
    requireHumanApproval: report.sensitivePermissions.length > 0,
    improvementMethod: model ? 'QLoRA Fine-Tuned' : knowledgeSourceIds.length > 0 ? 'RAG Grounded' : 'Prompt Only',
    temperature: Number(pkg.configSchema.temperature ?? 0.2),
    attachedSkillIds,
    version: pkg.version,
    createdAt: now,
    updatedAt: now,
  };

  db.agents.unshift(installed);
  pushAudit(db, 'MARKETPLACE_AGENT_INSTALLED', `${installed.name} v${pkg.version} -> ${projectId}`);
  saveDb(db);
  res.status(201).json({ agent: installed, report });
});

// ---------- Duplicate & Edit Custom Agent Package ----------
marketplaceRouter.post('/agents/:id/duplicate', (req: Request, res: Response) => {
  const db = loadDb();
  ensureMarketplaceState(db);
  const src = getAllAgentPackages(db).find((a) => a.id === req.params.id);
  if (!src) {
    res.status(404).json({ error: 'Agent package not found' });
    return;
  }
  const clone: MarketplaceAgentPackage = {
    ...src,
    id: `mkt-cust-${crypto.randomBytes(4).toString('hex')}`,
    name: `${src.name} (Custom)`,
    source: 'custom',
    version: '1.0.0-custom',
    createdAt: new Date().toISOString(),
  };
  db.customMarketplaceAgents!.unshift(clone);
  pushAudit(db, 'MARKETPLACE_AGENT_DUPLICATED', `${src.name} -> ${clone.name}`);
  saveDb(db);
  res.status(201).json({ agent: clone });
});

marketplaceRouter.patch('/agents/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureMarketplaceState(db);
  const pkg = db.customMarketplaceAgents!.find((a) => a.id === req.params.id);
  if (!pkg) {
    res.status(404).json({ error: 'Duplicate a built-in agent before editing it as a custom version.' });
    return;
  }
  if (typeof req.body.name === 'string' && req.body.name.trim()) pkg.name = req.body.name.trim().slice(0, 120);
  if (typeof req.body.version === 'string' && req.body.version.trim()) pkg.version = req.body.version.trim().slice(0, 30);
  if (typeof req.body.systemPrompt === 'string') {
    const scan = scanPackageSecurity(req.body.systemPrompt, pkg.requiredPermissions);
    if (scan.status === 'Blocked') {
      res.status(400).json({ error: 'Updated prompt blocked by security scanner.', findings: scan.findings });
      return;
    }
    pkg.systemPrompt = req.body.systemPrompt;
    pkg.securityStatus = scan.status;
    pkg.securityFindings = scan.findings;
  }
  if (Array.isArray(req.body.attachedSkillIds)) {
    pkg.attachedSkillIds = req.body.attachedSkillIds.map(String);
  }
  saveDb(db);
  res.json({ agent: pkg });
});

// ---------- Portable Package Export (Credential-Scrubbed) ----------
marketplaceRouter.get('/export/:type/:id', (req: Request, res: Response) => {
  const db = loadDb();
  const { type, id } = req.params;
  if (type === 'skill') {
    const skill = getAllSkills(db).find((s) => s.id === id);
    if (!skill) {
      res.status(404).json({ error: 'Skill not found' });
      return;
    }
    res.json(buildPortablePackage({ kind: 'skill', name: skill.name, skills: [skill] }));
    return;
  }
  if (type === 'agent') {
    const agent = getAllAgentPackages(db).find((a) => a.id === id);
    if (!agent) {
      res.status(404).json({ error: 'Agent package not found' });
      return;
    }
    const attached = getAllSkills(db).filter((s) => agent.attachedSkillIds.includes(s.id));
    res.json(buildPortablePackage({ kind: 'agent', name: agent.name, agents: [agent], skills: attached }));
    return;
  }
  if (type === 'workspace-bundle') {
    res.json(
      buildPortablePackage({
        kind: 'workspace-bundle',
        name: 'unsloth-studio-marketplace-bundle',
        agents: db.customMarketplaceAgents || [],
        skills: db.customSkills || [],
        workflows: db.workflows || [],
      })
    );
    return;
  }
  res.status(400).json({ error: 'Invalid export type (skill | agent | workspace-bundle).' });
});

// ---------- Untrusted Package Import (Validated + Security Scanned) ----------
const importSchema = z.object({
  packageJson: z.record(z.string(), z.unknown()),
  approveSensitivePermissions: z.boolean().default(false),
  dryRunScanOnly: z.boolean().default(false),
});

marketplaceRouter.post('/import', (req: Request, res: Response) => {
  const parsed = importSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const pkg = parsed.data.packageJson;
  if (pkg.schema !== 'ucs.package/v1') {
    res.status(400).json({ error: 'Invalid package schema. Expected "ucs.package/v1".' });
    return;
  }

  const incomingSkills = Array.isArray(pkg.skills) ? (pkg.skills as Array<Record<string, unknown>>) : [];
  const incomingAgents = Array.isArray(pkg.agents) ? (pkg.agents as Array<Record<string, unknown>>) : [];

  const allPerms = [
    ...incomingSkills.flatMap((s) => (Array.isArray(s.permissions) ? s.permissions.map(String) : [])),
    ...incomingAgents.flatMap((a) => (Array.isArray(a.requiredPermissions) ? a.requiredPermissions.map(String) : [])),
  ];

  const scan = scanPackageSecurity(JSON.stringify(pkg), allPerms);
  if (parsed.data.dryRunScanOnly) {
    res.json({ scan, skillsCount: incomingSkills.length, agentsCount: incomingAgents.length });
    return;
  }
  if (scan.status === 'Blocked') {
    res.status(400).json({ error: 'Package rejected by security scanner.', scan });
    return;
  }
  if (scan.status === 'Review Required' && !parsed.data.approveSensitivePermissions) {
    res.status(403).json({
      error: `Sensitive permissions require explicit approval: ${scan.sensitivePermissions.join(', ')}`,
      scan,
    });
    return;
  }

  const db = loadDb();
  ensureMarketplaceState(db);
  const now = new Date().toISOString();
  let importedSkills = 0;
  let importedAgents = 0;

  for (const s of incomingSkills) {
    const sName = String(s.name || '').trim();
    if (!sName) continue;
    const sPerms = Array.isArray(s.permissions) ? s.permissions.map(String) : [];
    const sScan = scanPackageSecurity(JSON.stringify(s), sPerms);
    db.customSkills!.unshift({
      id: `skill-imp-${crypto.randomBytes(4).toString('hex')}`,
      slug: String(s.slug || sName.toLowerCase().replace(/[^a-z0-9]+/g, '-')),
      name: sName.slice(0, 120),
      category: String(s.category || 'Imported'),
      version: String(s.version || '1.0.0'),
      source: 'imported',
      description: String(s.description || ''),
      inputSchema: (s.inputSchema && typeof s.inputSchema === 'object' ? s.inputSchema : {}) as Record<string, string>,
      outputSchema: (s.outputSchema && typeof s.outputSchema === 'object' ? s.outputSchema : {}) as Record<string, string>,
      executionInstructions: String(s.executionInstructions || ''),
      requiredTools: Array.isArray(s.requiredTools) ? s.requiredTools.map(String) : [],
      requiredCapabilities: Array.isArray(s.requiredCapabilities) ? s.requiredCapabilities.map(String) : [],
      permissions: sPerms,
      sensitivePermissions: sScan.sensitivePermissions,
      timeoutSec: Math.min(300, Math.max(5, Number(s.timeoutSec || 30))),
      errorHandling: String(s.errorHandling || 'Halt safely and return diagnostic error.'),
      securityStatus: sScan.status,
      securityFindings: sScan.findings,
      createdAt: now,
    });
    importedSkills++;
  }

  for (const a of incomingAgents) {
    const aName = String(a.name || '').trim();
    if (!aName) continue;
    const aPerms = Array.isArray(a.requiredPermissions) ? a.requiredPermissions.map(String) : [];
    const aScan = scanPackageSecurity(JSON.stringify(a), aPerms);
    db.customMarketplaceAgents!.unshift({
      id: `mkt-imp-${crypto.randomBytes(4).toString('hex')}`,
      name: aName.slice(0, 120),
      category: String(a.category || 'Imported'),
      role: String(a.role || 'Imported Specialist'),
      version: String(a.version || '1.0.0'),
      source: 'imported',
      description: String(a.description || ''),
      systemPrompt: String(a.systemPrompt || ''),
      requiredCapabilities: Array.isArray(a.requiredCapabilities) ? a.requiredCapabilities.map(String) : [],
      requiredTools: Array.isArray(a.requiredTools) ? a.requiredTools.map(String) : [],
      requiredPermissions: aPerms,
      sensitivePermissions: aScan.sensitivePermissions,
      knowledgeRequirements: String(a.knowledgeRequirements || 'Optional'),
      configSchema: (a.configSchema && typeof a.configSchema === 'object' ? a.configSchema : {}) as Record<string, unknown>,
      documentation: String(a.documentation || ''),
      attachedSkillIds: Array.isArray(a.attachedSkillIds) ? a.attachedSkillIds.map(String) : [],
      evaluationTests: Array.isArray(a.evaluationTests) ? (a.evaluationTests as MarketplaceAgentPackage['evaluationTests']) : [],
      defaultModelHint: String(a.defaultModelHint || 'Qwen2.5-7B-Instruct-bnb-4bit'),
      securityStatus: aScan.status,
      securityFindings: aScan.findings,
      createdAt: now,
    });
    importedAgents++;
  }

  pushAudit(db, 'MARKETPLACE_PACKAGE_IMPORTED', `${importedAgents} agent(s), ${importedSkills} skill(s)`);
  saveDb(db);
  res.status(201).json({ importedAgents, importedSkills, scan });
});

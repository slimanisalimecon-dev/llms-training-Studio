import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { Router, Request, Response } from 'express';
import { z } from 'zod';
import { hasGeminiConfigured } from './gemini.ts';
import {
  checkTenantAccess,
  createStorageObjectRecord,
  createVerifiedBackupSnapshot,
  enforceOrgQuota,
  enqueueJob,
  ensureDefaultOpsState,
  getComputeProvidersCatalog,
  recordJobFailure,
  redactObservabilitySecrets,
  verifyBackupFile,
} from './opsEngine.ts';
import { loadDb, saveDb } from './store.ts';
import type {
  BackupSnapshotRecord,
  QueueJobCategory,
  StorageObjectRecord,
  StudioDatabase,
  SubscriptionPlanId,
  TeamRole,
} from '../src/types.ts';

function appendAudit(db: StudioDatabase, action: string, target: string, actor = 'Administrator') {
  db.auditLogs.unshift({
    id: `aud-${crypto.randomBytes(4).toString('hex')}`,
    actor,
    action,
    target: redactObservabilitySecrets(target).slice(0, 180),
    createdAt: new Date().toISOString(),
  });
  if (db.auditLogs.length > 200) db.auditLogs = db.auditLogs.slice(0, 200);
}

function getSystemStatusPayload() {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const dataDir = path.resolve(process.cwd(), '.data');
  const storageWritable = fs.existsSync(dataDir);
  const queueJobs = db.queueJobs || [];
  const deployments = db.hostedDeployments || [];
  const readyDeployments = deployments.filter((d) => d.lifecycleState === 'READY' && d.lastHealthOk).length;
  const queuedCount = queueJobs.filter((j) => j.state === 'QUEUED' || j.state === 'RETRYING').length;
  const dlqCount = queueJobs.filter((j) => j.state === 'DEAD_LETTER').length;

  return {
    status: storageWritable ? 'ok' : 'degraded',
    uptimeSec: Math.round(process.uptime()),
    timestamp: new Date().toISOString(),
    services: {
      api: { status: 'healthy', detail: 'Express control plane responding' },
      storage: { status: storageWritable ? 'healthy' : 'degraded', detail: 'Local workspace metadata store' },
      postgresql: { status: 'not_available', detail: 'Not installed in current container (migrations ready in rust-backend/migrations/)' },
      redis: { status: 'not_available', detail: 'Not installed in current container (docker-compose.yml ready)' },
      gpuWorker: { status: 'not_available', detail: 'CPU-only container; use Colab/Kaggle notebook workflows' },
      inferenceGateway: {
        status: readyDeployments > 0 ? 'healthy' : 'idle',
        detail: readyDeployments > 0 ? `${readyDeployments} verified READY deployment(s)` : '0 READY deployments',
      },
      jobQueue: {
        status: dlqCount > 0 ? 'degraded' : 'healthy',
        detail: `${queuedCount} queued/retrying, ${dlqCount} dead-letter`,
      },
    },
    host: {
      cpuCores: os.cpus()?.length || 1,
      loadAvg1m: Number(os.loadavg()[0].toFixed(2)),
      totalRamGb: Number((os.totalmem() / 1024 ** 3).toFixed(2)),
      usedRamGb: Number(((os.totalmem() - os.freemem()) / 1024 ** 3).toFixed(2)),
      gpuUtilization: 'Not available',
    },
    privacyNote: 'No secrets, API keys, or user prompt contents are included in observability responses.',
  };
}

// ---------- Health & Readiness Endpoints ----------
export const healthRouter = Router();

healthRouter.get('/health', (_req: Request, res: Response) => {
  res.json({ status: 'ok', service: 'unsloth-cloud-studio', timestamp: new Date().toISOString() });
});

healthRouter.get('/ready', (_req: Request, res: Response) => {
  const dataDir = path.resolve(process.cwd(), '.data');
  const ready = fs.existsSync(dataDir);
  res.status(ready ? 200 : 503).json({
    ready,
    checks: { localStore: ready, controlPlane: true },
    timestamp: new Date().toISOString(),
  });
});

export const systemStatusRouter = Router();
systemStatusRouter.get('/', (_req: Request, res: Response) => {
  res.json(getSystemStatusPayload());
});

// ---------- Operations & Admin Router (/api/ops/*) ----------
export const opsRouter = Router();

opsRouter.get('/overview', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const suspendedIds = new Set(db.suspendedMemberIds || []);
  const deployments = db.hostedDeployments || [];
  const apiKeys = db.gatewayApiKeys || [];
  const queueJobs = db.queueJobs || [];
  const storageObjects = db.storageObjects || [];
  const failedJobsCount =
    db.jobs.filter((j) => j.status === 'Failed').length +
    queueJobs.filter((j) => j.state === 'FAILED' || j.state === 'DEAD_LETTER').length;

  const totalStorageBytes =
    db.datasets.reduce((a, d) => a + d.sizeBytes, 0) +
    storageObjects.reduce((a, o) => a + o.sizeBytes, 0) +
    (db.researchSources || []).reduce((a, s) => a + s.sizeBytes, 0);

  res.json({
    metrics: {
      totalUsers: db.teamMembers.length,
      activeUsers: db.teamMembers.filter((m) => !suspendedIds.has(m.id)).length,
      suspendedUsers: suspendedIds.size,
      organizations: (db.organizations || []).length,
      workspaces: db.projects.length,
      trainingJobs: db.jobs.length,
      runningDeployments: deployments.filter((d) => d.lifecycleState === 'READY' && d.lastHealthOk).length,
      totalDeployments: deployments.length,
      failedJobs: failedJobsCount,
      storageConsumptionMb: Number((totalStorageBytes / 1024 ** 2).toFixed(2)),
      computeConsumption: 'Not available (CPU-only container)',
      apiRequestsCount:
        deployments.reduce((a, d) => a + (d.apiCallsCount || 0), 0) +
        apiKeys.reduce((a, k) => a + (k.requestsCount || 0), 0),
    },
    system: getSystemStatusPayload(),
    geminiConfigured: hasGeminiConfigured(),
    suspendedMemberIds: db.suspendedMemberIds || [],
    systemErrors: (db.systemErrors || []).slice(0, 30),
    auditLogs: db.auditLogs.slice(0, 50),
  });
});

// Organizations & Tenant Isolation
opsRouter.get('/organizations', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ organizations: db.organizations || [], plans: db.planQuotas || [] });
});

const orgSchema = z.object({
  name: z.string().min(2).max(80),
  plan: z.enum(['Free', 'Individual', 'Pro', 'Team', 'Enterprise']).default('Free'),
  ownerEmail: z.string().email().default('owner@unsloth.local'),
});

opsRouter.post('/organizations', (req: Request, res: Response) => {
  const parsed = orgSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const db = loadDb();
  ensureDefaultOpsState(db);
  const slug = parsed.data.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 48);
  const org = {
    id: `org-${crypto.randomBytes(4).toString('hex')}`,
    name: parsed.data.name.trim(),
    slug: slug || `org-${Date.now()}`,
    plan: parsed.data.plan as SubscriptionPlanId,
    status: 'Active' as const,
    ownerEmail: parsed.data.ownerEmail,
    workspaceIds: [],
    storageUsedMb: 0,
    createdAt: new Date().toISOString(),
  };
  db.organizations!.unshift(org);
  appendAudit(db, 'ORG_CREATED', `${org.name} (${org.plan})`);
  saveDb(db);
  res.status(201).json(org);
});

opsRouter.patch('/organizations/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const org = db.organizations!.find((o) => o.id === req.params.id);
  if (!org) {
    res.status(404).json({ error: 'Organization not found.' });
    return;
  }
  const { plan, status } = req.body || {};
  if (['Free', 'Individual', 'Pro', 'Team', 'Enterprise'].includes(plan)) org.plan = plan;
  if (status === 'Active' || status === 'Suspended') org.status = status;
  appendAudit(db, 'ORG_UPDATED', `${org.name}: plan=${org.plan}, status=${org.status}`);
  saveDb(db);
  res.json(org);
});

opsRouter.post('/tenant-check', (req: Request, res: Response) => {
  const b = req.body || {};
  const result = checkTenantAccess({
    actorOrgId: String(b.actorOrgId || ''),
    resourceOrgId: String(b.resourceOrgId || ''),
    actorRole: (b.actorRole || 'Viewer') as TeamRole,
    action: (b.action || 'read') as 'read',
    explicitGrantOrgIds: Array.isArray(b.explicitGrantOrgIds) ? b.explicitGrantOrgIds : [],
    suspended: Boolean(b.suspended),
  });
  res.json(result);
});

// Member suspend / role updates
opsRouter.patch('/members/:id/suspend', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const member = db.teamMembers.find((m) => m.id === req.params.id);
  if (!member) {
    res.status(404).json({ error: 'Member not found.' });
    return;
  }
  if (member.role === 'Owner') {
    res.status(400).json({ error: 'Cannot suspend the workspace Owner.' });
    return;
  }
  const suspended = Boolean(req.body?.suspended);
  const set = new Set(db.suspendedMemberIds || []);
  if (suspended) set.add(member.id);
  else set.delete(member.id);
  db.suspendedMemberIds = Array.from(set);
  appendAudit(db, suspended ? 'USER_SUSPENDED' : 'USER_REACTIVATED', member.email);
  saveDb(db);
  res.json({ id: member.id, suspended });
});

opsRouter.patch('/members/:id/role', (req: Request, res: Response) => {
  const db = loadDb();
  const member = db.teamMembers.find((m) => m.id === req.params.id);
  if (!member) {
    res.status(404).json({ error: 'Member not found.' });
    return;
  }
  const newRole = String(req.body?.role || '');
  const validRoles: TeamRole[] = ['Owner', 'Administrator', 'Developer', 'Researcher', 'Viewer'];
  if (!validRoles.includes(newRole as TeamRole) || member.role === 'Owner') {
    res.status(400).json({ error: 'Invalid role change.' });
    return;
  }
  member.role = newRole as TeamRole;
  appendAudit(db, 'ROLE_UPDATED', `${member.email} -> ${member.role}`);
  saveDb(db);
  res.json(member);
});

// Compute Providers
opsRouter.get('/providers', (_req: Request, res: Response) => {
  res.json({ providers: getComputeProvidersCatalog() });
});

// Storage Manager
opsRouter.get('/storage-objects', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ objects: db.storageObjects || [] });
});

const storageSchema = z.object({
  orgId: z.string().default('org-default'),
  workspaceId: z.string().default('proj-econ-ar'),
  category: z.enum([
    'dataset',
    'document',
    'model_artifact',
    'adapter',
    'checkpoint',
    'evaluation_report',
    'notebook',
    'agent_config',
    'workflow_definition',
  ]),
  backend: z.enum(['Local Dev', 'S3-Compatible', 'User-Managed']).default('Local Dev'),
  name: z.string().min(1).max(120),
  version: z.string().default('v1.0.0'),
  content: z.string().min(1).max(500000),
  downloadPermission: z.enum(['org-private', 'workspace-only', 'public']).default('org-private'),
});

opsRouter.post('/storage-objects', (req: Request, res: Response) => {
  const parsed = storageSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.flatten() });
    return;
  }
  const db = loadDb();
  ensureDefaultOpsState(db);
  const org = db.organizations!.find((o) => o.id === parsed.data.orgId) || db.organizations![0];
  const plan = db.planQuotas!.find((p) => p.id === org.plan) || db.planQuotas![0];
  const currentStorageBytes = (db.storageObjects || [])
    .filter((o) => o.orgId === org.id)
    .reduce((a, o) => a + o.sizeBytes, 0);
  const incomingBytes = Buffer.byteLength(parsed.data.content, 'utf8');
  const qCheck = enforceOrgQuota({
    org,
    plan,
    currentActiveJobs: 0,
    currentStorageBytes,
    incomingBytes,
  });
  if (!qCheck.allowed) {
    res.status(403).json({ error: qCheck.reason });
    return;
  }
  const obj: StorageObjectRecord = createStorageObjectRecord({
    orgId: org.id,
    workspaceId: parsed.data.workspaceId,
    category: parsed.data.category,
    backend: parsed.data.backend,
    name: parsed.data.name,
    version: parsed.data.version,
    content: parsed.data.content,
    downloadPermission: parsed.data.downloadPermission,
  });
  db.storageObjects!.unshift(obj);
  appendAudit(db, 'STORAGE_OBJECT_STORED', `${obj.name} (${obj.version}, ${obj.sha256.slice(0, 8)})`);
  saveDb(db);
  res.status(201).json(obj);
});

opsRouter.delete('/storage-objects/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const target = (db.storageObjects || []).find((o) => o.id === req.params.id);
  db.storageObjects = (db.storageObjects || []).filter((o) => o.id !== req.params.id);
  if (target) appendAudit(db, 'STORAGE_OBJECT_DELETED', target.name);
  saveDb(db);
  res.json({ ok: true });
});

// Job Queue & DLQ
opsRouter.get('/queue', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ jobs: db.queueJobs || [] });
});

opsRouter.post('/queue', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const b = req.body || {};
  const org = db.organizations!.find((o) => o.id === b.orgId) || db.organizations![0];
  const plan = db.planQuotas!.find((p) => p.id === org.plan) || db.planQuotas![0];
  const activeCount = (db.queueJobs || []).filter(
    (j) => j.orgId === org.id && (j.state === 'QUEUED' || j.state === 'RUNNING' || j.state === 'RETRYING')
  ).length;
  const qCheck = enforceOrgQuota({
    org,
    plan,
    currentActiveJobs: activeCount,
    currentStorageBytes: 0,
    requestPaidResource: Boolean(b.requestPaidResource),
    paidConfirmed: Boolean(b.paidConfirmed),
  });
  if (!qCheck.allowed) {
    res.status(403).json({ error: qCheck.reason });
    return;
  }
  const { job, deduplicated } = enqueueJob(db.queueJobs || [], {
    orgId: org.id,
    userId: String(b.userId || 'owner'),
    category: (b.category || 'dataset_processing') as QueueJobCategory,
    priority: b.priority === 'High' || b.priority === 'Low' ? b.priority : 'Normal',
    idempotencyKey: typeof b.idempotencyKey === 'string' ? b.idempotencyKey : undefined,
    idempotent: typeof b.idempotent === 'boolean' ? b.idempotent : undefined,
    payloadSummary: String(b.payloadSummary || 'Queued operation'),
  });
  if (!deduplicated) {
    db.queueJobs!.unshift(job);
    appendAudit(db, 'QUEUE_JOB_ENQUEUED', `${job.category} (${job.id})`);
    saveDb(db);
  }
  res.status(deduplicated ? 200 : 201).json({ job, deduplicated });
});

opsRouter.post('/queue/:id/cancel', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const job = (db.queueJobs || []).find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Queue job not found.' });
    return;
  }
  job.state = 'CANCELLED';
  job.nextRetryAt = undefined;
  job.updatedAt = new Date().toISOString();
  appendAudit(db, 'QUEUE_JOB_CANCELLED', job.id);
  saveDb(db);
  res.json(job);
});

opsRouter.post('/queue/:id/fail-test', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const idx = (db.queueJobs || []).findIndex((j) => j.id === req.params.id);
  if (idx === -1) {
    res.status(404).json({ error: 'Queue job not found.' });
    return;
  }
  const updated = recordJobFailure(
    db.queueJobs![idx],
    String(req.body?.error || 'Simulated timeout error during worker check.')
  );
  db.queueJobs![idx] = updated;
  saveDb(db);
  res.json(updated);
});

// Configurable Plan Quotas
opsRouter.get('/quotas', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ plans: db.planQuotas || [] });
});

opsRouter.patch('/quotas/:planId', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const plan = db.planQuotas!.find((p) => p.id === req.params.planId);
  if (!plan) {
    res.status(404).json({ error: 'Plan not found.' });
    return;
  }
  const b = req.body || {};
  if (typeof b.storageQuotaGb === 'number') plan.storageQuotaGb = Math.max(1, b.storageQuotaGb);
  if (typeof b.maxWorkspaces === 'number') plan.maxWorkspaces = Math.max(1, b.maxWorkspaces);
  if (typeof b.maxMembers === 'number') plan.maxMembers = Math.max(1, b.maxMembers);
  if (typeof b.maxActiveJobs === 'number') plan.maxActiveJobs = Math.max(1, b.maxActiveJobs);
  if (typeof b.maxInferenceRpm === 'number') plan.maxInferenceRpm = Math.max(5, b.maxInferenceRpm);
  if (typeof b.maxApiKeys === 'number') plan.maxApiKeys = Math.max(1, b.maxApiKeys);
  appendAudit(db, 'PLAN_QUOTA_UPDATED', `${plan.id}: ${plan.storageQuotaGb}GB / ${plan.maxActiveJobs} jobs`);
  saveDb(db);
  res.json(plan);
});

// Verified Backups & Recovery
opsRouter.get('/backups', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ backups: db.backupSnapshots || [] });
});

opsRouter.post('/backups', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const scopeRaw = String(req.body?.scope || 'full-metadata');
  const scope: BackupSnapshotRecord['scope'] =
    scopeRaw === 'config' || scopeRaw === 'artifact-manifest' ? scopeRaw : 'full-metadata';
  const snap = createVerifiedBackupSnapshot(db, scope);
  db.backupSnapshots!.unshift(snap);
  appendAudit(db, 'BACKUP_CREATED', `${snap.id} (${snap.scope}, verified=${snap.verified})`);
  saveDb(db);
  res.status(201).json(snap);
});

opsRouter.post('/backups/:id/verify', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const snap = (db.backupSnapshots || []).find((b) => b.id === req.params.id);
  if (!snap) {
    res.status(404).json({ error: 'Backup snapshot not found.' });
    return;
  }
  const result = verifyBackupFile(snap.fileName, snap.checksumSha256);
  snap.verified = result.verified;
  snap.verifiedAt = new Date().toISOString();
  appendAudit(db, 'BACKUP_VERIFIED', `${snap.id}: verified=${result.verified}`);
  saveDb(db);
  res.json({ backup: snap, verification: result });
});

// Platform Announcements & Notification Preferences
opsRouter.get('/announcements', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json({ announcements: db.announcements || [] });
});

opsRouter.post('/announcements', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const title = String(req.body?.title || '').trim().slice(0, 120);
  const message = String(req.body?.message || '').trim().slice(0, 500);
  if (!title || !message) {
    res.status(400).json({ error: 'Title and message are required.' });
    return;
  }
  const severity =
    req.body?.severity === 'warning' || req.body?.severity === 'maintenance'
      ? req.body.severity
      : 'info';
  const item = {
    id: `ann-${crypto.randomBytes(4).toString('hex')}`,
    title,
    message,
    severity: severity as 'info' | 'warning' | 'maintenance',
    active: true,
    createdAt: new Date().toISOString(),
  };
  db.announcements!.unshift(item);
  appendAudit(db, 'ANNOUNCEMENT_POSTED', item.title);
  saveDb(db);
  res.status(201).json(item);
});

opsRouter.delete('/announcements/:id', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  db.announcements = (db.announcements || []).filter((a) => a.id !== req.params.id);
  appendAudit(db, 'ANNOUNCEMENT_REMOVED', req.params.id);
  saveDb(db);
  res.json({ ok: true });
});

opsRouter.get('/notification-prefs', (_req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  res.json(db.notificationPrefs);
});

opsRouter.patch('/notification-prefs', (req: Request, res: Response) => {
  const db = loadDb();
  ensureDefaultOpsState(db);
  const b = req.body || {};
  db.notificationPrefs = {
    inAppEnabled: Boolean(b.inAppEnabled ?? db.notificationPrefs!.inAppEnabled),
    emailEnabled: Boolean(b.emailEnabled ?? db.notificationPrefs!.emailEnabled),
    trainingComplete: Boolean(b.trainingComplete ?? db.notificationPrefs!.trainingComplete),
    trainingFailed: Boolean(b.trainingFailed ?? db.notificationPrefs!.trainingFailed),
    artifactImport: Boolean(b.artifactImport ?? db.notificationPrefs!.artifactImport),
    deploymentStatus: Boolean(b.deploymentStatus ?? db.notificationPrefs!.deploymentStatus),
    workflowCompletion: Boolean(b.workflowCompletion ?? db.notificationPrefs!.workflowCompletion),
    securityAlerts: Boolean(b.securityAlerts ?? db.notificationPrefs!.securityAlerts),
  };
  saveDb(db);
  res.json(db.notificationPrefs);
});

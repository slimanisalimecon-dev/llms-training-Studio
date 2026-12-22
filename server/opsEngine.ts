import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import type {
  BackupSnapshotRecord,
  ComputeProviderSpec,
  NotificationPreferences,
  OrganizationRecord,
  PlanQuotaConfig,
  QueueJobCategory,
  QueueJobRecord,
  StorageObjectRecord,
  StudioDatabase,
  TeamRole,
} from '../src/types.ts';

// ---------- Multi-Tenant RBAC & Isolation ----------
export type TenantAction =
  | 'read'
  | 'write'
  | 'train'
  | 'deploy'
  | 'manage_members'
  | 'manage_org'
  | 'admin_platform';

const ROLE_PERMISSIONS: Record<TeamRole, TenantAction[]> = {
  Owner: ['read', 'write', 'train', 'deploy', 'manage_members', 'manage_org', 'admin_platform'],
  Administrator: ['read', 'write', 'train', 'deploy', 'manage_members', 'manage_org'],
  Developer: ['read', 'write', 'train', 'deploy'],
  Researcher: ['read', 'write', 'train'],
  Viewer: ['read'],
};

export function checkTenantAccess(params: {
  actorOrgId: string;
  resourceOrgId: string;
  actorRole: TeamRole;
  action: TenantAction;
  explicitGrantOrgIds?: string[];
  suspended?: boolean;
}): { allowed: boolean; reason: string } {
  if (params.suspended) {
    return { allowed: false, reason: 'Account is suspended.' };
  }
  const sameTenant = params.actorOrgId === params.resourceOrgId;
  const explicitlyGranted = (params.explicitGrantOrgIds || []).includes(params.resourceOrgId);
  if (!sameTenant && !explicitlyGranted) {
    return {
      allowed: false,
      reason: 'Tenant isolation violation: cannot access another organization private resource without explicit authorization.',
    };
  }
  const allowedActions = ROLE_PERMISSIONS[params.actorRole] || [];
  if (!allowedActions.includes(params.action)) {
    return {
      allowed: false,
      reason: `Role "${params.actorRole}" does not have permission for "${params.action}".`,
    };
  }
  return { allowed: true, reason: 'Authorized' };
}

// ---------- Compute Provider Abstraction (Honest Capabilities) ----------
export function getComputeProvidersCatalog(): ComputeProviderSpec[] {
  const cpuCores = os.cpus()?.length || 1;
  const totalRamGb = Number((os.totalmem() / (1024 ** 3)).toFixed(1));
  return [
    {
      id: 'prov-local',
      name: 'Local Host Container',
      category: 'local-machine',
      integrationMode: 'Local Inspection',
      verificationStatus: 'Verified',
      paidConfirmationRequired: false,
      capabilities: {
        gpuAvailable: false,
        gpuMemoryMb: null,
        supportedAccelerators: [`CPU (${cpuCores} cores, ${totalRamGb} GB RAM)`],
        persistentStorage: true,
        remoteExecution: false,
        supportsTraining: false,
        supportsInference: false,
      },
      limitsNote: 'Verified CPU-only runtime (no CUDA/GPU detected). Suitable for control plane, dataset validation, RAG, and notebook generation.',
    },
    {
      id: 'prov-colab',
      name: 'Google Colab Notebook Workflow',
      category: 'google-colab',
      integrationMode: 'Notebook + Artifact Import',
      verificationStatus: 'Verified',
      paidConfirmationRequired: false,
      capabilities: {
        gpuAvailable: true,
        gpuMemoryMb: 15360,
        supportedAccelerators: ['NVIDIA T4 (when free quota is available)'],
        persistentStorage: false,
        remoteExecution: false,
        supportsTraining: true,
        supportsInference: true,
      },
      limitsNote: 'Free-tier GPU availability is NOT guaranteed; sessions disconnect automatically. Direct remote API execution is unavailable — uses .ipynb generation & artifact import.',
    },
    {
      id: 'prov-kaggle',
      name: 'Kaggle Notebook Workflow',
      category: 'kaggle',
      integrationMode: 'Notebook + Artifact Import',
      verificationStatus: 'Verified',
      paidConfirmationRequired: false,
      capabilities: {
        gpuAvailable: true,
        gpuMemoryMb: 30720,
        supportedAccelerators: ['NVIDIA T4 x2 / P100 (weekly quota)'],
        persistentStorage: false,
        remoteExecution: false,
        supportsTraining: true,
        supportsInference: true,
      },
      limitsNote: 'Subject to Kaggle weekly GPU quota. Uses valid nbformat 4.5 notebook generation & artifact import.',
    },
    {
      id: 'prov-user-server',
      name: 'User-Managed GPU Server',
      category: 'user-managed-server',
      integrationMode: 'Direct Verified API',
      verificationStatus: 'Not Verified',
      paidConfirmationRequired: false,
      capabilities: {
        gpuAvailable: false,
        gpuMemoryMb: null,
        supportedAccelerators: [],
        persistentStorage: true,
        remoteExecution: false,
        supportsTraining: false,
        supportsInference: false,
      },
      limitsNote: 'Capabilities stay unverified until a real HTTP health check succeeds against your server endpoint.',
    },
    {
      id: 'prov-external-gpu',
      name: 'External GPU Provider (RunPod / Vast / Lambda)',
      category: 'external-gpu',
      integrationMode: 'Direct Verified API',
      verificationStatus: 'Not Verified',
      paidConfirmationRequired: true,
      capabilities: {
        gpuAvailable: false,
        gpuMemoryMb: null,
        supportedAccelerators: [],
        persistentStorage: false,
        remoteExecution: false,
        supportsTraining: false,
        supportsInference: false,
      },
      limitsNote: 'Paid external resource. Requires explicit user confirmation and provider API key before any paid job can start.',
    },
    {
      id: 'prov-managed-future',
      name: 'Managed GPU Infrastructure (Planned)',
      category: 'managed-gpu-future',
      integrationMode: 'Planned',
      verificationStatus: 'Unavailable',
      paidConfirmationRequired: true,
      capabilities: {
        gpuAvailable: false,
        gpuMemoryMb: null,
        supportedAccelerators: [],
        persistentStorage: false,
        remoteExecution: false,
        supportsTraining: false,
        supportsInference: false,
      },
      limitsNote: 'Future architecture slot; not active in the current free-first environment.',
    },
  ];
}

// ---------- Configurable Subscription Plans & Quotas (NO Hardcoded Commercial Prices) ----------
export const DEFAULT_PLAN_QUOTAS: PlanQuotaConfig[] = [
  {
    id: 'Free',
    label: 'Free (Bring Your Own Compute)',
    storageQuotaGb: 5,
    maxWorkspaces: 2,
    maxMembers: 3,
    maxActiveJobs: 3,
    maxConcurrentTasks: 2,
    maxInferenceRpm: 30,
    maxApiKeys: 2,
    freeFirstOnly: true,
    notes: 'No mandatory paid API or GPU subscription. Full access to local control plane and Colab/Kaggle notebook workflows.',
  },
  {
    id: 'Individual',
    label: 'Individual',
    storageQuotaGb: 25,
    maxWorkspaces: 5,
    maxMembers: 1,
    maxActiveJobs: 8,
    maxConcurrentTasks: 4,
    maxInferenceRpm: 60,
    maxApiKeys: 5,
    freeFirstOnly: false,
    notes: 'Configurable limits by platform administrator. Pricing intentionally omitted.',
  },
  {
    id: 'Pro',
    label: 'Pro',
    storageQuotaGb: 100,
    maxWorkspaces: 15,
    maxMembers: 5,
    maxActiveJobs: 20,
    maxConcurrentTasks: 8,
    maxInferenceRpm: 180,
    maxApiKeys: 15,
    freeFirstOnly: false,
    notes: 'Higher quotas for active fine-tuning and multi-agent evaluations.',
  },
  {
    id: 'Team',
    label: 'Team',
    storageQuotaGb: 250,
    maxWorkspaces: 30,
    maxMembers: 25,
    maxActiveJobs: 50,
    maxConcurrentTasks: 16,
    maxInferenceRpm: 400,
    maxApiKeys: 40,
    freeFirstOnly: false,
    notes: 'Shared organization repositories, knowledge bases, and role-based permissions.',
  },
  {
    id: 'Enterprise',
    label: 'Enterprise',
    storageQuotaGb: 1000,
    maxWorkspaces: 100,
    maxMembers: 250,
    maxActiveJobs: 200,
    maxConcurrentTasks: 64,
    maxInferenceRpm: 1200,
    maxApiKeys: 150,
    freeFirstOnly: false,
    notes: 'Custom self-hosted / dedicated infrastructure quotas.',
  },
];

export const DEFAULT_NOTIFICATION_PREFS: NotificationPreferences = {
  inAppEnabled: true,
  emailEnabled: false,
  trainingComplete: true,
  trainingFailed: true,
  artifactImport: true,
  deploymentStatus: true,
  workflowCompletion: true,
  securityAlerts: true,
};

export function ensureDefaultOpsState(db: StudioDatabase): void {
  if (!db.planQuotas || db.planQuotas.length === 0) {
    db.planQuotas = DEFAULT_PLAN_QUOTAS.map((p) => ({ ...p }));
  }
  if (!db.organizations || db.organizations.length === 0) {
    const owner = db.teamMembers.find((m) => m.role === 'Owner') || db.teamMembers[0];
    db.organizations = [
      {
        id: 'org-default',
        name: 'Primary Research Organization',
        slug: 'primary-research',
        plan: 'Free',
        status: 'Active',
        ownerEmail: owner?.email || 'owner@unsloth.local',
        workspaceIds: db.projects.map((p) => p.id),
        storageUsedMb: 0,
        createdAt: new Date().toISOString(),
      },
    ];
  }
  if (!db.storageObjects) db.storageObjects = [];
  if (!db.queueJobs) db.queueJobs = [];
  if (!db.backupSnapshots) db.backupSnapshots = [];
  if (!db.announcements) db.announcements = [];
  if (!db.suspendedMemberIds) db.suspendedMemberIds = [];
  if (!db.systemErrors) db.systemErrors = [];
  if (!db.notificationPrefs) db.notificationPrefs = { ...DEFAULT_NOTIFICATION_PREFS };
}

export function enforceOrgQuota(params: {
  org: OrganizationRecord;
  plan: PlanQuotaConfig;
  currentActiveJobs: number;
  currentStorageBytes: number;
  incomingBytes?: number;
  requestPaidResource?: boolean;
  paidConfirmed?: boolean;
}): { allowed: boolean; reason?: string } {
  if (params.org.status === 'Suspended') {
    return { allowed: false, reason: 'Organization is suspended.' };
  }
  if (params.requestPaidResource && !params.paidConfirmed) {
    return {
      allowed: false,
      reason: 'Explicit user confirmation is required before starting any paid compute resource.',
    };
  }
  if (params.incomingBytes && params.incomingBytes > 0) {
    const limitBytes = params.plan.storageQuotaGb * 1024 ** 3;
    if (params.currentStorageBytes + params.incomingBytes > limitBytes) {
      return {
        allowed: false,
        reason: `Storage quota exceeded (${params.plan.storageQuotaGb} GB limit for plan ${params.plan.id}).`,
      };
    }
  } else if (params.currentActiveJobs >= params.plan.maxActiveJobs) {
    return {
      allowed: false,
      reason: `Active job quota reached (${params.plan.maxActiveJobs} max for plan ${params.plan.id}).`,
    };
  }
  return { allowed: true };
}

// ---------- Storage Object Metadata & Validation ----------
export function computeSha256(content: string | Buffer): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

export function createStorageObjectRecord(params: {
  orgId: string;
  workspaceId: string;
  category: StorageObjectRecord['category'];
  backend: StorageObjectRecord['backend'];
  name: string;
  version: string;
  content: string | Buffer;
  downloadPermission?: StorageObjectRecord['downloadPermission'];
}): StorageObjectRecord {
  const safeName = params.name.replace(/[/\\:*?"<>|]/g, '_').slice(0, 120);
  const sizeBytes = Buffer.isBuffer(params.content)
    ? params.content.byteLength
    : Buffer.byteLength(params.content, 'utf8');
  return {
    id: `sobj-${crypto.randomBytes(4).toString('hex')}`,
    orgId: params.orgId,
    workspaceId: params.workspaceId,
    category: params.category,
    backend: params.backend,
    name: safeName,
    version: params.version || 'v1.0.0',
    sizeBytes,
    sha256: computeSha256(params.content),
    downloadPermission: params.downloadPermission || 'org-private',
    createdAt: new Date().toISOString(),
  };
}

// ---------- Asynchronous Job Queue with Backoff, DLQ & Idempotency ----------
export function enqueueJob(
  existingJobs: QueueJobRecord[],
  params: {
    orgId: string;
    userId: string;
    category: QueueJobCategory;
    priority?: 'Low' | 'Normal' | 'High';
    idempotencyKey?: string;
    idempotent?: boolean;
    maxRetries?: number;
    timeoutSec?: number;
    payloadSummary: string;
  }
): { job: QueueJobRecord; deduplicated: boolean } {
  const key = (params.idempotencyKey || crypto.randomBytes(8).toString('hex')).slice(0, 96);
  const duplicate = existingJobs.find(
    (j) =>
      j.orgId === params.orgId &&
      j.idempotencyKey === key &&
      j.state !== 'FAILED' &&
      j.state !== 'CANCELLED'
  );
  if (duplicate) {
    return { job: duplicate, deduplicated: true };
  }
  const now = new Date().toISOString();
  const isIdempotent = params.idempotent ?? !['training_orchestration', 'model_download'].includes(params.category);
  const job: QueueJobRecord = {
    id: `qjob-${crypto.randomBytes(4).toString('hex')}`,
    orgId: params.orgId,
    userId: params.userId,
    category: params.category,
    priority: params.priority || 'Normal',
    state: 'QUEUED',
    idempotencyKey: key,
    idempotent: isIdempotent,
    attempts: 0,
    maxRetries: isIdempotent ? Math.min(5, Math.max(0, params.maxRetries ?? 3)) : 0,
    backoffMs: 1000,
    timeoutSec: Math.min(3600, Math.max(10, params.timeoutSec ?? 120)),
    payloadSummary: params.payloadSummary.slice(0, 240),
    createdAt: now,
    updatedAt: now,
  };
  return { job, deduplicated: false };
}

export function recordJobFailure(job: QueueJobRecord, diagnosticError: string): QueueJobRecord {
  const now = Date.now();
  const attempts = job.attempts + 1;
  const safeError = redactObservabilitySecrets(diagnosticError).slice(0, 500);
  // Never auto-retry non-idempotent operations without safeguards
  if (job.idempotent && attempts <= job.maxRetries) {
    const backoffMs = Math.min(60000, 1000 * 2 ** (attempts - 1));
    return {
      ...job,
      attempts,
      state: 'RETRYING',
      backoffMs,
      nextRetryAt: new Date(now + backoffMs).toISOString(),
      diagnosticError: safeError,
      updatedAt: new Date(now).toISOString(),
    };
  }
  return {
    ...job,
    attempts,
    state: attempts > job.maxRetries && job.idempotent ? 'DEAD_LETTER' : 'FAILED',
    nextRetryAt: undefined,
    diagnosticError: safeError,
    updatedAt: new Date(now).toISOString(),
  };
}

// ---------- Observability Secret Redaction ----------
const SECRET_PATTERNS = [
  /sk-[A-Za-z0-9_-]{12,}/g,
  /hf_[A-Za-z0-9]{12,}/g,
  /ucs_live_[A-Za-z0-9_-]{12,}/g,
  /Bearer\s+[A-Za-z0-9._-]{12,}/gi,
  /(api[_-]?key|secret|password|token)\s*[:=]\s*["']?[^\s"',}]{8,}["']?/gi,
];

export function redactObservabilitySecrets(input: string): string {
  let out = input;
  for (const re of SECRET_PATTERNS) {
    out = out.replace(re, '[REDACTED]');
  }
  return out;
}

// ---------- Verified Backup & Recovery ----------
const BACKUP_DIR = path.resolve(process.cwd(), '.data', 'backups');

export function createVerifiedBackupSnapshot(
  db: StudioDatabase,
  scope: BackupSnapshotRecord['scope'] = 'full-metadata'
): BackupSnapshotRecord {
  fs.mkdirSync(BACKUP_DIR, { recursive: true });
  const id = `bkp-${crypto.randomBytes(4).toString('hex')}`;
  const fileName = `${id}-${scope}.json`;
  const filePath = path.join(BACKUP_DIR, fileName);

  // Never include plaintext or encrypted secrets vault in downloadable/portable backups
  const payload =
    scope === 'config'
      ? {
          retentionPolicy: db.retentionPolicy,
          planQuotas: db.planQuotas || [],
          announcements: db.announcements || [],
          notificationPrefs: db.notificationPrefs,
        }
      : scope === 'artifact-manifest'
        ? {
            checkpoints: db.checkpoints,
            registeredModels: db.registeredModels,
            storageObjects: db.storageObjects || [],
          }
        : {
            projects: db.projects,
            datasetsCount: db.datasets.length,
            jobsCount: db.jobs.length,
            checkpoints: db.checkpoints,
            registeredModels: db.registeredModels,
            agents: db.agents,
            organizations: db.organizations || [],
            storageObjects: db.storageObjects || [],
            planQuotas: db.planQuotas || [],
          };

  const serialized = JSON.stringify(
    {
      schema: 'ucs.backup/v1',
      backupId: id,
      scope,
      createdAt: new Date().toISOString(),
      payload,
    },
    null,
    2
  );
  fs.writeFileSync(filePath, serialized, 'utf8');
  const checksumSha256 = computeSha256(serialized);
  const sizeBytes = Buffer.byteLength(serialized, 'utf8');

  const itemCounts: Record<string, number> = {};
  for (const [k, v] of Object.entries(payload)) {
    itemCounts[k] = Array.isArray(v) ? v.length : typeof v === 'number' ? v : 1;
  }

  // Immediately verify written file integrity by re-reading and comparing SHA-256
  const check = verifyBackupFile(fileName, checksumSha256);

  return {
    id,
    scope,
    checksumSha256,
    sizeBytes,
    itemCounts,
    verified: check.verified,
    verifiedAt: check.verified ? new Date().toISOString() : undefined,
    fileName,
    createdAt: new Date().toISOString(),
  };
}

export function verifyBackupFile(
  fileName: string,
  expectedSha256: string
): { verified: boolean; actualSha256?: string; reason?: string } {
  // Prevent path traversal
  if (!/^[a-zA-Z0-9._-]+\.json$/.test(fileName)) {
    return { verified: false, reason: 'Invalid backup filename.' };
  }
  const fullPath = path.join(BACKUP_DIR, fileName);
  if (!fs.existsSync(fullPath)) {
    return { verified: false, reason: 'Backup file missing from storage.' };
  }
  const content = fs.readFileSync(fullPath, 'utf8');
  const actualSha256 = computeSha256(content);
  if (actualSha256 !== expectedSha256) {
    return { verified: false, actualSha256, reason: 'SHA-256 checksum mismatch.' };
  }
  try {
    const parsed = JSON.parse(content) as { schema?: string };
    if (parsed.schema !== 'ucs.backup/v1') {
      return { verified: false, actualSha256, reason: 'Unexpected backup schema.' };
    }
    return { verified: true, actualSha256 };
  } catch {
    return { verified: false, actualSha256, reason: 'Backup JSON corrupted.' };
  }
}

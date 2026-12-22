import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Archive,
  Bell,
  Building2,
  Cpu,
  HardDrive,
  ListChecks,
  RefreshCw,
  ShieldCheck,
  Trash2,
  UserPlus,
} from 'lucide-react';
import type {
  AuditLogEntry,
  BackupSnapshotRecord,
  ComputeProviderSpec,
  NotificationPreferences,
  OrganizationRecord,
  PlanQuotaConfig,
  PlatformAnnouncement,
  QueueJobCategory,
  QueueJobRecord,
  StorageObjectRecord,
  SubscriptionPlanId,
  TeamMember,
  TeamRole,
} from '../../types';

interface TeamAdminViewProps {
  members: TeamMember[];
  onRefresh: () => void;
}

type AdminTab = 'overview' | 'tenants' | 'providers' | 'storage-quotas' | 'queue' | 'backups-comms';

interface OpsOverview {
  metrics: {
    totalUsers: number;
    activeUsers: number;
    suspendedUsers: number;
    organizations: number;
    workspaces: number;
    trainingJobs: number;
    runningDeployments: number;
    totalDeployments: number;
    failedJobs: number;
    storageConsumptionMb: number;
    computeConsumption: string;
    apiRequestsCount: number;
  };
  system: {
    status: string;
    uptimeSec: number;
    services: Record<string, { status: string; detail: string }>;
    host: { cpuCores: number; loadAvg1m: number; totalRamGb: number; usedRamGb: number; gpuUtilization: string };
    privacyNote: string;
  };
  suspendedMemberIds: string[];
  auditLogs: AuditLogEntry[];
}

const ROLES: TeamRole[] = ['Owner', 'Administrator', 'Developer', 'Researcher', 'Viewer'];
const PLANS: SubscriptionPlanId[] = ['Free', 'Individual', 'Pro', 'Team', 'Enterprise'];
const QUEUE_CATS: QueueJobCategory[] = [
  'document_processing',
  'dataset_processing',
  'notebook_generation',
  'training_orchestration',
  'model_download',
  'model_evaluation',
  'inference',
  'artifact_validation',
  'agent_execution',
  'workflow_execution',
];

export const TeamAdminView: React.FC<TeamAdminViewProps> = ({ members, onRefresh }) => {
  const [tab, setTab] = useState<AdminTab>('overview');
  const [overview, setOverview] = useState<OpsOverview | null>(null);
  const [orgs, setOrgs] = useState<OrganizationRecord[]>([]);
  const [plans, setPlans] = useState<PlanQuotaConfig[]>([]);
  const [providers, setProviders] = useState<ComputeProviderSpec[]>([]);
  const [storageObjects, setStorageObjects] = useState<StorageObjectRecord[]>([]);
  const [queueJobs, setQueueJobs] = useState<QueueJobRecord[]>([]);
  const [backups, setBackups] = useState<BackupSnapshotRecord[]>([]);
  const [announcements, setAnnouncements] = useState<PlatformAnnouncement[]>([]);
  const [prefs, setPrefs] = useState<NotificationPreferences | null>(null);
  const [banner, setBanner] = useState<string | null>(null);

  // Forms
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [role, setRole] = useState<TeamRole>('Developer');
  const [orgName, setOrgName] = useState('');
  const [orgPlan, setOrgPlan] = useState<SubscriptionPlanId>('Free');
  const [qCategory, setQCategory] = useState<QueueJobCategory>('dataset_processing');
  const [qSummary, setQSummary] = useState('Validate dataset JSONL schema');
  const [qKey, setQKey] = useState('');
  const [annTitle, setAnnTitle] = useState('');
  const [annMsg, setAnnMsg] = useState('');

  const loadAll = useCallback(async () => {
    const [ov, og, pr, st, qj, bk, an, pf] = await Promise.all([
      fetch('/api/ops/overview').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/organizations').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/providers').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/storage-objects').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/queue').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/backups').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/announcements').then((r) => (r.ok ? r.json() : null)),
      fetch('/api/ops/notification-prefs').then((r) => (r.ok ? r.json() : null)),
    ]);
    if (ov) setOverview(ov);
    if (og) {
      setOrgs(og.organizations || []);
      setPlans(og.plans || []);
    }
    if (pr) setProviders(pr.providers || []);
    if (st) setStorageObjects(st.objects || []);
    if (qj) setQueueJobs(qj.jobs || []);
    if (bk) setBackups(bk.backups || []);
    if (an) setAnnouncements(an.announcements || []);
    if (pf) setPrefs(pf);
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll, members.length]);

  const suspendedSet = new Set(overview?.suspendedMemberIds || []);

  const flash = (msg: string) => {
    setBanner(msg);
    setTimeout(() => setBanner(null), 4000);
  };

  async function inviteMember(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim() || !email.trim()) return;
    const res = await fetch('/api/team/members', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: name.trim(), email: email.trim(), role, workspaceType: 'Team' }),
    });
    if (res.ok) {
      setName('');
      setEmail('');
      onRefresh();
      loadAll();
      flash('Member added and logged in audit trail.');
    }
  }

  async function toggleSuspendMember(id: string, currentlySuspended: boolean) {
    const res = await fetch(`/api/ops/members/${id}/suspend`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ suspended: !currentlySuspended }),
    });
    if (res.ok) {
      loadAll();
      flash(currentlySuspended ? 'Member reactivated.' : 'Member suspended.');
    }
  }

  async function changeMemberRole(id: string, newRole: TeamRole) {
    const res = await fetch(`/api/ops/members/${id}/role`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role: newRole }),
    });
    if (res.ok) {
      onRefresh();
      loadAll();
      flash(`Role updated to ${newRole}.`);
    }
  }

  async function createOrg(e: React.FormEvent) {
    e.preventDefault();
    if (!orgName.trim()) return;
    const res = await fetch('/api/ops/organizations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: orgName.trim(), plan: orgPlan }),
    });
    if (res.ok) {
      setOrgName('');
      loadAll();
      flash('Isolated organization created.');
    }
  }

  async function updateOrg(id: string, patch: { plan?: SubscriptionPlanId; status?: 'Active' | 'Suspended' }) {
    const res = await fetch(`/api/ops/organizations/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (res.ok) loadAll();
  }

  async function savePlanQuota(plan: PlanQuotaConfig) {
    const res = await fetch(`/api/ops/quotas/${plan.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(plan),
    });
    if (res.ok) {
      loadAll();
      flash(`${plan.id} quota updated.`);
    }
  }

  async function submitQueueJob(e: React.FormEvent) {
    e.preventDefault();
    const res = await fetch('/api/ops/queue', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: qCategory,
        payloadSummary: qSummary,
        idempotencyKey: qKey.trim() || undefined,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      flash(data.error || 'Failed to enqueue job.');
      return;
    }
    loadAll();
    flash(data.deduplicated ? 'Idempotency key matched existing active job.' : 'Job enqueued.');
  }

  async function triggerBackup(scope: BackupSnapshotRecord['scope']) {
    const res = await fetch('/api/ops/backups', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scope }),
    });
    if (res.ok) {
      const snap = (await res.json()) as BackupSnapshotRecord;
      loadAll();
      flash(snap.verified ? `Backup ${snap.id} created & SHA-256 verified.` : `Backup ${snap.id} failed verification!`);
    }
  }

  async function verifyBackup(id: string) {
    const res = await fetch(`/api/ops/backups/${id}/verify`, { method: 'POST' });
    if (res.ok) {
      const data = (await res.json()) as { verification: { verified: boolean } };
      loadAll();
      flash(data.verification.verified ? 'Backup integrity verified (SHA-256 match).' : 'Backup verification failed!');
    }
  }

  async function postAnnouncement(e: React.FormEvent) {
    e.preventDefault();
    if (!annTitle.trim() || !annMsg.trim()) return;
    const res = await fetch('/api/ops/announcements', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: annTitle.trim(), message: annMsg.trim(), severity: 'info' }),
    });
    if (res.ok) {
      setAnnTitle('');
      setAnnMsg('');
      loadAll();
      flash('Platform announcement published.');
    }
  }

  async function updatePref(key: keyof NotificationPreferences, value: boolean) {
    if (!prefs) return;
    const next = { ...prefs, [key]: value };
    setPrefs(next);
    await fetch('/api/ops/notification-prefs', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(next),
    });
  }

  const tabs: { id: AdminTab; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Overview & Health', icon: <Activity className="w-3.5 h-3.5" /> },
    { id: 'tenants', label: 'Orgs & Members', icon: <Building2 className="w-3.5 h-3.5" /> },
    { id: 'providers', label: 'Compute Providers', icon: <Cpu className="w-3.5 h-3.5" /> },
    { id: 'storage-quotas', label: 'Storage & Quotas', icon: <HardDrive className="w-3.5 h-3.5" /> },
    { id: 'queue', label: 'Job Queue & DLQ', icon: <ListChecks className="w-3.5 h-3.5" /> },
    { id: 'backups-comms', label: 'Backups & Comms', icon: <Archive className="w-3.5 h-3.5" /> },
  ];

  const statusTone = (st: string) =>
    st === 'healthy' || st === 'Verified' || st === 'Active' || st === 'ok'
      ? 'text-emerald-600 dark:text-emerald-400'
      : st === 'degraded' || st === 'Not Verified' || st === 'RETRYING'
        ? 'text-amber-600 dark:text-amber-400'
        : 'text-slate-500 dark:text-slate-400';

  return (
    <div className="max-w-[1440px] mx-auto space-y-5">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-emerald-500" />
            <span>Team Workspaces & Platform Operations</span>
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Multi-tenant RBAC, honest compute capabilities, configurable free-first quotas, job queue, verified backups, and redacted audit trail.
          </p>
        </div>
        <button
          onClick={() => {
            onRefresh();
            loadAll();
          }}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-white/[0.04] self-start lg:self-auto"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Refresh</span>
        </button>
      </div>

      <div className="flex flex-wrap gap-1.5 border-b border-slate-200 dark:border-white/[0.08] pb-2">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
              tab === t.id
                ? 'bg-emerald-600 text-white'
                : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.05]'
            }`}
          >
            {t.icon}
            <span>{t.label}</span>
          </button>
        ))}
      </div>

      {banner && (
        <div className="p-2.5 rounded-md bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/25 text-xs text-emerald-800 dark:text-emerald-200">
          {banner}
        </div>
      )}

      {tab === 'overview' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {[
              { label: 'Users (Active)', val: overview ? `${overview.metrics.activeUsers}/${overview.metrics.totalUsers}` : '—' },
              { label: 'Organizations', val: overview?.metrics.organizations ?? '—' },
              { label: 'Workspaces', val: overview?.metrics.workspaces ?? '—' },
              { label: 'Training Jobs', val: overview?.metrics.trainingJobs ?? '—' },
              { label: 'READY Deployments', val: overview ? `${overview.metrics.runningDeployments}/${overview.metrics.totalDeployments}` : '—' },
              { label: 'Failed / DLQ', val: overview?.metrics.failedJobs ?? '—' },
              { label: 'Storage Used (MB)', val: overview?.metrics.storageConsumptionMb ?? '—' },
              { label: 'API Requests', val: overview?.metrics.apiRequestsCount ?? '—' },
              { label: 'CPU Cores', val: overview?.system.host.cpuCores ?? '—' },
              { label: 'RAM Used / Total', val: overview ? `${overview.system.host.usedRamGb}/${overview.system.host.totalRamGb} GB` : '—' },
              { label: 'GPU Telemetry', val: overview?.system.host.gpuUtilization ?? 'Not available' },
              { label: 'System Status', val: overview?.system.status ?? '—' },
            ].map((item) => (
              <div key={item.label} className="p-3 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
                <div className="text-[11px] text-slate-500">{item.label}</div>
                <div className="text-sm font-display font-bold tabular-nums text-slate-900 dark:text-white mt-0.5 truncate">
                  {item.val}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <section className="lg:col-span-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
                <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Service Availability</h2>
                <span className="text-[11px] font-mono text-slate-500">/health · /ready · /api/v1/system/status</span>
              </div>
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {Object.entries(overview?.system.services || {}).map(([key, svc]) => (
                  <div key={key} className="px-4 py-2.5 flex items-start justify-between gap-3">
                    <div>
                      <div className="font-mono font-medium text-slate-900 dark:text-slate-100">{key}</div>
                      <div className="text-[11px] text-slate-500">{svc.detail}</div>
                    </div>
                    <span className={`font-mono text-[11px] font-semibold uppercase ${statusTone(svc.status)}`}>
                      {svc.status}
                    </span>
                  </div>
                ))}
              </div>
            </section>

            <section className="lg:col-span-7 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
                <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Redacted Audit Log</h2>
                <span className="text-[11px] text-slate-500">Secrets scrubbed automatically</span>
              </div>
              <div className="overflow-x-auto max-h-[340px]">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500 sticky top-0">
                    <tr className="text-left">
                      <th className="py-2 px-3 font-medium">Time</th>
                      <th className="py-2 px-3 font-medium">Actor</th>
                      <th className="py-2 px-3 font-medium">Action</th>
                      <th className="py-2 px-3 font-medium">Target</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
                    {(overview?.auditLogs || []).map((log) => (
                      <tr key={log.id}>
                        <td className="py-2 px-3 font-mono text-[11px] text-slate-500 whitespace-nowrap">
                          {new Date(log.createdAt).toLocaleTimeString()}
                        </td>
                        <td className="py-2 px-3 text-slate-700 dark:text-slate-300">{log.actor}</td>
                        <td className="py-2 px-3 font-mono text-[11px] text-emerald-600 dark:text-emerald-400">{log.action}</td>
                        <td className="py-2 px-3 text-slate-700 dark:text-slate-300 truncate max-w-[260px]">{log.target}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </div>
      )}

      {tab === 'tenants' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-8 space-y-4">
            <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
                <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Isolated Organizations</h2>
                <span className="text-xs font-mono text-slate-500">{orgs.length} tenant(s)</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500">
                    <tr className="text-left">
                      <th className="py-2 px-4">Organization</th>
                      <th className="py-2 px-3">Plan</th>
                      <th className="py-2 px-3">Status</th>
                      <th className="py-2 px-4 text-right">Controls</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
                    {orgs.map((o) => (
                      <tr key={o.id}>
                        <td className="py-2.5 px-4">
                          <div className="font-medium text-slate-900 dark:text-slate-100">{o.name}</div>
                          <div className="text-[11px] font-mono text-slate-500">{o.slug} · {o.workspaceIds.length} workspace(s)</div>
                        </td>
                        <td className="py-2.5 px-3">
                          <select
                            value={o.plan}
                            onChange={(e) => updateOrg(o.id, { plan: e.target.value as SubscriptionPlanId })}
                            className="px-2 py-1 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
                          >
                            {PLANS.map((p) => (
                              <option key={p} value={p}>{p}</option>
                            ))}
                          </select>
                        </td>
                        <td className={`py-2.5 px-3 font-medium ${statusTone(o.status)}`}>{o.status}</td>
                        <td className="py-2.5 px-4 text-right">
                          <button
                            onClick={() => updateOrg(o.id, { status: o.status === 'Active' ? 'Suspended' : 'Active' })}
                            className="text-[11px] font-medium text-slate-600 dark:text-slate-300 hover:underline"
                          >
                            {o.status === 'Active' ? 'Suspend' : 'Activate'}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08]">
                <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Users & RBAC Permissions</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500">
                    <tr className="text-left">
                      <th className="py-2 px-4">Member</th>
                      <th className="py-2 px-3">Role</th>
                      <th className="py-2 px-3">Status</th>
                      <th className="py-2 px-4 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
                    {members.map((m) => {
                      const isSusp = suspendedSet.has(m.id);
                      return (
                        <tr key={m.id}>
                          <td className="py-2.5 px-4">
                            <div className="font-medium text-slate-900 dark:text-slate-100">{m.name}</div>
                            <div className="text-[11px] font-mono text-slate-500">{m.email}</div>
                          </td>
                          <td className="py-2.5 px-3">
                            {m.role === 'Owner' ? (
                              <span className="font-medium text-emerald-600 dark:text-emerald-400">Owner</span>
                            ) : (
                              <select
                                value={m.role}
                                onChange={(e) => changeMemberRole(m.id, e.target.value as TeamRole)}
                                className="px-2 py-1 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
                              >
                                {ROLES.filter((r) => r !== 'Owner').map((r) => (
                                  <option key={r} value={r}>{r}</option>
                                ))}
                              </select>
                            )}
                          </td>
                          <td className={`py-2.5 px-3 text-[11px] font-medium ${isSusp ? 'text-rose-500' : 'text-emerald-600 dark:text-emerald-400'}`}>
                            {isSusp ? 'Suspended' : 'Active'}
                          </td>
                          <td className="py-2.5 px-4 text-right space-x-2">
                            {m.role !== 'Owner' && (
                              <>
                                <button
                                  onClick={() => toggleSuspendMember(m.id, isSusp)}
                                  className="text-[11px] text-amber-600 dark:text-amber-400 hover:underline"
                                >
                                  {isSusp ? 'Reactivate' : 'Suspend'}
                                </button>
                                <button
                                  onClick={async () => {
                                    await fetch(`/api/team/members/${m.id}`, { method: 'DELETE' });
                                    onRefresh();
                                    loadAll();
                                  }}
                                  className="p-1 text-slate-400 hover:text-rose-500"
                                  title="Remove member"
                                >
                                  <Trash2 className="w-3.5 h-3.5 inline" />
                                </button>
                              </>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          <div className="lg:col-span-4 space-y-4">
            <form onSubmit={createOrg} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
              <div className="text-sm font-display font-semibold text-slate-900 dark:text-white">Create Organization</div>
              <input
                required
                value={orgName}
                onChange={(e) => setOrgName(e.target.value)}
                placeholder="Econometrics Lab"
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
              <select
                value={orgPlan}
                onChange={(e) => setOrgPlan(e.target.value as SubscriptionPlanId)}
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              >
                {PLANS.map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
              <button type="submit" className="w-full py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium">
                Create Isolated Tenant
              </button>
            </form>

            <form onSubmit={inviteMember} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
              <div className="flex items-center gap-2 text-sm font-display font-semibold text-slate-900 dark:text-white">
                <UserPlus className="w-4 h-4 text-emerald-500" />
                <span>Invite Collaborator</span>
              </div>
              <input
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Dr. Amina Khalid"
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
              <input
                required
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="amina@research.org"
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
              <select
                value={role}
                onChange={(e) => setRole(e.target.value as TeamRole)}
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              >
                {ROLES.filter((r) => r !== 'Owner').map((r) => (
                  <option key={r} value={r}>{r}</option>
                ))}
              </select>
              <button type="submit" className="w-full py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium">
                Add to Workspace
              </button>
            </form>
          </div>
        </div>
      )}

      {tab === 'providers' && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {providers.map((p) => (
            <div key={p.id} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2.5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-sm font-display font-semibold text-slate-900 dark:text-white">{p.name}</div>
                  <div className="text-[11px] font-mono text-slate-500">{p.integrationMode}</div>
                </div>
                <span className={`text-[11px] font-mono font-semibold ${statusTone(p.verificationStatus)}`}>
                  {p.verificationStatus}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono text-slate-600 dark:text-slate-300">
                <div>GPU: {p.capabilities.gpuAvailable ? 'Yes' : 'No'}</div>
                <div>VRAM: {p.capabilities.gpuMemoryMb ? `${p.capabilities.gpuMemoryMb} MB` : 'Not available'}</div>
                <div>Training: {p.capabilities.supportsTraining ? 'Yes' : 'No'}</div>
                <div>Inference: {p.capabilities.supportsInference ? 'Yes' : 'No'}</div>
                <div>Remote Exec: {p.capabilities.remoteExecution ? 'Yes' : 'No'}</div>
                <div>Paid Gate: {p.paidConfirmationRequired ? 'Confirm req.' : 'Free'}</div>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">{p.limitsNote}</p>
            </div>
          ))}
        </div>
      )}

      {tab === 'storage-quotas' && (
        <div className="space-y-4">
          <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Configurable Plan Quotas</h2>
              <span className="text-[11px] text-slate-500">No hardcoded commercial prices · Free-first compute preserved</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 dark:bg-white/[0.03] text-slate-500">
                  <tr className="text-left">
                    <th className="py-2 px-4">Plan</th>
                    <th className="py-2 px-3">Storage (GB)</th>
                    <th className="py-2 px-3">Max Jobs</th>
                    <th className="py-2 px-3">Max RPM</th>
                    <th className="py-2 px-3">API Keys</th>
                    <th className="py-2 px-4 text-right">Save</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-white/[0.06]">
                  {plans.map((p, idx) => (
                    <tr key={p.id}>
                      <td className="py-2 px-4">
                        <div className="font-medium text-slate-900 dark:text-slate-100">{p.id}</div>
                        <div className="text-[11px] text-slate-500">{p.label}</div>
                      </td>
                      <td className="py-2 px-3">
                        <input
                          type="number"
                          value={p.storageQuotaGb}
                          onChange={(e) => {
                            const copy = [...plans];
                            copy[idx] = { ...p, storageQuotaGb: Number(e.target.value) };
                            setPlans(copy);
                          }}
                          className="w-20 px-2 py-1 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1] font-mono"
                        />
                      </td>
                      <td className="py-2 px-3">
                        <input
                          type="number"
                          value={p.maxActiveJobs}
                          onChange={(e) => {
                            const copy = [...plans];
                            copy[idx] = { ...p, maxActiveJobs: Number(e.target.value) };
                            setPlans(copy);
                          }}
                          className="w-16 px-2 py-1 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1] font-mono"
                        />
                      </td>
                      <td className="py-2 px-3">
                        <input
                          type="number"
                          value={p.maxInferenceRpm}
                          onChange={(e) => {
                            const copy = [...plans];
                            copy[idx] = { ...p, maxInferenceRpm: Number(e.target.value) };
                            setPlans(copy);
                          }}
                          className="w-16 px-2 py-1 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1] font-mono"
                        />
                      </td>
                      <td className="py-2 px-3">
                        <input
                          type="number"
                          value={p.maxApiKeys}
                          onChange={(e) => {
                            const copy = [...plans];
                            copy[idx] = { ...p, maxApiKeys: Number(e.target.value) };
                            setPlans(copy);
                          }}
                          className="w-16 px-2 py-1 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1] font-mono"
                        />
                      </td>
                      <td className="py-2 px-4 text-right">
                        <button
                          onClick={() => savePlanQuota(p)}
                          className="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-medium"
                        >
                          Update
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Storage Objects (Versioned + SHA-256)</h2>
              <span className="text-xs font-mono text-slate-500">{storageObjects.length} object(s)</span>
            </div>
            {storageObjects.length === 0 ? (
              <div className="p-4 text-xs text-slate-500">No versioned storage objects registered yet. Metadata targets PostgreSQL with S3-compatible object storage in Docker Compose.</div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {storageObjects.map((o) => (
                  <div key={o.id} className="px-4 py-2.5 flex items-center justify-between gap-3">
                    <div>
                      <div className="font-medium text-slate-900 dark:text-slate-100">{o.name} ({o.version})</div>
                      <div className="text-[11px] font-mono text-slate-500">{o.backend} · {o.category} · sha256:{o.sha256.slice(0, 12)}…</div>
                    </div>
                    <button
                      onClick={async () => {
                        await fetch(`/api/ops/storage-objects/${o.id}`, { method: 'DELETE' });
                        loadAll();
                      }}
                      className="p-1 text-slate-400 hover:text-rose-500"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {tab === 'queue' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <form onSubmit={submitQueueJob} className="lg:col-span-4 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3 h-fit">
            <div className="text-sm font-display font-semibold text-slate-900 dark:text-white">Enqueue Async Job</div>
            <select
              value={qCategory}
              onChange={(e) => setQCategory(e.target.value as QueueJobCategory)}
              className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
            >
              {QUEUE_CATS.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <input
              value={qSummary}
              onChange={(e) => setQSummary(e.target.value)}
              placeholder="Job summary"
              className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
            />
            <input
              value={qKey}
              onChange={(e) => setQKey(e.target.value)}
              placeholder="Optional idempotency key"
              className="w-full px-2.5 py-1.5 text-xs font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
            />
            <button type="submit" className="w-full py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium">
              Enqueue Job
            </button>
          </form>

          <section className="lg:col-span-8 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Queue & Dead-Letter Monitor</h2>
              <span className="text-xs font-mono text-slate-500">{queueJobs.length} job(s)</span>
            </div>
            {queueJobs.length === 0 ? (
              <div className="p-4 text-xs text-slate-500">Queue is empty. Non-idempotent operations (training/downloads) never auto-retry without safeguards.</div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {queueJobs.map((j) => (
                  <div key={j.id} className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-mono font-medium text-slate-900 dark:text-slate-100">
                        {j.category} · <span className={statusTone(j.state)}>{j.state}</span>
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {j.payloadSummary} · attempts {j.attempts}/{j.maxRetries} · {j.idempotent ? 'idempotent' : 'non-idempotent'}
                      </div>
                      {j.diagnosticError && <div className="text-[11px] text-rose-500 font-mono mt-0.5">{j.diagnosticError}</div>}
                    </div>
                    {j.state !== 'CANCELLED' && j.state !== 'DEAD_LETTER' && (
                      <div className="flex items-center gap-2">
                        <button
                          onClick={async () => {
                            await fetch(`/api/ops/queue/${j.id}/cancel`, { method: 'POST' });
                            loadAll();
                          }}
                          className="text-[11px] text-slate-500 hover:text-rose-500"
                        >
                          Cancel
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {tab === 'backups-comms' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <section className="lg:col-span-6 p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-white">Verified Backups (SHA-256)</h2>
              <div className="flex gap-1.5">
                <button
                  onClick={() => triggerBackup('full-metadata')}
                  className="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-medium"
                >
                  Full Snapshot
                </button>
                <button
                  onClick={() => triggerBackup('config')}
                  className="px-2.5 py-1 rounded border border-slate-200 dark:border-white/[0.1] text-[11px] font-medium"
                >
                  Config Backup
                </button>
              </div>
            </div>
            {backups.length === 0 ? (
              <div className="text-xs text-slate-500">No snapshots yet. Secrets vault entries are excluded from backup payloads.</div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {backups.map((b) => (
                  <div key={b.id} className="py-2 flex items-center justify-between gap-2">
                    <div>
                      <div className="font-mono font-medium text-slate-900 dark:text-slate-100">
                        {b.id} · {b.scope}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500">
                        {(b.sizeBytes / 1024).toFixed(1)} KB · sha256:{b.checksumSha256.slice(0, 12)}… ·{' '}
                        <span className={b.verified ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-500'}>
                          {b.verified ? 'VERIFIED' : 'UNVERIFIED'}
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => verifyBackup(b.id)}
                      className="text-[11px] font-medium text-emerald-600 dark:text-emerald-400 hover:underline"
                    >
                      Re-verify
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="lg:col-span-6 space-y-4">
            <form onSubmit={postAnnouncement} className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2.5">
              <div className="flex items-center gap-2 text-sm font-display font-semibold text-slate-900 dark:text-white">
                <Bell className="w-4 h-4 text-emerald-500" />
                <span>Platform Announcements</span>
              </div>
              <input
                value={annTitle}
                onChange={(e) => setAnnTitle(e.target.value)}
                placeholder="Announcement title"
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
              <textarea
                rows={2}
                value={annMsg}
                onChange={(e) => setAnnMsg(e.target.value)}
                placeholder="Message for workspace users"
                className="w-full px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.1]"
              />
              <button type="submit" className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium">
                Publish Announcement
              </button>
              {announcements.map((a) => (
                <div key={a.id} className="pt-2 border-t border-slate-200 dark:border-white/[0.06] flex items-start justify-between gap-2 text-xs">
                  <div>
                    <div className="font-medium text-slate-900 dark:text-slate-100">{a.title}</div>
                    <div className="text-[11px] text-slate-500">{a.message}</div>
                  </div>
                  <button
                    onClick={async () => {
                      await fetch(`/api/ops/announcements/${a.id}`, { method: 'DELETE' });
                      loadAll();
                    }}
                    className="p-1 text-slate-400 hover:text-rose-500"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </form>

            {prefs && (
              <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2">
                <div className="text-sm font-display font-semibold text-slate-900 dark:text-white">Notification Preferences</div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  {(Object.keys(prefs) as (keyof NotificationPreferences)[]).map((k) => (
                    <label key={k} className="flex items-center gap-2 text-slate-700 dark:text-slate-300">
                      <input
                        type="checkbox"
                        checked={prefs[k]}
                        onChange={(e) => updatePref(k, e.target.checked)}
                        className="accent-emerald-600"
                      />
                      <span className="font-mono text-[11px]">{k}</span>
                    </label>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
};

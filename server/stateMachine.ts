export type LifecycleState =
  | 'DRAFT'
  | 'VALIDATING'
  | 'READY'
  | 'QUEUED'
  | 'GENERATING_NOTEBOOK'
  | 'WAITING_FOR_COMPUTE'
  | 'RUNNING'
  | 'CHECKPOINTING'
  | 'EVALUATING'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export const ALLOWED_TRANSITIONS: Record<LifecycleState, LifecycleState[]> = {
  DRAFT: ['VALIDATING', 'CANCELLED'],
  VALIDATING: ['READY', 'FAILED', 'CANCELLED'],
  READY: ['QUEUED', 'GENERATING_NOTEBOOK', 'CANCELLED'],
  QUEUED: ['GENERATING_NOTEBOOK', 'WAITING_FOR_COMPUTE', 'CANCELLED'],
  GENERATING_NOTEBOOK: ['WAITING_FOR_COMPUTE', 'FAILED', 'CANCELLED'],
  WAITING_FOR_COMPUTE: ['RUNNING', 'EVALUATING', 'FAILED', 'CANCELLED'],
  RUNNING: ['CHECKPOINTING', 'EVALUATING', 'FAILED', 'CANCELLED'],
  CHECKPOINTING: ['RUNNING', 'EVALUATING', 'FAILED', 'CANCELLED'],
  EVALUATING: ['COMPLETED', 'FAILED', 'CANCELLED'],
  COMPLETED: [],
  FAILED: ['DRAFT', 'QUEUED'],
  CANCELLED: ['DRAFT'],
};

export interface TransitionResult {
  allowed: boolean;
  reason?: string;
}

export function validateTransition(
  from: LifecycleState,
  to: LifecycleState,
  options?: { hasVerifiedArtifact?: boolean }
): TransitionResult {
  if (from === to) return { allowed: true };
  const allowedTargets = ALLOWED_TRANSITIONS[from] || [];
  if (!allowedTargets.includes(to)) {
    return {
      allowed: false,
      reason: `Invalid training lifecycle transition: ${from} -> ${to}. Allowed: ${allowedTargets.join(', ') || 'none'}.`,
    };
  }
  if (to === 'COMPLETED' && !options?.hasVerifiedArtifact) {
    return {
      allowed: false,
      reason: 'A training job cannot be marked COMPLETED without a verified imported training artifact.',
    };
  }
  return { allowed: true };
}

export function mapLegacyStatusToLifecycle(status: string): LifecycleState {
  switch (status) {
    case 'Draft':
      return 'DRAFT';
    case 'Configured':
      return 'READY';
    case 'Notebook Exported':
      return 'WAITING_FOR_COMPUTE';
    case 'Externally Running':
      return 'RUNNING';
    case 'Imported Metrics':
      return 'EVALUATING';
    case 'Completed':
      return 'COMPLETED';
    case 'Failed':
      return 'FAILED';
    case 'Cancelled':
      return 'CANCELLED';
    case 'Interrupted':
      return 'FAILED';
    default:
      return 'DRAFT';
  }
}

export function isSafeArtifactPath(filePath: string): boolean {
  if (!filePath || filePath.length > 260) return false;
  if (filePath.includes('\0')) return false;
  // Reject absolute paths, drive letters, and traversal segments
  if (filePath.startsWith('/') || filePath.startsWith('\\') || /^[a-zA-Z]:/.test(filePath)) {
    return false;
  }
  const segments = filePath.split(/[\\/]+/);
  return segments.every((seg) => seg !== '' && seg !== '.' && seg !== '..');
}

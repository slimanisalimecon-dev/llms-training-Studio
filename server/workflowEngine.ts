export interface WorkflowNodeLike {
  id: string;
  type?: string;
  data?: {
    label?: string;
    nodeType?: string;
    agentId?: string;
    expression?: string;
  };
}

export interface WorkflowEdgeLike {
  id?: string;
  source: string;
  target: string;
  label?: string;
}

export interface WorkflowValidationResult {
  valid: boolean;
  hasCycle: boolean;
  executionOrder: string[];
  parallelGroups: string[][];
  approvalNodeIds: string[];
  maxIterations: number;
  errors: string[];
  warnings: string[];
}

/**
 * Validates a multi-agent workflow graph:
 * - Rejects empty graphs or duplicate node IDs
 * - Rejects broken edges referencing missing nodes
 * - Rejects self-loops and directed cycles (prevents infinite agent loops)
 * - Computes topological execution order and parallelizable wave groups
 * - Identifies human approval gates and enforces maxIterations ceiling
 */
export function validateWorkflowGraph(
  nodes: WorkflowNodeLike[],
  edges: WorkflowEdgeLike[],
  requestedMaxIterations = 12
): WorkflowValidationResult {
  const maxIterations = Math.min(50, Math.max(1, Number(requestedMaxIterations) || 12));
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!Array.isArray(nodes) || nodes.length === 0) {
    return {
      valid: false,
      hasCycle: false,
      executionOrder: [],
      parallelGroups: [],
      approvalNodeIds: [],
      maxIterations,
      errors: ['Workflow must contain at least one node.'],
      warnings,
    };
  }

  const nodeIds = new Set<string>();
  const approvalNodeIds: string[] = [];
  for (const n of nodes) {
    if (!n || typeof n.id !== 'string' || !n.id.trim()) {
      errors.push('Every node must have a non-empty string id.');
      continue;
    }
    if (nodeIds.has(n.id)) {
      errors.push(`Duplicate node id detected: "${n.id}".`);
    }
    nodeIds.add(n.id);
    if (n.data?.nodeType === 'approval' || n.type === 'approval') {
      approvalNodeIds.push(n.id);
    }
  }

  if (nodes.length > maxIterations) {
    warnings.push(
      `Workflow has ${nodes.length} nodes, exceeding maxIterations (${maxIterations}). Execution guard will halt if limit is reached.`
    );
  }

  const adj = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  for (const id of nodeIds) {
    adj.set(id, []);
    inDegree.set(id, 0);
  }

  for (const e of edges || []) {
    if (!e || !nodeIds.has(e.source) || !nodeIds.has(e.target)) {
      errors.push(`Edge references unknown node: "${e?.source}" -> "${e?.target}".`);
      continue;
    }
    if (e.source === e.target) {
      errors.push(`Self-loop detected on node "${e.source}". Infinite loops are disallowed.`);
      continue;
    }
    adj.get(e.source)!.push(e.target);
    inDegree.set(e.target, (inDegree.get(e.target) || 0) + 1);
  }

  // Kahn's algorithm for cycle detection + parallel wave grouping
  let frontier = Array.from(nodeIds).filter((id) => (inDegree.get(id) || 0) === 0);
  const executionOrder: string[] = [];
  const parallelGroups: string[][] = [];

  while (frontier.length > 0) {
    parallelGroups.push([...frontier]);
    const nextFrontier: string[] = [];
    for (const u of frontier) {
      executionOrder.push(u);
      for (const v of adj.get(u) || []) {
        const deg = (inDegree.get(v) || 0) - 1;
        inDegree.set(v, deg);
        if (deg === 0) nextFrontier.push(v);
      }
    }
    frontier = nextFrontier;
  }

  const hasCycle = executionOrder.length !== nodeIds.size;
  if (hasCycle) {
    errors.push(
      'Cycle detected in workflow graph. Remove circular dependencies or replace with a bounded conditional step.'
    );
  }

  if (nodes.length > 1) {
    const connected = new Set<string>();
    for (const e of edges || []) {
      if (nodeIds.has(e.source) && nodeIds.has(e.target)) {
        connected.add(e.source);
        connected.add(e.target);
      }
    }
    const disconnected = Array.from(nodeIds).filter((id) => !connected.has(id));
    if (disconnected.length > 0) {
      warnings.push(`Disconnected node(s): ${disconnected.join(', ')}.`);
    }
  }

  return {
    valid: errors.length === 0 && !hasCycle,
    hasCycle,
    executionOrder: hasCycle ? [] : executionOrder,
    parallelGroups: hasCycle ? [] : parallelGroups,
    approvalNodeIds,
    maxIterations,
    errors,
    warnings,
  };
}

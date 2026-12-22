/**
 * End-to-End Integration Probe for the live Unsloth Cloud Studio control plane.
 * Run with: bun run scripts/verify_e2e.ts
 * Cleans up any temporary dataset created during the check.
 */
import assert from 'node:assert/strict';

const BASE = process.env.UCS_BASE_URL || 'http://localhost:3000';

async function run() {
  const checks: string[] = [];

  // Phase 0: Health, Readiness & System Status
  const h = await fetch(`${BASE}/health`);
  assert.equal(h.status, 200, '/health must return 200');
  checks.push('Phase 0 /health -> 200');

  const r = await fetch(`${BASE}/ready`);
  assert.equal(r.status, 200, '/ready must return 200');
  checks.push('Phase 0 /ready -> 200');

  const st = await fetch(`${BASE}/api/v1/system/status`).then((x) => x.json());
  assert.equal(st.host.gpuUtilization, 'Not available', 'GPU telemetry must be honest');
  checks.push('Phase 0 /api/v1/system/status -> honest telemetry');

  // Phase 2: Live Hugging Face Model Hub
  const hf = await fetch(`${BASE}/api/hf/models?q=unsloth`);
  assert.equal(hf.status, 200, '/api/hf/models must return 200');
  const hfJson = (await hf.json()) as { models: unknown[] };
  assert.ok(Array.isArray(hfJson.models) && hfJson.models.length > 0, 'Must return real models');
  checks.push(`Phase 2 /api/hf/models -> ${hfJson.models.length} models`);

  // Phase 3: Dataset Upload, Validation, and Cleanup
  const dsRes = await fetch(`${BASE}/api/datasets`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      projectId: 'proj-econ-ar',
      name: 'e2e-smoke-dataset',
      format: 'JSONL',
      templateType: 'Instruction/Response',
      rawContent: '{"instruction":"Define inflation","response":"Sustained rise in price level."}\n',
    }),
  });
  assert.equal(dsRes.status, 201, 'Dataset upload must return 201');
  const ds = (await dsRes.json()) as { id: string; rowCount: number };
  assert.equal(ds.rowCount, 1);
  await fetch(`${BASE}/api/datasets/${ds.id}`, { method: 'DELETE' });
  checks.push('Phase 3 /api/datasets upload -> validate -> delete OK');

  // Phase 4: Unsloth QLoRA Notebook Generation (without creating stray job)
  const nbRes = await fetch(`${BASE}/api/notebooks/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      target: 'google-colab',
      createJob: false,
      config: {
        baseModelId: 'unsloth/Llama-3.2-3B-Instruct-bnb-4bit',
        baseModelName: 'Llama-3.2-3B-Instruct-bnb-4bit',
        datasetId: '',
        datasetName: 'e2e-sample',
        method: 'QLoRA',
        provider: 'google-colab',
        learningRate: 0.0002,
        batchSize: 2,
        gradientAccumulation: 4,
        epochs: 1,
        maxSteps: 10,
        maxSeqLength: 2048,
        optimizer: 'adamw_8bit',
        scheduler: 'cosine',
        loraRank: 16,
        loraAlpha: 16,
        loraDropout: 0,
        weightDecay: 0.01,
        warmupSteps: 2,
        seed: 42,
        precision: '4bit-nf4',
        checkpointSteps: 10,
        evalSteps: 10,
        gradientCheckpointing: 'unsloth',
        chatTemplate: 'llama-3.1',
        exportFormat: 'lora_adapter',
        pushToHub: false,
        hubRepoId: '',
      },
    }),
  });
  assert.equal(nbRes.status, 201, 'Notebook generator must return 201');
  const nbBody = (await nbRes.json()) as { notebook: { ipynbJson: string } };
  const nbParsed = JSON.parse(nbBody.notebook.ipynbJson);
  assert.equal(nbParsed.nbformat, 4);
  checks.push('Phase 4 /api/notebooks/generate -> valid nbformat 4.x');

  // Phase 6: Research Studio Sources & Templates
  const rs = await fetch(`${BASE}/api/research/agent-templates`);
  assert.equal(rs.status, 200);
  checks.push('Phase 6/7 /api/research/agent-templates -> 200');

  // Phase 8: Multi-Agent Workflow DAG Validation & Cycle Rejection
  const wfOk = await fetch(`${BASE}/api/workflows/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      nodes: [{ id: 'a' }, { id: 'b' }],
      edges: [{ source: 'a', target: 'b' }],
    }),
  }).then((x) => x.json());
  assert.equal(wfOk.valid, true);

  const wfBad = await fetch(`${BASE}/api/workflows/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      nodes: [{ id: 'a' }, { id: 'b' }],
      edges: [{ source: 'a', target: 'b' }, { source: 'b', target: 'a' }],
    }),
  }).then((x) => x.json());
  assert.equal(wfBad.valid, false);
  assert.equal(wfBad.hasCycle, true);
  checks.push('Phase 8 /api/workflows/validate -> DAG valid, cycle rejected');

  // Phase 9: API Gateway Auth Enforcement
  const gw = await fetch(`${BASE}/v1/models`);
  assert.equal(gw.status, 401, 'Unauthenticated gateway request must return 401');
  checks.push('Phase 9 /v1/models unauth -> 401');

  // Phase 10: Admin Ops & Tenant Isolation Check
  const tc = await fetch(`${BASE}/api/ops/tenant-check`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      actorOrgId: 'org-a',
      resourceOrgId: 'org-b',
      actorRole: 'Administrator',
      action: 'read',
    }),
  }).then((x) => x.json());
  assert.equal(tc.allowed, false, 'Cross-tenant read must be denied');
  checks.push('Phase 10 /api/ops/tenant-check -> cross-tenant denied');

  console.log('E2E VERIFICATION PASSED:\n' + checks.map((c) => `  [OK] ${c}`).join('\n'));
}

run().catch((err) => {
  console.error('E2E VERIFICATION FAILED:', err);
  process.exit(1);
});

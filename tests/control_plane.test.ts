import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, test } from 'node:test';
import { generateIpynbNotebook, generatePythonScript } from '../server/notebookGenerator.ts';
import { buildOptimizerProfiles, estimateGpuMemory } from '../server/memoryEstimator.ts';
import { encryptSecret, loadDb, sanitizeDbForClient } from '../server/store.ts';
import { EXTENDED_UNSLOTH_CATALOG } from '../server/modelCatalog.ts';
import { WORKFLOW_LIBRARY } from '../server/workflowLibrary.ts';
import { getMcpPlatformManifest, handleMcpJsonRpc } from '../server/mcpServer.ts';
import {
  convertDatasetForTraining,
  importColabOrKaggleResults,
  prepareColabOrKaggleBundle,
} from '../server/colabKaggleBridge.ts';
import { auditTrainingRun } from '../server/trainingAuditor.ts';
import { runAgentTest } from '../server/agentRunner.ts';
import {
  isSafeArtifactPath,
  mapLegacyStatusToLifecycle,
  validateTransition,
} from '../server/stateMachine.ts';
import {
  chunkExtractedPages,
  detectLanguage,
  hybridRetrieve,
  isSafePublicUrl,
  sanitizeHtmlToText,
} from '../server/documentEngine.ts';
import {
  buildExtractiveRecordsFromSources,
  scanPii,
  validateAndFilterRecords,
} from '../server/datasetFromDocs.ts';
import { AGENT_FACTORY_TEMPLATES } from '../server/agentTemplates.ts';
import {
  buildPortablePackage,
  BUILTIN_MARKETPLACE_AGENTS,
  BUILTIN_SKILLS,
  evaluateCompatibility,
  scanPackageSecurity,
} from '../server/marketplaceCatalog.ts';
import {
  checkModelHostingCompatibility,
  generateGatewayApiKey,
  generateInferenceNotebook,
  validateDeploymentTransition,
  verifyGatewayApiKey,
} from '../server/hostingEngine.ts';
import {
  checkTenantAccess,
  createVerifiedBackupSnapshot,
  DEFAULT_PLAN_QUOTAS,
  enforceOrgQuota,
  enqueueJob,
  getComputeProvidersCatalog,
  recordJobFailure,
  redactObservabilitySecrets,
  verifyBackupFile,
} from '../server/opsEngine.ts';
import { validateWorkflowGraph } from '../server/workflowEngine.ts';
import type { ResearchSource, TrainingConfig } from '../src/types.ts';

const SAMPLE_CONFIG: TrainingConfig = {
  baseModelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
  baseModelName: 'Qwen2.5-7B-Instruct-bnb-4bit',
  datasetId: 'ds-sample',
  datasetName: 'economics-ar.jsonl',
  method: 'QLoRA',
  provider: 'google-colab',
  learningRate: 2e-4,
  batchSize: 2,
  gradientAccumulation: 4,
  epochs: 1,
  maxSteps: 60,
  maxSeqLength: 2048,
  optimizer: 'adamw_8bit',
  scheduler: 'linear',
  loraRank: 16,
  loraAlpha: 16,
  loraDropout: 0,
  weightDecay: 0.01,
  warmupSteps: 5,
  seed: 3407,
  precision: '4bit-nf4',
  checkpointSteps: 30,
  evalSteps: 30,
  gradientCheckpointing: 'unsloth',
  chatTemplate: 'chatml',
  exportFormat: 'lora_adapter',
  pushToHub: false,
  hubRepoId: '',
};

describe('Unsloth Notebook Generator', () => {
  test('generates valid nbformat 4.5 notebook with artifact_manifest.json export', () => {
    const sampleJsonl = '{"instruction":"Define GDP","input":"","output":"Total value of final goods and services."}';
    const raw = generateIpynbNotebook(SAMPLE_CONFIG, sampleJsonl, 'google-colab');
    const nb = JSON.parse(raw);

    assert.equal(nb.nbformat, 4);
    assert.equal(nb.nbformat_minor, 5);
    assert.equal(Array.isArray(nb.cells), true);
    assert.ok(nb.cells.length >= 6);

    const joined = nb.cells.map((c: { source: string[] }) => c.source.join('')).join('\n');
    assert.ok(joined.includes('FastLanguageModel.from_pretrained'));
    assert.ok(joined.includes('outputs/trainer_state.json'));
    assert.ok(joined.includes('outputs/artifact_manifest.json'));
  });

  test('generated notebook and python script pass Python AST syntax validation', () => {
    const sampleJsonl = '{"instruction":"Explain inflation","input":"","output":"Sustained increase in general price level."}';
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ucs-test-'));
    try {
      const nbPath = path.join(tmpDir, 'colab_qlora.ipynb');
      const pyPath = path.join(tmpDir, 'train_generated.py');
      fs.writeFileSync(nbPath, generateIpynbNotebook(SAMPLE_CONFIG, sampleJsonl, 'google-colab'));
      fs.writeFileSync(pyPath, generatePythonScript(SAMPLE_CONFIG, sampleJsonl, 'kaggle'));

      const out = execFileSync(
        'python3',
        ['workers/unsloth-worker/validate_pipeline.py', nbPath, pyPath],
        { encoding: 'utf8' }
      );
      assert.ok(out.includes('OK: validated 2 file(s)'));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('GPU Memory Estimator & Optimizer', () => {
  test('estimates 7B QLoRA comfortably under 16GB T4 and warns on oversized models', () => {
    const est7b = estimateGpuMemory({
      baseModelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      method: 'QLoRA',
      precision: '4bit-nf4',
      maxSeqLength: 2048,
      batchSize: 2,
      gradientAccumulation: 4,
      loraRank: 16,
      optimizer: 'adamw_8bit',
      gradientCheckpointing: 'unsloth',
    });
    assert.ok(est7b.totalVramGb > 4);
    assert.equal(est7b.fitsT4_16gb, true);

    const est70bFull = estimateGpuMemory({
      baseModelId: 'unsloth/Llama-3.1-70B-Instruct',
      method: 'Full Fine-Tuning',
      precision: 'bf16',
      maxSeqLength: 4096,
      batchSize: 4,
      gradientAccumulation: 2,
      loraRank: 64,
      optimizer: 'adamw_torch',
      gradientCheckpointing: 'false',
    });
    assert.equal(est70bFull.fitsT4_16gb, false);
    assert.ok(est70bFull.warnings.length > 0);
  });

  test('returns 3 optimizer profiles ordered by VRAM footprint', () => {
    const profiles = buildOptimizerProfiles(
      { baseModelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit', method: 'QLoRA' },
      16
    );
    assert.equal(profiles.length, 3);
    assert.equal(profiles[0].id, 'memory-efficient');
    assert.equal(profiles[1].id, 'balanced');
    assert.equal(profiles[2].id, 'performance');
    assert.ok(profiles[0].estimate.totalVramGb <= profiles[2].estimate.totalVramGb);
  });
});

describe('Security Vault & Sanitization', () => {
  test('encrypts secrets and strips secretsVault from client database payload', () => {
    const enc = encryptSecret('hf_test_secret_12345');
    assert.ok(!enc.includes('hf_test_secret_12345'));
    assert.ok(enc.includes(':'));

    const db = loadDb();
    const safe = sanitizeDbForClient(db) as Record<string, unknown>;
    assert.equal('secretsVault' in safe, false);
  });
});

describe('Part 3 Training Lifecycle State Machine & Path Guard', () => {
  test('blocks jumping from GENERATING_NOTEBOOK to COMPLETED', () => {
    const res = validateTransition('GENERATING_NOTEBOOK', 'COMPLETED', {
      hasVerifiedArtifact: true,
    });
    assert.equal(res.allowed, false);
  });

  test('blocks EVALUATING -> COMPLETED without a verified imported artifact', () => {
    const blocked = validateTransition('EVALUATING', 'COMPLETED', {
      hasVerifiedArtifact: false,
    });
    assert.equal(blocked.allowed, false);

    const allowed = validateTransition('EVALUATING', 'COMPLETED', {
      hasVerifiedArtifact: true,
    });
    assert.equal(allowed.allowed, true);
  });

  test('maps legacy job statuses accurately to 12-state lifecycle enum', () => {
    assert.equal(mapLegacyStatusToLifecycle('Notebook Exported'), 'WAITING_FOR_COMPUTE');
    assert.equal(mapLegacyStatusToLifecycle('Imported Metrics'), 'EVALUATING');
    assert.equal(mapLegacyStatusToLifecycle('Completed'), 'COMPLETED');
  });

  test('rejects path-traversal, absolute, and drive-letter artifact paths', () => {
    assert.equal(isSafeArtifactPath('outputs/lora_adapter/adapter_config.json'), true);
    assert.equal(isSafeArtifactPath('../etc/passwd'), false);
    assert.equal(isSafeArtifactPath('/abs/file'), false);
    assert.equal(isSafeArtifactPath('C:\\win\\file'), false);
    assert.equal(isSafeArtifactPath('outputs/../../secret.env'), false);
  });
});

describe('Part 4 Document Intelligence, Hybrid RAG & Agent Factory', () => {
  test('detects Arabic, French, and English accurately', () => {
    assert.equal(detectLanguage('المرونة السعرية للطلب في الاقتصاد الرقمي'), 'ar');
    assert.equal(
      detectLanguage('La politique monétaire de la banque centrale pour la stabilité économique.'),
      'fr'
    );
    assert.equal(detectLanguage('Central bank monetary policy controls inflation expectations.'), 'en');
  });

  test('blocks SSRF internal/metadata URLs and strips script/style from HTML', () => {
    assert.equal(isSafePublicUrl('https://huggingface.co/papers'), true);
    assert.equal(isSafePublicUrl('http://127.0.0.1:8080/admin'), false);
    assert.equal(isSafePublicUrl('http://169.254.169.254/latest/meta-data/'), false);
    assert.equal(isSafePublicUrl('http://192.168.1.10/secret'), false);
    assert.equal(isSafePublicUrl('file:///etc/passwd'), false);

    const cleaned = sanitizeHtmlToText(
      '<html><head><script>alert(1)</script><style>body{color:red}</style></head><body><h1>Macro</h1><p>Inflation fell.</p></body></html>'
    );
    assert.ok(!cleaned.includes('alert(1)'));
    assert.ok(!cleaned.includes('color:red'));
    assert.ok(cleaned.includes('Inflation fell.'));
  });

  test('chunks with page numbers and retrieves ranked citations via hybrid RAG', () => {
    const pages = [
      { pageNumber: 1, heading: 'Inflation', text: 'Central bank interest rates cool aggregate demand and anchor inflation.' },
      { pageNumber: 2, heading: 'Elasticity', text: 'Price elasticity of demand measures quantity sensitivity to price changes.' },
    ];
    const chunks = chunkExtractedPages('rsrc-t1', 'Macro.pdf', pages, 400, 60);
    assert.equal(chunks.length, 2);
    const src: ResearchSource = {
      id: 'rsrc-t1',
      projectId: 'p1',
      folder: 'Econ',
      name: 'Macro.pdf',
      type: 'PDF',
      sizeBytes: 500,
      pageCount: 2,
      wordCount: 20,
      language: 'en',
      status: 'Indexed',
      notes: [],
      chunkSize: 400,
      chunkOverlap: 60,
      chunks,
      selectedForChat: true,
      createdAt: new Date().toISOString(),
    };
    const hits = hybridRetrieve([src], 'elasticity price sensitivity', { topK: 2, mode: 'hybrid' });
    assert.ok(hits.length >= 1);
    assert.equal(hits[0].pageNumber, 2);
    assert.equal(hits[0].sourceName, 'Macro.pdf');
  });

  test('generates traceable doc-to-dataset records with PII flagging and deduplication', () => {
    const src: ResearchSource = {
      id: 'rsrc-ds',
      projectId: 'p1',
      folder: 'Econ',
      name: 'Policy.pdf',
      type: 'PDF',
      sizeBytes: 400,
      pageCount: 1,
      wordCount: 30,
      language: 'en',
      status: 'Indexed',
      notes: [],
      chunkSize: 600,
      chunkOverlap: 80,
      selectedForChat: true,
      createdAt: new Date().toISOString(),
      chunks: [
        {
          id: 'c1',
          sourceId: 'rsrc-ds',
          sourceName: 'Policy.pdf',
          index: 1,
          pageNumber: 4,
          sectionHeading: 'Contacts & Mandate',
          tokens: 30,
          keywords: ['policy', 'bank'],
          text: 'Central bank policy aims for low stable inflation. Inquiries may be directed to contact@centralbank.example for documentation.',
        },
      ],
    };
    assert.ok(scanPii('contact@centralbank.example').includes('email'));
    const raw = buildExtractiveRecordsFromSources([src], 'Instruction', 10);
    assert.equal(raw.length, 1);
    assert.equal(raw[0].pageNumber, 4);
    const { cleaned, report } = validateAndFilterRecords([...raw, ...raw]);
    assert.equal(cleaned.length, 1);
    assert.equal(report.duplicatesRemoved, 1);
    assert.equal(report.piiWarningsCount, 1);
  });

  test('provides 40+ editable multi-domain Agent Factory templates', () => {
    assert.ok(AGENT_FACTORY_TEMPLATES.length >= 40);
    const categories = new Set(AGENT_FACTORY_TEMPLATES.map((t) => t.category));
    for (const reqCat of [
      'Programming',
      'Music & Audio',
      'Video & Images',
      'Writing & Languages',
      'Tracking & Ops',
      'Math & Physics',
      'Medicine & Science',
      'Economics & Finance',
      'Law & Governance',
      'Games & 3D',
    ]) {
      assert.ok(categories.has(reqCat), `Missing template category: ${reqCat}`);
    }
  });
});

describe('Part 6 AI Skills Marketplace & Agent Library', () => {
  test('ships 15 built-in skills and 8 reusable agent packages', () => {
    assert.equal(BUILTIN_SKILLS.length, 15);
    assert.equal(BUILTIN_MARKETPLACE_AGENTS.length, 8);
  });

  test('blocks malicious packages and flags sensitive permissions', () => {
    const blocked = scanPackageSecurity('eval("dangerous") and child_process execSync', []);
    assert.equal(blocked.status, 'Blocked');

    const review = scanPackageSecurity('Safe prompt instructions', ['external_network']);
    assert.equal(review.status, 'Review Required');
    assert.ok(review.sensitivePermissions.includes('external_network'));

    const clean = scanPackageSecurity('Summarize PDF pages with citations.', ['knowledge_read']);
    assert.equal(clean.status, 'Pass');
  });

  test('compatibility engine warns on unavailable tools and sensitive permissions', () => {
    const agent = {
      ...BUILTIN_MARKETPLACE_AGENTS[0],
      requiredTools: ['knowledge_search', 'nonexistent_quantum_tool'],
      requiredPermissions: ['knowledge_read', 'external_network'],
    };
    const report = evaluateCompatibility(agent, BUILTIN_SKILLS, null);
    assert.equal(report.compatible, true);
    assert.equal(report.status, 'Warnings');
    assert.ok(report.missingTools.includes('nonexistent_quantum_tool'));
    assert.ok(report.sensitivePermissions.includes('external_network'));
  });

  test('strips credentials and secret keys from portable ucs.package/v1 exports', () => {
    const pkg = buildPortablePackage({
      kind: 'workspace-bundle',
      name: 'test-bundle',
      agents: BUILTIN_MARKETPLACE_AGENTS.slice(0, 1),
      skills: [
        {
          ...BUILTIN_SKILLS[0],
          executionInstructions: 'Do not embed sk-1234567890abcdef1234567890 in prompts',
        },
      ],
    });
    const text = JSON.stringify(pkg);
    assert.equal(pkg.schema, 'ucs.package/v1');
    assert.equal(pkg.credentialsStripped, true);
    assert.ok(!text.includes('sk-1234567890abcdef1234567890'));
    assert.ok(text.includes('[REDACTED_SECRET]'));
  });
});

describe('Part 7 Inference Engine, Model Hosting & API Gateway', () => {
  test('blocks deployment transition to READY unless health check passed', () => {
    const blocked = validateDeploymentTransition('HEALTH_CHECK', 'READY', {
      healthCheckPassed: false,
    });
    assert.equal(blocked.allowed, false);

    const allowed = validateDeploymentTransition('HEALTH_CHECK', 'READY', {
      healthCheckPassed: true,
    });
    assert.equal(allowed.allowed, true);
  });

  test('compatibility engine enforces gated access, format mismatch, and GPU limits', () => {
    const gated = checkModelHostingCompatibility({
      modelId: 'meta-llama/Llama-3.1-8B',
      paramsBillion: 8,
      format: 'Merged 16-bit',
      engine: 'vllm',
      availableVramGb: 24,
      gated: true,
      hasHfToken: false,
    });
    assert.equal(gated.verdict, 'Access permission required');

    const ggufMismatch = checkModelHostingCompatibility({
      modelId: 'local/model-q4.gguf',
      paramsBillion: 7,
      format: 'GGUF Q4_K_M',
      engine: 'vllm',
      availableVramGb: 16,
    });
    assert.equal(ggufMismatch.verdict, 'Requires a different inference engine');
    assert.equal(ggufMismatch.recommendedEngine, 'llama.cpp');

    const noGpu = checkModelHostingCompatibility({
      modelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      paramsBillion: 7,
      format: '4bit LoRA Adapter',
      engine: 'unsloth',
      availableVramGb: 0,
    });
    assert.equal(noGpu.verdict, 'Insufficient hardware');
  });

  test('hashes gateway API keys with SHA-256 and validates via timing-safe compare', () => {
    const k = generateGatewayApiKey();
    assert.ok(k.plaintext.startsWith('ucs_live_'));
    assert.ok(!k.keyHash.includes(k.plaintext));
    assert.equal(verifyGatewayApiKey(k.plaintext, k.keyHash), true);
    assert.equal(verifyGatewayApiKey('ucs_live_wrong_key', k.keyHash), false);
  });

  test('generates valid nbformat 4.5 temporary inference notebook with disconnect notice', () => {
    const raw = generateInferenceNotebook({
      modelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      target: 'google-colab',
    });
    const nb = JSON.parse(raw);
    assert.equal(nb.nbformat, 4);
    assert.equal(nb.nbformat_minor, 5);
    assert.ok(raw.includes('FastLanguageModel.for_inference'));
    assert.ok(raw.includes('disconnect automatically'));
  });
});

describe('Part 8 Cloud Infrastructure, Multi-Tenant Ops & Recovery', () => {
  test('enforces strict tenant isolation, RBAC, and account suspension', () => {
    const crossTenant = checkTenantAccess({
      actorOrgId: 'org-a',
      resourceOrgId: 'org-b',
      actorRole: 'Administrator',
      action: 'read',
    });
    assert.equal(crossTenant.allowed, false);

    const viewerWrite = checkTenantAccess({
      actorOrgId: 'org-a',
      resourceOrgId: 'org-a',
      actorRole: 'Viewer',
      action: 'write',
    });
    assert.equal(viewerWrite.allowed, false);

    const suspendedOwner = checkTenantAccess({
      actorOrgId: 'org-a',
      resourceOrgId: 'org-a',
      actorRole: 'Owner',
      action: 'admin_platform',
      suspended: true,
    });
    assert.equal(suspendedOwner.allowed, false);

    const explicitShare = checkTenantAccess({
      actorOrgId: 'org-a',
      resourceOrgId: 'org-b',
      actorRole: 'Researcher',
      action: 'train',
      explicitGrantOrgIds: ['org-b'],
    });
    assert.equal(explicitShare.allowed, true);
  });

  test('compute providers expose honest unverified capabilities and paid-resource gate', () => {
    const providers = getComputeProvidersCatalog();
    assert.equal(providers.length, 6);
    const local = providers.find((p) => p.category === 'local-machine')!;
    assert.equal(local.capabilities.gpuAvailable, false);
    const external = providers.find((p) => p.category === 'external-gpu')!;
    assert.equal(external.paidConfirmationRequired, true);
    assert.equal(external.verificationStatus, 'Not Verified');
  });

  test('enforces configurable quotas and blocks unconfirmed paid compute', () => {
    const freePlan = DEFAULT_PLAN_QUOTAS.find((p) => p.id === 'Free')!;
    const org = {
      id: 'org-1',
      name: 'Lab',
      slug: 'lab',
      plan: 'Free' as const,
      status: 'Active' as const,
      ownerEmail: 'a@b.org',
      workspaceIds: [],
      storageUsedMb: 0,
      createdAt: new Date().toISOString(),
    };
    const unpaid = enforceOrgQuota({
      org,
      plan: freePlan,
      currentActiveJobs: 0,
      currentStorageBytes: 0,
      requestPaidResource: true,
      paidConfirmed: false,
    });
    assert.equal(unpaid.allowed, false);

    const overQuota = enforceOrgQuota({
      org,
      plan: freePlan,
      currentActiveJobs: freePlan.maxActiveJobs,
      currentStorageBytes: 0,
    });
    assert.equal(overQuota.allowed, false);
  });

  test('job queue handles idempotency, exponential backoff, DLQ, and non-idempotent safeguard', () => {
    const first = enqueueJob([], {
      orgId: 'org-1',
      userId: 'u1',
      category: 'dataset_processing',
      idempotencyKey: 'dedup-1',
      payloadSummary: 'Clean JSONL',
    });
    assert.equal(first.deduplicated, false);
    const dup = enqueueJob([first.job], {
      orgId: 'org-1',
      userId: 'u1',
      category: 'dataset_processing',
      idempotencyKey: 'dedup-1',
      payloadSummary: 'Clean JSONL retry',
    });
    assert.equal(dup.deduplicated, true);

    const retried = recordJobFailure(first.job, 'Timeout with sk-1234567890abcdef1234');
    assert.equal(retried.state, 'RETRYING');
    assert.ok(!String(retried.diagnosticError).includes('sk-1234567890abcdef1234'));

    const nonIdem = enqueueJob([], {
      orgId: 'org-1',
      userId: 'u1',
      category: 'training_orchestration',
      payloadSummary: 'Run training',
    });
    const failedOnce = recordJobFailure(nonIdem.job, 'GPU lost');
    assert.equal(failedOnce.state, 'FAILED');
    assert.equal(failedOnce.maxRetries, 0);
  });

  test('creates, verifies, and rejects tampered backups while excluding secrets', () => {
    const db = loadDb();
    const snap = createVerifiedBackupSnapshot(db, 'config');
    assert.equal(snap.verified, true);
    assert.equal(verifyBackupFile(snap.fileName, snap.checksumSha256).verified, true);
    assert.equal(verifyBackupFile(snap.fileName, '0'.repeat(64)).verified, false);
    assert.equal(verifyBackupFile('../studio-db.json', snap.checksumSha256).verified, false);
    assert.ok(redactObservabilitySecrets('token=hf_abcdefghijklmnop').includes('[REDACTED]'));
    // Clean up test snapshot file
    const bkpPath = path.resolve(process.cwd(), '.data', 'backups', snap.fileName);
    if (fs.existsSync(bkpPath)) fs.unlinkSync(bkpPath);
  });
});

describe('Part 9 Phase 8 Multi-Agent Workflow DAG Validator', () => {
  test('computes topological order, parallel waves, and detects approval gates', () => {
    const res = validateWorkflowGraph(
      [
        { id: 'plan', data: { nodeType: 'agent' } },
        { id: 'research', data: { nodeType: 'agent' } },
        { id: 'code', data: { nodeType: 'agent' } },
        { id: 'approve', data: { nodeType: 'approval' } },
      ],
      [
        { source: 'plan', target: 'research' },
        { source: 'plan', target: 'code' },
        { source: 'research', target: 'approve' },
        { source: 'code', target: 'approve' },
      ]
    );
    assert.equal(res.valid, true);
    assert.equal(res.hasCycle, false);
    assert.deepEqual(res.parallelGroups[0], ['plan']);
    assert.equal(res.parallelGroups[1].length, 2);
    assert.deepEqual(res.approvalNodeIds, ['approve']);
  });

  test('rejects cycles, self-loops, and broken edges to prevent infinite loops', () => {
    const cycle = validateWorkflowGraph(
      [{ id: 'a' }, { id: 'b' }],
      [
        { source: 'a', target: 'b' },
        { source: 'b', target: 'a' },
      ]
    );
    assert.equal(cycle.valid, false);
    assert.equal(cycle.hasCycle, true);

    const selfLoop = validateWorkflowGraph([{ id: 'a' }], [{ source: 'a', target: 'a' }]);
    assert.equal(selfLoop.valid, false);

    const brokenEdge = validateWorkflowGraph([{ id: 'a' }], [{ source: 'a', target: 'missing' }]);
    assert.equal(brokenEdge.valid, false);
  });

  test('kimi-k3-in-c supports SSD-Streamed QLoRA CPU Training & Inference (<= 8 GB RAM) across small, medium, large, and 2.78T models', () => {
    const qwenCpu = checkModelHostingCompatibility({
      modelId: 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit',
      paramsBillion: 7,
      format: '.k3c Q4',
      engine: 'kimi-k3-in-c',
      availableVramGb: 0,
    });
    assert.equal(qwenCpu.verdict, 'Compatible with limitations');
    assert.ok(qwenCpu.reasons.some((r) => r.includes('QLoRA CPU Training')));
    assert.ok(qwenCpu.reasons.some((r) => r.includes('<= 8 GB CPU RAM')));

    const kimi = checkModelHostingCompatibility({
      modelId: 'moonshotai/Kimi-K3',
      paramsBillion: 2780,
      format: 'MXFP4 Checkpoint',
      engine: 'kimi-k3-in-c',
      availableVramGb: 0,
    });
    assert.equal(kimi.verdict, 'Compatible with limitations');
    assert.ok(kimi.reasons.some((r) => r.includes('1.7 TB')));
    assert.ok(kimi.reasons.some((r) => r.includes('QLoRA CPU Training')));

    const binPath = path.resolve(process.cwd(), 'workers', 'c-streaming-moe', 'streaming_moe');
    assert.ok(fs.existsSync(binPath), 'Compiled C99 streaming_moe binary must exist');

    const inferOut = execFileSync(binPath, ['--self-test'], { encoding: 'utf8' });
    assert.ok(inferOut.includes('C99 SSD-Streaming MoE Self-Test PASSED'));
    assert.ok(inferOut.includes('bit-identical: YES'));

    const trainTmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ucs-test-c99-'));
    try {
      const trainOut = execFileSync(
        binPath,
        ['--train-self-test', '--steps', '20', '--out-dir', trainTmp],
        { encoding: 'utf8' }
      );
      assert.ok(trainOut.includes('C99 SSD-Streamed QLoRA Training Self-Test PASSED'));
      assert.ok(trainOut.includes('exact: YES'));
      assert.ok(fs.existsSync(path.join(trainTmp, 'trainer_state.json')));
      assert.ok(fs.existsSync(path.join(trainTmp, 'artifact_manifest.json')));
      assert.ok(fs.existsSync(path.join(trainTmp, 'lora_weights.k3l')));
    } finally {
      fs.rmSync(trainTmp, { recursive: true, force: true });
    }

    const planJson = JSON.parse(
      execFileSync(
        binPath,
        ['--plan', '--params-b', '2780', '--layers', '61', '--dim', '7168', '--hidden-dim', '2048', '--experts', '384', '--top-k', '8', '--lora-rank', '8', '--ram-budget-mb', '8192', '--json'],
        { encoding: 'utf8' }
      )
    ) as { fitsUnder8GbCpu: boolean; estimatedTotalCpuRamMb: number };
    assert.equal(planJson.fitsUnder8GbCpu, true);
    assert.ok(planJson.estimatedTotalCpuRamMb <= 8192);
  });

  test('extended HF model catalog contains 60+ repos covering music, audio, image, video, coding, time-series, trading, and popular', () => {
    assert.ok(EXTENDED_UNSLOTH_CATALOG.length >= 60);
    const ids = new Set(EXTENDED_UNSLOTH_CATALOG.map((m) => m.id));
    assert.equal(ids.size, EXTENDED_UNSLOTH_CATALOG.length);
    const allDomains = new Set<string>();
    for (const m of EXTENDED_UNSLOTH_CATALOG) {
      assert.ok(m.hfUrl.startsWith('https://huggingface.co/'));
      assert.ok(Array.isArray(m.domains) && m.domains.length > 0);
      assert.ok(m.estVramQloraGb > 0);
      for (const d of m.domains || []) allDomains.add(d);
    }
    for (const requiredDomain of ['popular', 'music', 'audio', 'image', 'video', 'coding', 'time-series', 'trading']) {
      assert.ok(allDomains.has(requiredDomain), `Missing domain ${requiredDomain}`);
    }
  });

  test('all workflow library blueprints across training, evaluation, and agent-training are valid DAGs', () => {
    const training = WORKFLOW_LIBRARY.filter((w) => w.category === 'training');
    const evaluation = WORKFLOW_LIBRARY.filter((w) => w.category === 'evaluation');
    const agents = WORKFLOW_LIBRARY.filter((w) => w.category === 'agent-training');
    assert.ok(training.length >= 20);
    assert.ok(evaluation.length >= 14);
    assert.ok(agents.length >= 15);

    const ids = new Set(WORKFLOW_LIBRARY.map((w) => w.id));
    assert.equal(ids.size, WORKFLOW_LIBRARY.length);

    for (const bp of WORKFLOW_LIBRARY) {
      const check = validateWorkflowGraph(bp.nodes, bp.edges, 16);
      assert.equal(check.valid, true, `Workflow ${bp.id} failed DAG check`);
      assert.ok(bp.titleAr.length > 0 && bp.descriptionAr.length > 0);
    }
  });

  test('universal MCP server handles initialize, tools/list, tools/call, resources, and multi-platform manifest', async () => {
    const initRes = await handleMcpJsonRpc({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2025-03-26' },
    });
    assert.ok(initRes?.result);
    assert.equal((initRes?.result as { serverInfo: { name: string } }).serverInfo.name, 'unsloth-cloud-studio');

    const toolsRes = await handleMcpJsonRpc({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
    const tools = (toolsRes?.result as { tools: Array<{ name: string }> }).tools;
    assert.equal(tools.length, 17);

    const searchRes = await handleMcpJsonRpc({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'search_hf_models', arguments: { domain: 'trading', limit: 5 } },
    });
    const parsedSearch = JSON.parse(
      (searchRes?.result as { content: Array<{ text: string }> }).content[0].text
    );
    assert.ok(parsedSearch.curated.length >= 3);

    const cRes = await handleMcpJsonRpc({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'inspect_c_streaming_engine', arguments: {} },
    });
    const parsedC = JSON.parse((cRes?.result as { content: Array<{ text: string }> }).content[0].text);
    assert.equal(parsedC.available, true);
    assert.equal(parsedC.binaryCompiled, true);

    const cPlanRes = await handleMcpJsonRpc({
      jsonrpc: '2.0',
      id: 41,
      method: 'tools/call',
      params: { name: 'run_c_streaming_training', arguments: { action: 'plan', paramsBillion: 8 } },
    });
    const parsedPlan = JSON.parse((cPlanRes?.result as { content: Array<{ text: string }> }).content[0].text);
    assert.equal(parsedPlan.plan.fitsUnder8GbCpu, true);

    const resRead = await handleMcpJsonRpc({
      jsonrpc: '2.0',
      id: 5,
      method: 'resources/read',
      params: { uri: 'unsloth://catalog/models' },
    });
    assert.ok(resRead?.result);

    const manifest = getMcpPlatformManifest('http://localhost:3000/mcp', '/opt/unsloth-cloud-studio');
    assert.equal(manifest.server.author, 'Slimani Salim');
    assert.ok(manifest.clientConfigs.claudeDesktop);
    assert.ok(manifest.clientConfigs.cursor);
    assert.ok(manifest.clientConfigs.vscode);
    assert.ok(manifest.clientConfigs.windsurf);
    assert.ok(manifest.clientConfigs.zed);
    assert.ok(manifest.clientConfigs.cline);
  });

  test('Google Colab & Kaggle MCP Bridge converts CSV/JSON files, prepares bundles, and syncs trained results back', () => {
    const csvInput = 'instruction,input,output\nSummarize QLoRA,4-bit NF4,QLoRA freezes base weights in 4-bit and trains LoRA adapters.\n';
    const convChatml = convertDatasetForTraining({
      rawContent: csvInput,
      sourceFormat: 'csv',
      targetFormat: 'chatml',
      saveToWorkspace: false,
    });
    assert.equal(convChatml.detectedSourceFormat, 'csv');
    assert.equal(convChatml.rowCount, 1);
    assert.ok(convChatml.jsonl.includes('"messages"'));

    const colabBundle = prepareColabOrKaggleBundle({
      platform: 'google-colab',
      baseModelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
      rawContent: csvInput,
      targetFormat: 'alpaca',
      method: 'QLoRA',
    });
    assert.ok(colabBundle.jobId.startsWith('job-'));
    assert.ok(colabBundle.bridgeToken.startsWith('ucs_bridge_'));
    const parsedColabNb = JSON.parse(colabBundle.ipynbJson);
    assert.equal(parsedColabNb.nbformat, 4);
    assert.ok(colabBundle.ipynbJson.includes('/api/bridge/sync-back'));

    const kaggleBundle = prepareColabOrKaggleBundle({
      platform: 'kaggle',
      baseModelId: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
      rawContent: csvInput,
      kaggleUsername: 'slimani',
      kaggleKernelSlug: 'qwen3-qlora-test',
    });
    assert.ok(kaggleBundle.kaggleMetadata);
    assert.equal(kaggleBundle.kaggleMetadata?.id, 'slimani/qwen3-qlora-test');
    assert.equal(kaggleBundle.kaggleMetadata?.enable_gpu, true);

    assert.throws(() => {
      importColabOrKaggleResults({
        jobId: colabBundle.jobId,
        bridgeToken: 'wrong-token',
        requireBridgeAuth: true,
        trainerStateJson: JSON.stringify({ log_history: [{ step: 10, loss: 0.42 }] }),
      });
    }, /Invalid bridgeToken/);

    const synced = importColabOrKaggleResults({
      jobId: colabBundle.jobId,
      bridgeToken: colabBundle.bridgeToken,
      requireBridgeAuth: true,
      platform: 'google-colab',
      trainerStateJson: JSON.stringify({
        log_history: [
          { step: 10, loss: 0.85, epoch: 0.5 },
          { step: 20, loss: 0.41, eval_loss: 0.44, epoch: 1.0 },
        ],
      }),
      artifactManifestJson: JSON.stringify({
        base_model_id: 'unsloth/Qwen3-8B-unsloth-bnb-4bit',
        method: 'QLoRA',
        global_step: 20,
        final_train_loss: 0.41,
        gpu_name: 'Tesla T4 16GB',
        artifact_files: { 'adapter_model.safetensors': { size_bytes: 167772160 } },
      }),
    });
    assert.equal(synced.ok, true);
    assert.equal(synced.jobStatus, 'Completed');
    assert.equal(synced.parsedMetricsCount, 2);
    assert.ok(synced.registeredModel?.name.includes('colab'));
  });

  test('Training Integrity & Efficiency Auditor verifies authentic runs and rejects fake/frozen/linear fraud', () => {
    // 1. Authentic non-linear convergence + valid manifest
    const good = auditTrainingRun({
      jobName: 'Authentic Qwen3 QLoRA',
      provenance: 'Imported Real Metrics',
      expectedLoraRank: 16,
      metrics: [
        { step: 10, loss: 2.34, evalLoss: 2.38, gradNorm: 1.42, learningRate: 2e-4 } as unknown as import('../src/types.ts').MetricPoint,
      ],
      trainerStateJson: JSON.stringify({
        log_history: [
          { step: 10, loss: 2.34, eval_loss: 2.38, grad_norm: 1.42, learning_rate: 0.0002 },
          { step: 20, loss: 1.62, eval_loss: 1.71, grad_norm: 1.11, learning_rate: 0.00018 },
          { step: 30, loss: 1.18, eval_loss: 1.29, grad_norm: 0.88, learning_rate: 0.00014 },
          { step: 40, loss: 0.94, eval_loss: 1.05, grad_norm: 0.67, learning_rate: 0.00009 },
          { step: 50, loss: 0.81, eval_loss: 0.93, grad_norm: 0.54, learning_rate: 0.00004 },
          { step: 60, loss: 0.74, eval_loss: 0.86, grad_norm: 0.48, learning_rate: 0.00001 },
        ],
      }),
      adapterConfigJson: JSON.stringify({ peft_type: 'LORA', r: 16, lora_alpha: 32 }),
      artifactManifestJson: JSON.stringify({
        artifact_files: {
          'adapter_model.safetensors': { size_bytes: 167772160, sha256: 'a'.repeat(64) },
        },
      }),
    });
    assert.equal(good.verdict, 'VERIFIED_AUTHENTIC');
    assert.equal(good.fraudRiskLevel, 'LOW');
    assert.ok(good.efficiencyScore >= 85);
    assert.equal(good.auditSealSha256.length, 64);

    // 2. Reject synthetic linear fake loss curve
    const linearFake = auditTrainingRun({
      provenance: 'External Deliverable Audit',
      trainerStateJson: JSON.stringify({
        log_history: [
          { step: 10, loss: 2.0, grad_norm: 1.0, learning_rate: 0.0002 },
          { step: 20, loss: 1.8, grad_norm: 1.0, learning_rate: 0.0002 },
          { step: 30, loss: 1.6, grad_norm: 1.0, learning_rate: 0.0002 },
          { step: 40, loss: 1.4, grad_norm: 1.0, learning_rate: 0.0002 },
          { step: 50, loss: 1.2, grad_norm: 1.0, learning_rate: 0.0002 },
          { step: 60, loss: 1.0, grad_norm: 1.0, learning_rate: 0.0002 },
        ],
      }),
    });
    assert.equal(linearFake.verdict, 'REJECTED_SUSPICIOUS_OR_FAKE');
    assert.ok(linearFake.checks.some((c) => c.id === 'synthetic_linear_curve' && c.status === 'fail'));

    // 3. Reject dummy all-zero .k3l weights binary
    const dummyK3l = Buffer.alloc(128);
    dummyK3l.writeUInt32LE(0x004c334b, 0); // K3L_MAGIC ("K3L\0")
    dummyK3l.writeUInt32LE(1, 4);
    dummyK3l.writeUInt32LE(8, 8);
    dummyK3l.writeUInt32LE(2, 12);
    dummyK3l.writeUInt32LE(4, 16);
    dummyK3l.writeUInt32LE(64, 20);
    dummyK3l.writeUInt32LE(64, 24);
    dummyK3l.writeUInt32LE(32, 28);
    const dummyRes = auditTrainingRun({
      provenance: 'External Deliverable Audit',
      artifactBuffer: dummyK3l,
    });
    assert.equal(dummyRes.verdict, 'REJECTED_SUSPICIOUS_OR_FAKE');
    assert.ok(dummyRes.checks.some((c) => c.id === 'binary_weights' && c.status === 'fail'));
  });
});

describe('Agent Factory Test Console Runner', () => {
  test('executes local RAG + Memory + Tool pipeline without requiring external LLM billing', async () => {
    const db = loadDb();
    const targetAgent = db.agents[0];
    assert.ok(targetAgent);
    const res = await runAgentTest({
      agentId: targetAgent.id,
      message: 'Explain Unsloth QLoRA and price elasticity of demand',
      mode: 'rag-tool',
      includeAllWorkspaceKnowledge: true,
    });
    assert.equal(res.mode, 'rag-tool');
    assert.ok(res.retrievedChunks.length >= 1);
    assert.ok(res.toolTraces.length >= 1);
    assert.ok(res.reply.includes('Retrieved Grounded Evidence'));
  });

  test('blocks cloud metadata endpoints in endpoint mode', async () => {
    const db = loadDb();
    const targetAgent = db.agents[0];
    assert.ok(targetAgent);
    await assert.rejects(
      () =>
        runAgentTest({
          agentId: targetAgent.id,
          message: 'Test SSFR guard',
          mode: 'endpoint',
          endpointUrl: 'http://169.254.169.254/latest/meta-data',
        }),
      /Invalid or blocked endpoint URL/
    );
  });
});




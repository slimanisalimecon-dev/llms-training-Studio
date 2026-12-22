export type NavSection =
  | 'overview'
  | 'visual-builder'
  | 'model-hub'
  | 'unsloth-training'
  | 'dataset-studio'
  | 'notebook-generator'
  | 'training-jobs'
  | 'training-terminal'
  | 'experiments'
  | 'model-comparison'
  | 'evaluation'
  | 'checkpoints'
  | 'my-models'
  | 'agent-studio'
  | 'agent-data-gen'
  | 'agent-perf-lab'
  | 'multi-agent'
  | 'rl-lab'
  | 'knowledge-studio'
  | 'research-studio'
  | 'marketplace'
  | 'inference-playground'
  | 'deployment'
  | 'gpu-resources'
  | 'storage'
  | 'team-admin'
  | 'developer-api'
  | 'api-connections'
  | 'settings';

export type Language = 'en' | 'ar' | 'fr';
export type ThemeMode = 'dark' | 'light';

export interface Project {
  id: string;
  name: string;
  description: string;
  tags: string[];
  createdAt: string;
  updatedAt: string;
  archived?: boolean;
}

export type UnslothMethod =
  | 'QLoRA'
  | 'LoRA'
  | 'SFT'
  | 'DPO'
  | 'ORPO'
  | 'GRPO'
  | 'Continued Pretraining'
  | 'Full Fine-Tuning';

export type ComputeProvider =
  | 'google-colab'
  | 'kaggle'
  | 'local-gpu'
  | 'runpod'
  | 'vast-ai'
  | 'lambda-cloud';

export type JobStatus =
  | 'Draft'
  | 'Configured'
  | 'Notebook Exported'
  | 'Externally Running'
  | 'Imported Metrics'
  | 'Completed'
  | 'Failed'
  | 'Cancelled'
  | 'Interrupted';

export interface ModelCatalogItem {
  id: string;
  name: string;
  author: string;
  family: string;
  architecture: string;
  paramsBillion: number;
  quantization: string;
  license: string;
  downloads: number;
  likes: number;
  pipelineTag: string;
  unslothCompatible: 'Verified' | 'Compatible' | 'Verify Manually';
  estVramQloraGb: number;
  estVramLoraGb: number;
  estVramFullGb: number;
  recommendedGpu: string;
  description: string;
  hfUrl: string;
  source: 'Live Hugging Face Hub' | 'Official Unsloth Catalog';
  domains?: string[];
  useCase?: string;
  favorite?: boolean;
}

export interface DatasetRow {
  [key: string]: string | number | boolean | null | undefined;
}

export interface DatasetRecord {
  id: string;
  projectId: string;
  name: string;
  format: 'JSONL' | 'JSON' | 'CSV' | 'TXT' | 'Parquet';
  templateType:
    | 'Instruction/Response'
    | 'Chat Conversations'
    | 'Question/Answer'
    | 'System/User/Assistant'
    | 'Preference Pairs'
    | 'Tool Calling'
    | 'Agent Trajectories';
  version: string;
  sizeBytes: number;
  rowCount: number;
  estimatedTokens: number;
  trainSplit: number;
  valSplit: number;
  testSplit: number;
  status: 'Ready' | 'Needs Cleaning' | 'Validated';
  tags: string[];
  classDistribution: { label: string; count: number; color: string }[];
  validationIssues: {
    duplicates: number;
    missingFields: number;
    invalidLines: number;
    notes: string[];
  };
  sampleRows: DatasetRow[];
  rawContent: string;
  source: 'Uploaded' | 'Built-in Template' | 'Hugging Face';
  versionHistory: { version: string; note: string; author: string; timestamp: string }[];
  createdAt: string;
  updatedAt: string;
}

export interface TrainingConfig {
  baseModelId: string;
  baseModelName: string;
  datasetId: string;
  datasetName: string;
  validationDatasetId?: string;
  method: UnslothMethod;
  provider: ComputeProvider;
  learningRate: number;
  batchSize: number;
  gradientAccumulation: number;
  epochs: number;
  maxSteps: number;
  maxSeqLength: number;
  optimizer: string;
  scheduler: string;
  loraRank: number;
  loraAlpha: number;
  loraDropout: number;
  weightDecay: number;
  warmupSteps: number;
  seed: number;
  precision: 'bf16' | 'fp16' | '4bit-nf4' | '8bit';
  checkpointSteps: number;
  evalSteps: number;
  gradientCheckpointing: 'unsloth' | 'true' | 'false';
  chatTemplate: string;
  exportFormat: 'lora_adapter' | 'merged_16bit' | 'gguf_q4_k_m' | 'safetensors';
  pushToHub: boolean;
  hubRepoId: string;
  rewardFunctionCode?: string;
}

export interface MetricPoint {
  step: number;
  epoch?: number;
  trainLoss?: number;
  valLoss?: number;
  learningRate?: number;
  gradNorm?: number;
  rewardScore?: number;
  winRate?: number;
  drawRate?: number;
  advStdRaw?: number;
  tokensPerSec?: number;
  vramGb?: number;
}

export interface TrainingJob {
  id: string;
  projectId: string;
  name: string;
  description: string;
  method: UnslothMethod;
  provider: ComputeProvider;
  status: JobStatus;
  provenance: 'Reference Example' | 'User Notebook Export' | 'Imported Real Metrics';
  config: TrainingConfig;
  progressPct: number;
  currentStep: number;
  totalSteps: number;
  latestTrainLoss?: number;
  latestValLoss?: number;
  durationSec: number;
  metrics: MetricPoint[];
  logs: string[];
  color: string;
  notebookId?: string;
  visibleInExperiments: boolean;
  priority?: 'Low' | 'Normal' | 'High';
  retryCount?: number;
  createdAt: string;
  updatedAt: string;
}

export interface NotebookRecord {
  id: string;
  projectId: string;
  jobId?: string;
  title: string;
  target: 'google-colab' | 'kaggle' | 'python-script';
  method: UnslothMethod;
  modelId: string;
  datasetName: string;
  config: TrainingConfig;
  ipynbJson: string;
  pythonScript: string;
  configJson: string;
  validationStatus: 'Valid JSON / Syntax Verified';
  createdAt: string;
}

export interface CheckpointRecord {
  id: string;
  projectId: string;
  jobId: string;
  jobName: string;
  step: number;
  name: string;
  format: 'LoRA Adapter' | 'Safetensors' | 'Merged 16-bit' | 'GGUF Q4_K_M';
  sizeMb: number;
  trainLoss?: number;
  valLoss?: number;
  storageBackend: 'Local Workspace' | 'S3-Compatible' | 'Hugging Face Hub';
  source: 'Imported Metadata' | 'Reference Example';
  createdAt: string;
}

export interface RegisteredModel {
  id: string;
  projectId: string;
  name: string;
  baseModelId: string;
  version: string;
  method: UnslothMethod;
  formats: string[];
  sizeGb: number;
  checkpointId?: string;
  license: string;
  privacy: 'Private' | 'Public';
  hubRepoUrl?: string;
  description: string;
  createdAt: string;
}

export interface EvaluationResult {
  id: string;
  projectId: string;
  name: string;
  taskType: 'Classification' | 'QA' | 'Instruction' | 'Summarization' | 'Code' | 'RL Preference';
  baseModelName: string;
  candidateModelName: string;
  datasetName: string;
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1?: number;
    perplexity?: number;
    bleu?: number;
    rougeL?: number;
    latencyMs?: number;
  };
  sampleComparisons: {
    prompt: string;
    baseResponse: string;
    candidateResponse: string;
  }[];
  source: 'Reference Benchmark' | 'User Evaluation';
  createdAt: string;
}

export interface AgentRecord {
  id: string;
  projectId: string;
  name: string;
  role: string;
  description: string;
  objectives: string;
  systemPrompt: string;
  modelId: string;
  modelLabel: string;
  isFineTuned: boolean;
  tools: string[];
  knowledgeSourceIds: string[];
  memoryEnabled: boolean;
  requireHumanApproval: boolean;
  improvementMethod: 'Prompt Only' | 'RAG Grounded' | 'QLoRA Fine-Tuned';
  temperature: number;
  attachedSkillIds?: string[];
  version?: string;
  createdAt: string;
  updatedAt: string;
}

export interface WorkflowNodeData {
  label: string;
  nodeType: 'agent' | 'tool' | 'mcp' | 'knowledge' | 'condition' | 'approval' | 'end' | 'note';
  subtitle?: string;
  agentId?: string;
  instructions?: string;
  model?: string;
  expression?: string;
  toolName?: string;
  knowledgeDocs?: number;
  [key: string]: unknown;
}

export interface WorkflowRecord {
  id: string;
  projectId: string;
  name: string;
  description: string;
  category?: 'training' | 'evaluation' | 'agent-training';
  domain?: string;
  recommendedModelId?: string;
  status: 'Draft' | 'Published';
  nodes: {
    id: string;
    type: string;
    position: { x: number; y: number };
    data: WorkflowNodeData;
  }[];
  edges: {
    id: string;
    source: string;
    target: string;
    label?: string;
    animated?: boolean;
  }[];
  executionLogs: { timestamp: string; node: string; status: string; detail: string }[];
  updatedAt: string;
}

export interface KnowledgeSource {
  id: string;
  projectId: string;
  name: string;
  type: 'TXT' | 'Markdown' | 'CSV' | 'JSON' | 'PDF Notes';
  sizeBytes: number;
  chunkSize: number;
  chunkCount: number;
  chunks: { id: string; index: number; text: string; tokens: number }[];
  linkedAgentIds: string[];
  embeddingBackend: 'Local Keyword/TF-IDF' | 'Open-Source bge-small (planned)';
  createdAt: string;
}

export interface DeploymentRecord {
  id: string;
  projectId: string;
  name: string;
  modelId: string;
  modelName: string;
  engine: 'vLLM' | 'llama.cpp' | 'Transformers';
  target: 'Local Inference' | 'User GPU Server' | 'OpenAI-Compatible Container';
  endpointUrl: string;
  status: 'Configured' | 'Stopped' | 'Draft';
  rateLimitRpm: number;
  maskedApiKey: string;
  launchCommand: string;
  requestsCount: number;
  createdAt: string;
}

export interface ApiConnection {
  id: string;
  provider:
    | 'huggingface'
    | 'runpod'
    | 'vast-ai'
    | 'lambda-cloud'
    | 's3-storage'
    | 'google-cloud'
    | 'openai-compatible';
  label: string;
  endpoint?: string;
  maskedSecret: string;
  status: 'Connected' | 'Verified' | 'Not Configured' | 'Error';
  lastChecked?: string;
  notes?: string;
}

export interface StudioNotification {
  id: string;
  type: 'training' | 'checkpoint' | 'export' | 'agent-eval' | 'deployment' | 'system';
  title: string;
  detail: string;
  read: boolean;
  createdAt: string;
}

export type TeamRole = 'Owner' | 'Administrator' | 'Developer' | 'Researcher' | 'Viewer';

export interface TeamMember {
  id: string;
  name: string;
  email: string;
  role: TeamRole;
  workspaceType: 'Personal' | 'Team';
  joinedAt: string;
}

export interface AuditLogEntry {
  id: string;
  actor: string;
  action: string;
  target: string;
  createdAt: string;
}

export interface AgentDataSample {
  id: string;
  projectId: string;
  category:
    | 'Tool Selection'
    | 'Function Calling'
    | 'Multi-Step Task'
    | 'Agent Trajectory'
    | 'Task Planning'
    | 'Error Recovery'
    | 'Structured Output';
  prompt: string;
  toolName?: string;
  toolArgsJson?: string;
  expectedResponse: string;
  rejectedResponse?: string;
  validated: boolean;
  source: 'Manual' | 'Synthetic (LLM)';
  createdAt: string;
}

export interface AgentEvalTask {
  id: string;
  projectId: string;
  agentId: string;
  agentName: string;
  taskName: string;
  inputPrompt: string;
  modelResponse: string;
  selectedTool: string;
  toolArguments: string;
  toolResult: string;
  finalAnswer: string;
  taskCompleted: boolean;
  toolCorrect: boolean;
  latencyMs: number;
  tokensUsed: number;
  humanRating?: 'Approved' | 'Needs Improvement' | 'Rejected';
  humanNotes?: string;
  createdAt: string;
}

export interface RetentionPolicy {
  autoDeleteEnabled: boolean;
  keepCheckpointsDays: number;
  keepLogsDays: number;
  quotaGb: number;
}

export type ResearchSourceType =
  | 'PDF'
  | 'DOCX'
  | 'PPTX'
  | 'TXT'
  | 'Markdown'
  | 'CSV'
  | 'XLSX'
  | 'JSON'
  | 'HTML'
  | 'URL'
  | 'YouTube'
  | 'Audio';

export interface ResearchChunk {
  id: string;
  sourceId: string;
  sourceName: string;
  index: number;
  pageNumber: number;
  sectionHeading: string;
  text: string;
  tokens: number;
  keywords: string[];
}

export interface ResearchSource {
  id: string;
  projectId: string;
  folder: string;
  name: string;
  type: ResearchSourceType;
  originUrl?: string;
  sizeBytes: number;
  pageCount: number;
  wordCount: number;
  language: 'ar' | 'fr' | 'en' | 'mixed';
  status: 'Indexed' | 'Needs OCR' | 'Partial' | 'Error';
  notes: string[];
  chunkSize: number;
  chunkOverlap: number;
  chunks: ResearchChunk[];
  selectedForChat: boolean;
  createdAt: string;
}

export interface ResearchCitation {
  refIndex: number;
  sourceId: string;
  sourceName: string;
  pageNumber: number;
  sectionHeading: string;
  excerpt: string;
  score: number;
}

export interface ResearchMessage {
  id: string;
  projectId: string;
  role: 'user' | 'assistant';
  content: string;
  citations: ResearchCitation[];
  groundingMode?: 'Gemini Source-Grounded' | 'Extractive Local Fallback';
  sourceIdsUsed: string[];
  createdAt: string;
}

export interface ResearchOutput {
  id: string;
  projectId: string;
  type:
    | 'Research Report'
    | 'Summary'
    | 'Study Guide'
    | 'FAQ'
    | 'Flashcards'
    | 'Quiz'
    | 'Presentation Outline'
    | 'Mind Map'
    | 'Literature Review'
    | 'Research Gaps'
    | 'Bibliography';
  title: string;
  content: string;
  citationStyle: 'APA' | 'Harvard' | 'Chicago' | 'IEEE';
  language: Language;
  sourceNames: string[];
  createdAt: string;
}

export interface AgentMemoryEntry {
  id: string;
  projectId: string;
  agentId: string;
  memoryType: 'Conversation' | 'Session' | 'Workspace' | 'Long-Term Knowledge' | 'User Preference';
  key: string;
  value: string;
  expiresAt?: string;
  createdAt: string;
  updatedAt: string;
}

export interface AgentTemplate {
  id: string;
  name: string;
  category: string;
  role: string;
  description: string;
  systemPrompt: string;
  recommendedTools: string[];
  suggestedTemp: number;
}

export interface SkillDefinition {
  id: string;
  slug: string;
  name: string;
  category: string;
  version: string;
  source: 'built-in' | 'custom' | 'imported';
  description: string;
  inputSchema: Record<string, string>;
  outputSchema: Record<string, string>;
  executionInstructions: string;
  requiredTools: string[];
  requiredCapabilities: string[];
  permissions: string[];
  sensitivePermissions: string[];
  timeoutSec: number;
  errorHandling: string;
  securityStatus: 'Pass' | 'Review Required' | 'Blocked';
  securityFindings: string[];
  createdAt: string;
}

export interface MarketplaceAgentPackage {
  id: string;
  name: string;
  category: string;
  role: string;
  version: string;
  source: 'built-in' | 'custom' | 'imported';
  description: string;
  systemPrompt: string;
  requiredCapabilities: string[];
  requiredTools: string[];
  requiredPermissions: string[];
  sensitivePermissions: string[];
  knowledgeRequirements: string;
  configSchema: Record<string, unknown>;
  documentation: string;
  attachedSkillIds: string[];
  evaluationTests: { name: string; input: string; expectedCriteria: string }[];
  defaultModelHint: string;
  securityStatus: 'Pass' | 'Review Required' | 'Blocked';
  securityFindings: string[];
  createdAt: string;
}

export interface MarketplaceCompatibilityReport {
  compatible: boolean;
  status: 'Compatible' | 'Warnings' | 'Blocked';
  checks: { label: string; status: 'pass' | 'warn' | 'fail'; detail: string }[];
  missingTools: string[];
  missingCapabilities: string[];
  sensitivePermissions: string[];
  securityFindings: string[];
}

export type InferenceEngineId =
  | 'unsloth'
  | 'vllm'
  | 'sglang'
  | 'llama.cpp'
  | 'ollama'
  | 'transformers'
  | 'kimi-k3-in-c';

export type ModelLoadingState =
  | 'NOT_DOWNLOADED'
  | 'DOWNLOADING'
  | 'VERIFYING'
  | 'READY'
  | 'LOADING'
  | 'LOADED'
  | 'UNLOADING'
  | 'STOPPED'
  | 'FAILED';

export type DeploymentLifecycleState =
  | 'CREATED'
  | 'VALIDATING'
  | 'PROVISIONING'
  | 'STARTING'
  | 'HEALTH_CHECK'
  | 'READY'
  | 'DEGRADED'
  | 'STOPPING'
  | 'STOPPED'
  | 'FAILED';

export type HostingMode = 'Local' | 'Temporary' | 'User-Managed' | 'External' | 'Managed';

export interface HostedDeployment {
  id: string;
  projectId: string;
  name: string;
  modelId: string;
  modelName: string;
  engine: InferenceEngineId;
  runtimeVersion: string;
  mode: HostingMode;
  endpointUrl: string;
  quantization: string;
  contextLength: number;
  maxConcurrency: number;
  lifecycleState: DeploymentLifecycleState;
  lastHealthOk: boolean;
  lastHealthCheckAt?: string;
  lastHealthDetail?: string;
  apiCallsCount: number;
  logs: string[];
  createdAt: string;
  updatedAt: string;
}

export interface GatewayApiKey {
  id: string;
  name: string;
  keyPrefix: string;
  keyHash: string; // SHA-256 non-reversible hash; plaintext key NEVER persisted
  allowedModelIds: string[];
  rateLimitRpm: number;
  revoked: boolean;
  requestsCount: number;
  createdAt: string;
  lastUsedAt?: string;
}

// ---------- Part 8: Multi-Tenant, Operations, Providers, Storage, Queue, Backups ----------
export type SubscriptionPlanId = 'Free' | 'Individual' | 'Pro' | 'Team' | 'Enterprise';

export interface PlanQuotaConfig {
  id: SubscriptionPlanId;
  label: string;
  storageQuotaGb: number;
  maxWorkspaces: number;
  maxMembers: number;
  maxActiveJobs: number;
  maxConcurrentTasks: number;
  maxInferenceRpm: number;
  maxApiKeys: number;
  freeFirstOnly: boolean;
  notes: string;
}

export interface OrganizationRecord {
  id: string;
  name: string;
  slug: string;
  plan: SubscriptionPlanId;
  status: 'Active' | 'Suspended';
  ownerEmail: string;
  workspaceIds: string[];
  storageUsedMb: number;
  createdAt: string;
}

export type ComputeProviderCategory =
  | 'local-machine'
  | 'google-colab'
  | 'kaggle'
  | 'user-managed-server'
  | 'external-gpu'
  | 'managed-gpu-future';

export interface ComputeCapabilities {
  gpuAvailable: boolean;
  gpuMemoryMb: number | null;
  supportedAccelerators: string[];
  persistentStorage: boolean;
  remoteExecution: boolean;
  supportsTraining: boolean;
  supportsInference: boolean;
}

export interface ComputeProviderSpec {
  id: string;
  name: string;
  category: ComputeProviderCategory;
  integrationMode: 'Notebook + Artifact Import' | 'Direct Verified API' | 'Local Inspection' | 'Planned';
  verificationStatus: 'Verified' | 'Not Verified' | 'Unavailable';
  paidConfirmationRequired: boolean;
  capabilities: ComputeCapabilities;
  limitsNote: string;
}

export interface StorageObjectRecord {
  id: string;
  orgId: string;
  workspaceId: string;
  category:
    | 'dataset'
    | 'document'
    | 'model_artifact'
    | 'adapter'
    | 'checkpoint'
    | 'evaluation_report'
    | 'notebook'
    | 'agent_config'
    | 'workflow_definition';
  backend: 'Local Dev' | 'S3-Compatible' | 'User-Managed';
  name: string;
  version: string;
  sizeBytes: number;
  sha256: string;
  downloadPermission: 'org-private' | 'workspace-only' | 'public';
  createdAt: string;
}

export type QueueJobCategory =
  | 'document_processing'
  | 'dataset_processing'
  | 'notebook_generation'
  | 'training_orchestration'
  | 'model_download'
  | 'model_evaluation'
  | 'inference'
  | 'artifact_validation'
  | 'agent_execution'
  | 'workflow_execution';

export type QueueJobState = 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'RETRYING' | 'FAILED' | 'CANCELLED' | 'DEAD_LETTER';

export interface QueueJobRecord {
  id: string;
  orgId: string;
  userId: string;
  category: QueueJobCategory;
  priority: 'Low' | 'Normal' | 'High';
  state: QueueJobState;
  idempotencyKey: string;
  idempotent: boolean;
  attempts: number;
  maxRetries: number;
  backoffMs: number;
  nextRetryAt?: string;
  timeoutSec: number;
  diagnosticError?: string;
  payloadSummary: string;
  createdAt: string;
  updatedAt: string;
}

export interface BackupSnapshotRecord {
  id: string;
  scope: 'full-metadata' | 'config' | 'artifact-manifest';
  checksumSha256: string;
  sizeBytes: number;
  itemCounts: Record<string, number>;
  verified: boolean;
  verifiedAt?: string;
  fileName: string;
  createdAt: string;
}

export interface PlatformAnnouncement {
  id: string;
  title: string;
  message: string;
  severity: 'info' | 'warning' | 'maintenance';
  active: boolean;
  createdAt: string;
}

export interface NotificationPreferences {
  inAppEnabled: boolean;
  emailEnabled: boolean;
  trainingComplete: boolean;
  trainingFailed: boolean;
  artifactImport: boolean;
  deploymentStatus: boolean;
  workflowCompletion: boolean;
  securityAlerts: boolean;
}

export interface StudioDatabase {
  projects: Project[];
  favoriteModelIds: string[];
  datasets: DatasetRecord[];
  jobs: TrainingJob[];
  notebooks: NotebookRecord[];
  checkpoints: CheckpointRecord[];
  registeredModels: RegisteredModel[];
  evaluations: EvaluationResult[];
  agents: AgentRecord[];
  workflows: WorkflowRecord[];
  knowledgeSources: KnowledgeSource[];
  deployments: DeploymentRecord[];
  connections: ApiConnection[];
  notifications: StudioNotification[];
  teamMembers: TeamMember[];
  auditLogs: AuditLogEntry[];
  agentDataSamples: AgentDataSample[];
  agentEvalTasks: AgentEvalTask[];
  retentionPolicy: RetentionPolicy;
  researchSources?: ResearchSource[];
  researchMessages?: ResearchMessage[];
  researchOutputs?: ResearchOutput[];
  agentMemories?: AgentMemoryEntry[];
  customSkills?: SkillDefinition[];
  customMarketplaceAgents?: MarketplaceAgentPackage[];
  hostedDeployments?: HostedDeployment[];
  gatewayApiKeys?: GatewayApiKey[];
  organizations?: OrganizationRecord[];
  planQuotas?: PlanQuotaConfig[];
  storageObjects?: StorageObjectRecord[];
  queueJobs?: QueueJobRecord[];
  backupSnapshots?: BackupSnapshotRecord[];
  announcements?: PlatformAnnouncement[];
  notificationPrefs?: NotificationPreferences;
  suspendedMemberIds?: string[];
  domainAgentsSeeded?: boolean;
  systemErrors?: { id: string; code: string; route: string; message: string; createdAt: string }[];
  secretsVault: Record<string, string>; // Encrypted at rest, NEVER sent to frontend
}

import { useCallback, useEffect, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import { ErrorBoundary } from './components/ErrorBoundary';
import { StudioShell } from './components/StudioShell';
import { auth, signInWithGoogle, signOutUser } from './firebase';
import { syncUserProfile } from './lib/firestoreSync';
import { AgentDataGenView } from './components/views/AgentDataGenView';
import { AgentPerfLabView } from './components/views/AgentPerfLabView';
import { AgentStudioView } from './components/views/AgentStudioView';
import { ApiConnectionsView } from './components/views/ApiConnectionsView';
import { CheckpointsView } from './components/views/CheckpointsView';
import { DatasetStudioView } from './components/views/DatasetStudioView';
import { DeploymentView } from './components/views/DeploymentView';
import { DeveloperApiView } from './components/views/DeveloperApiView';
import { EvaluationView } from './components/views/EvaluationView';
import { ExperimentsView } from './components/views/ExperimentsView';
import { GpuResourcesView } from './components/views/GpuResourcesView';
import { KnowledgeStudioView } from './components/views/KnowledgeStudioView';
import { ModelComparisonView } from './components/views/ModelComparisonView';
import { MarketplaceView } from './components/views/MarketplaceView';
import { InferencePlaygroundView } from './components/views/InferencePlaygroundView';
import { ModelHubView } from './components/views/ModelHubView';
import { MultiAgentLabView } from './components/views/MultiAgentLabView';
import { MyModelsView } from './components/views/MyModelsView';
import { NotebookGeneratorView } from './components/views/NotebookGeneratorView';
import { OverviewView } from './components/views/OverviewView';
import { RLLabView } from './components/views/RLLabView';
import { ResearchStudioView } from './components/views/ResearchStudioView';
import { SettingsView } from './components/views/SettingsView';
import { StorageView } from './components/views/StorageView';
import { TeamAdminView } from './components/views/TeamAdminView';
import { TrainingJobsView } from './components/views/TrainingJobsView';
import { TrainingTerminalView } from './components/views/TrainingTerminalView';
import { UnslothTrainingView, type TrainingPreset } from './components/views/UnslothTrainingView';
import { VisualBuilderView } from './components/views/VisualBuilderView';
import type {
  Language,
  ModelCatalogItem,
  NavSection,
  NotebookRecord,
  StudioDatabase,
  ThemeMode,
  TrainingJob,
} from './types';

type ClientDb = Omit<StudioDatabase, 'secretsVault'> & { geminiConfigured?: boolean };

export default function App() {
  const [db, setDb] = useState<ClientDb | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeNav, setActiveNav] = useState<NavSection>('overview');
  const [activeProjectId, setActiveProjectId] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<ModelCatalogItem | null>(null);
  const [selectedPreset, setSelectedPreset] = useState<TrainingPreset | null>(null);
  const [selectedNotebookId, setSelectedNotebookId] = useState<string | null>(null);
  const [authUser, setAuthUser] = useState<User | null>(null);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      return localStorage.getItem('ucs_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const [lang, setLang] = useState<Language>(() => {
    try {
      const saved = localStorage.getItem('ucs_lang');
      return saved === 'ar' || saved === 'fr' ? saved : 'en';
    } catch {
      return 'en';
    }
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') root.classList.add('dark');
    else root.classList.remove('dark');
    try {
      localStorage.setItem('ucs_theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem('ucs_lang', lang);
    } catch {
      // ignore storage errors
    }
  }, [lang]);

  const loadWorkspace = useCallback(async () => {
    try {
      const res = await fetch('/api/workspace');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as ClientDb;
      setDb(data);
      setError(null);
      setActiveProjectId((prev) =>
        prev && data.projects.some((p) => p.id === prev)
          ? prev
          : data.projects[0]?.id || ''
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load workspace');
    }
  }, []);

  useEffect(() => {
    loadWorkspace();
  }, [loadWorkspace]);

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, (user) => {
      setAuthUser(user);
      if (user) {
        syncUserProfile(user).catch(() => {});
      }
    });
    return unsub;
  }, []);

  function handleNotebookGenerated(nb: NotebookRecord, _job?: TrainingJob | null) {
    loadWorkspace();
    setSelectedNotebookId(nb.id);
    setActiveNav('notebook-generator');
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#0b0d12] text-slate-100 p-6">
        <div className="max-w-md text-center space-y-3">
          <h1 className="text-lg font-display font-semibold">Workspace Unavailable</h1>
          <p className="text-xs text-slate-400">{error}</p>
          <button
            onClick={loadWorkspace}
            className="px-4 py-2 rounded-md bg-emerald-600 text-xs font-medium text-white"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (!db) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#0b0d12] text-slate-400 text-xs font-mono">
        Loading Unsloth Cloud Studio...
      </div>
    );
  }

  const projectId = activeProjectId || db.projects[0]?.id || '';

  return (
    <ErrorBoundary>
      <StudioShell
        activeNav={activeNav}
        onSelectNav={setActiveNav}
        projects={db.projects}
        activeProjectId={projectId}
        onSelectProject={setActiveProjectId}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        lang={lang}
        onToggleLang={() => setLang((l) => (l === 'en' ? 'ar' : l === 'ar' ? 'fr' : 'en'))}
        geminiConfigured={Boolean(db.geminiConfigured)}
        notifications={db.notifications || []}
        onMarkNotificationsRead={async () => {
          await fetch('/api/notifications/mark-read', { method: 'POST' });
          loadWorkspace();
        }}
        authUser={authUser}
        onSignIn={() => {
          signInWithGoogle().catch(() => {});
        }}
        onSignOut={() => {
          signOutUser().catch(() => {});
        }}
      >
      {activeNav === 'overview' && (
        <OverviewView db={db} lang={lang} onNavigate={setActiveNav} />
      )}
      {activeNav === 'visual-builder' && (
        <VisualBuilderView
          projectId={projectId}
          datasets={db.datasets}
          onGenerated={handleNotebookGenerated}
          onNavigate={setActiveNav}
        />
      )}
      {activeNav === 'model-hub' && (
        <ModelHubView
          onSelectForTraining={(model) => {
            setSelectedPreset(null);
            setSelectedModel(model);
            setActiveNav('unsloth-training');
          }}
        />
      )}
      {activeNav === 'unsloth-training' && (
        <UnslothTrainingView
          projectId={projectId}
          datasets={db.datasets}
          initialModel={selectedModel}
          initialPreset={selectedPreset}
          onGenerated={handleNotebookGenerated}
        />
      )}
      {activeNav === 'dataset-studio' && (
        <DatasetStudioView
          projectId={projectId}
          datasets={db.datasets}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'notebook-generator' && (
        <NotebookGeneratorView
          notebooks={db.notebooks}
          selectedNotebookId={selectedNotebookId}
          onSelectNotebook={setSelectedNotebookId}
          onOpenTraining={() => setActiveNav('unsloth-training')}
        />
      )}
      {activeNav === 'training-jobs' && (
        <TrainingJobsView
          jobs={db.jobs}
          onRefresh={loadWorkspace}
          onOpenNotebook={(nbId) => {
            if (nbId) setSelectedNotebookId(nbId);
            setActiveNav('notebook-generator');
          }}
        />
      )}
      {activeNav === 'experiments' && (
        <ExperimentsView jobs={db.jobs} onRefresh={loadWorkspace} />
      )}
      {activeNav === 'evaluation' && (
        <EvaluationView
          projectId={projectId}
          evaluations={db.evaluations}
          models={db.registeredModels}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'checkpoints' && (
        <CheckpointsView
          projectId={projectId}
          checkpoints={db.checkpoints}
          jobs={db.jobs}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'my-models' && (
        <MyModelsView
          projectId={projectId}
          models={db.registeredModels}
          authUser={authUser}
          onRefresh={loadWorkspace}
          onNavigate={setActiveNav}
        />
      )}
      {activeNav === 'agent-studio' && (
        <AgentStudioView
          projectId={projectId}
          agents={db.agents}
          models={db.registeredModels}
          knowledgeSources={db.knowledgeSources}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'multi-agent' && (
        <MultiAgentLabView
          projectId={projectId}
          lang={lang}
          workflows={db.workflows}
          agents={db.agents}
          onRefresh={loadWorkspace}
          onNavigate={setActiveNav}
          onLaunchTrainingPreset={(preset) => {
            setSelectedModel(null);
            setSelectedPreset(preset);
            setActiveNav('unsloth-training');
          }}
        />
      )}
      {activeNav === 'rl-lab' && (
        <RLLabView
          projectId={projectId}
          jobs={db.jobs}
          onGenerated={handleNotebookGenerated}
        />
      )}
      {activeNav === 'knowledge-studio' && (
        <KnowledgeStudioView
          projectId={projectId}
          sources={db.knowledgeSources}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'research-studio' && (
        <ResearchStudioView
          projectId={projectId}
          lang={lang}
          onRefreshWorkspace={loadWorkspace}
          onNavigate={setActiveNav}
        />
      )}
      {activeNav === 'marketplace' && (
        <MarketplaceView
          projectId={projectId}
          models={db.registeredModels}
          knowledgeSources={db.knowledgeSources}
          onRefreshWorkspace={loadWorkspace}
          onNavigate={setActiveNav}
        />
      )}
      {activeNav === 'inference-playground' && (
        <InferencePlaygroundView
          projectId={projectId}
          models={db.registeredModels}
          onRefreshWorkspace={loadWorkspace}
        />
      )}
      {activeNav === 'deployment' && (
        <DeploymentView
          projectId={projectId}
          deployments={db.deployments}
          models={db.registeredModels}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'gpu-resources' && (
        <GpuResourcesView onNavigate={setActiveNav} />
      )}
      {activeNav === 'api-connections' && (
        <ApiConnectionsView connections={db.connections} onRefresh={loadWorkspace} />
      )}
      {activeNav === 'training-terminal' && (
        <TrainingTerminalView jobs={db.jobs} onRefresh={loadWorkspace} />
      )}
      {activeNav === 'model-comparison' && (
        <ModelComparisonView
          models={db.registeredModels}
          jobs={db.jobs}
          evaluations={db.evaluations}
        />
      )}
      {activeNav === 'agent-data-gen' && (
        <AgentDataGenView
          projectId={projectId}
          samples={db.agentDataSamples || []}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'agent-perf-lab' && (
        <AgentPerfLabView
          projectId={projectId}
          agents={db.agents}
          tasks={db.agentEvalTasks || []}
          onRefresh={loadWorkspace}
        />
      )}
      {activeNav === 'storage' && <StorageView />}
      {activeNav === 'team-admin' && (
        <TeamAdminView members={db.teamMembers || []} onRefresh={loadWorkspace} />
      )}
      {activeNav === 'developer-api' && <DeveloperApiView />}
      {activeNav === 'settings' && (
        <SettingsView
          projects={db.projects}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          lang={lang}
          onToggleLang={() => setLang((l) => (l === 'en' ? 'ar' : l === 'ar' ? 'fr' : 'en'))}
          onRefresh={loadWorkspace}
        />
      )}
    </StudioShell>
    </ErrorBoundary>
  );
}

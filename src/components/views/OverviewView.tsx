import React from 'react';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Bot,
  Boxes,
  BrainCircuit,
  Cloud,
  Database,
  FileCode2,
  GitBranch,
  LayoutDashboard,
  Rocket,
  Sliders,
} from 'lucide-react';
import type { Language, NavSection, StudioDatabase } from '../../types';

interface OverviewViewProps {
  db: Omit<StudioDatabase, 'secretsVault'>;
  lang: Language;
  onNavigate: (nav: NavSection) => void;
}

const LAUNCH_MODULES: { id: NavSection; title: string; subtitle: string; icon: React.ElementType }[] = [
  { id: 'model-hub', title: 'Model Hub', subtitle: 'Hugging Face + compatibility', icon: Boxes },
  { id: 'unsloth-training', title: 'Unsloth Training', subtitle: 'QLoRA, LoRA, SFT, DPO, GRPO', icon: Sliders },
  { id: 'dataset-studio', title: 'Dataset Studio', subtitle: 'JSONL/CSV validator & splits', icon: Database },
  { id: 'notebook-generator', title: 'Notebook Generator', subtitle: 'Colab & Kaggle .ipynb exports', icon: FileCode2 },
  { id: 'experiments', title: 'Experiments', subtitle: 'Multi-run loss & metric curves', icon: BarChart3 },
  { id: 'training-jobs', title: 'Training Jobs', subtitle: 'Lifecycle & real log import', icon: Activity },
  { id: 'agent-studio', title: 'Agent Studio', subtitle: 'Fine-tuned & RAG agents', icon: Bot },
  { id: 'multi-agent', title: 'Multi-Agent Lab', subtitle: 'Visual React Flow canvas', icon: GitBranch },
  { id: 'rl-lab', title: 'RL Laboratory', subtitle: 'GRPO & preference rewards', icon: BrainCircuit },
  { id: 'deployment', title: 'Model Deployment', subtitle: 'vLLM, llama.cpp & API keys', icon: Rocket },
];

const PIPELINE_STEPS: { step: number; title: string; titleAr: string; nav: NavSection }[] = [
  { step: 1, title: 'Choose Hugging Face Model', titleAr: 'اختيار نموذج من Hugging Face', nav: 'model-hub' },
  { step: 2, title: 'Upload Dataset', titleAr: 'رفع وتحضير البيانات', nav: 'dataset-studio' },
  { step: 3, title: 'Configure QLoRA / LoRA', titleAr: 'ضبط إعدادات QLoRA / LoRA', nav: 'unsloth-training' },
  { step: 4, title: 'Generate Colab / Kaggle Notebook', titleAr: 'توليد دفتر Colab أو Kaggle', nav: 'notebook-generator' },
  { step: 5, title: 'Run Unsloth Training', titleAr: 'تشغيل التدريب الفعلي عبر Unsloth', nav: 'training-jobs' },
  { step: 6, title: 'Import and Evaluate Model', titleAr: 'استيراد النتائج وتقييم النموذج', nav: 'evaluation' },
  { step: 7, title: 'Create AI Agent', titleAr: 'إنشاء وكيل ذكاء اصطناعي', nav: 'agent-studio' },
];

export const OverviewView: React.FC<OverviewViewProps> = ({ db, lang, onNavigate }) => {
  const realImportedCount = db.jobs.filter((j) => j.provenance === 'Imported Real Metrics').length;

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Branded Hero Banner */}
      <div className="relative overflow-hidden rounded-xl border border-slate-200 dark:border-white/[0.08] bg-[#0b0d12]">
        <img
          src="/src/assets/images/unsloth_studio_banner_1797976914899.jpg"
          alt="Unsloth Cloud Studio Banner"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-55 pointer-events-none"
        />
        <div className="relative z-10 flex flex-col md:flex-row md:items-end justify-between gap-4 p-5 lg:p-6 bg-gradient-to-r from-[#0b0d12]/90 via-[#0b0d12]/75 to-[#0b0d12]/60">
          <div className="flex items-start gap-4">
            <img
              src="/src/assets/images/unsloth_studio_logo_1797976914268.jpg"
              alt="Unsloth Cloud Studio Logo"
              referrerPolicy="no-referrer"
              className="w-12 h-12 rounded-lg object-cover border border-emerald-500/40 shrink-0 hidden sm:block"
            />
            <div>
              <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-emerald-400 mb-1">
                <span>
                  {lang === 'ar'
                    ? 'مساحة مجانية أولاً · محرك Unsloth · خادم MCP شامل'
                    : 'Free-First Workspace · Unsloth Engine · Universal MCP'}
                </span>
                <span className="text-slate-500">·</span>
                <span className="text-slate-300 font-normal">Developed by Slimani Salim</span>
              </div>
              <h1 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-white">
                UNSLOTH CLOUD STUDIO
              </h1>
              <p className="text-xs font-mono text-emerald-300/90 mt-1">
                {lang === 'ar'
                  ? 'درّب بذكاء. شغّل بلا قيود. انشر في كل مكان.'
                  : 'Train Lighter. Stream Trillions. Deploy Anywhere.'}
              </p>
              <p className="text-sm text-slate-300 mt-1.5 max-w-2xl">
                {lang === 'ar'
                  ? 'منصة متكاملة لتدريب النماذج عبر Unsloth، توليد دفاتر Colab وKaggle، تتبع التجارب، وبناء الوكلاء الذكيين.'
                  : 'Train, evaluate, and deploy fine-tuned LLMs and multi-agent workflows powered by Unsloth, Hugging Face, Google Colab, and Kaggle.'}
              </p>
            </div>
          </div>
          <button
            onClick={() => onNavigate('unsloth-training')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap shrink-0 self-start md:self-auto"
          >
            <span>{lang === 'ar' ? 'بدء تدريب جديد' : 'Configure Training'}</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: lang === 'ar' ? 'مهام التدريب' : 'Training Jobs', value: db.jobs.length, sub: `${realImportedCount} imported metrics` },
          { label: lang === 'ar' ? 'النماذج المسجلة' : 'Registered Models', value: db.registeredModels.length, sub: 'Adapters & checkpoints' },
          { label: lang === 'ar' ? 'مجموعات البيانات' : 'Datasets', value: db.datasets.length, sub: `${db.datasets.reduce((a, d) => a + d.rowCount, 0)} rows ready` },
          { label: lang === 'ar' ? 'الوكلاء النشطون' : 'AI Agents', value: db.agents.length, sub: `${db.workflows.length} visual workflow(s)` },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]"
          >
            <div className="text-xs text-slate-500 dark:text-slate-400">{kpi.label}</div>
            <div className="text-2xl font-display font-semibold tabular-nums mt-1.5 text-slate-900 dark:text-white">
              {kpi.value}
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-500 mt-1">{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* 10-Module Studio Launchpad Grid */}
      <section>
        <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100 mb-3">
          {lang === 'ar' ? 'وحدات المنصة' : 'Workspace Modules'}
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {LAUNCH_MODULES.map((m) => {
            const Icon = m.icon;
            return (
              <button
                key={m.id}
                onClick={() => onNavigate(m.id)}
                className="text-left p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] hover:border-emerald-500/50 transition-colors flex flex-col gap-2"
              >
                <div className="flex items-center justify-between w-full">
                  <Icon className="w-4 h-4 text-emerald-500" />
                  <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
                </div>
                <div>
                  <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">{m.title}</div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{m.subtitle}</div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Split: Free GPU / Engine + 7-Step Training Pipeline */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-5 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] flex flex-col justify-between gap-5">
          <div>
            <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'ar' ? 'بنية التدريب المجانية أولاً' : 'Training Workspace'}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              No mandatory paid GPU subscription or OpenAI key required to configure models, validate datasets, or generate executable Unsloth notebooks.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-4 py-4 border-y border-slate-200 dark:border-white/[0.08]">
            <div>
              <Cloud className="w-5 h-5 text-sky-500 mb-2" />
              <div className="text-sm font-semibold text-slate-900 dark:text-white">Free GPU</div>
              <div className="text-xs text-slate-500">When available (Colab / Kaggle)</div>
            </div>
            <div>
              <LayoutDashboard className="w-5 h-5 text-emerald-500 mb-2" />
              <div className="text-sm font-semibold text-slate-900 dark:text-white">Unsloth</div>
              <div className="text-xs text-slate-500">Primary Training Engine</div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => onNavigate('notebook-generator')}
              className="flex-1 px-3 py-2 text-xs font-medium rounded-md bg-slate-900 dark:bg-white/[0.06] text-white hover:bg-slate-800 dark:hover:bg-white/[0.1]"
            >
              Notebook Generator
            </button>
            <button
              onClick={() => onNavigate('settings')}
              className="flex-1 px-3 py-2 text-xs font-medium rounded-md border border-slate-200 dark:border-white/[0.12] text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.04]"
            >
              Rust Monorepo Spec
            </button>
          </div>
        </div>

        <div className="lg:col-span-7 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100 mb-3">
            {lang === 'ar' ? 'مسار التدريب (7 خطوات)' : 'Training Pipeline'}
          </h2>
          <div className="divide-y divide-slate-200 dark:divide-white/[0.06]">
            {PIPELINE_STEPS.map((s) => (
              <button
                key={s.step}
                onClick={() => onNavigate(s.nav)}
                className="w-full py-2.5 flex items-center justify-between gap-3 text-left hover:bg-slate-50 dark:hover:bg-white/[0.02] px-2 -mx-2 rounded transition-colors"
              >
                <div className="flex items-center gap-3">
                  <span className="w-6 h-6 rounded-full bg-slate-100 dark:bg-white/[0.06] text-xs font-mono tabular-nums flex items-center justify-center text-slate-600 dark:text-slate-300">
                    {s.step}
                  </span>
                  <span className="text-xs font-medium text-slate-800 dark:text-slate-200">
                    {lang === 'ar' ? s.titleAr : s.title}
                  </span>
                </div>
                <ArrowRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Quick Actions */}
      <section aria-label={lang === 'ar' ? 'إجراءات سريعة' : lang === 'fr' ? 'Actions rapides' : 'Quick actions'}>
        <div className="flex flex-wrap gap-2">
          {[
            { label: lang === 'ar' ? 'تدريب جديد' : lang === 'fr' ? 'Nouvel entraînement' : 'New Training Job', nav: 'visual-builder' as NavSection },
            { label: lang === 'ar' ? 'رفع بيانات' : lang === 'fr' ? 'Importer dataset' : 'Upload Dataset', nav: 'dataset-studio' as NavSection },
            { label: lang === 'ar' ? 'استيراد نموذج' : lang === 'fr' ? 'Importer modèle' : 'Import Model', nav: 'model-hub' as NavSection },
            { label: lang === 'ar' ? 'بحث جديد' : lang === 'fr' ? 'Nouvelle recherche' : 'New Research Project', nav: 'research-studio' as NavSection },
            { label: lang === 'ar' ? 'إنشاء وكيل' : lang === 'fr' ? 'Créer un agent' : 'Create Agent', nav: 'agent-studio' as NavSection },
            { label: lang === 'ar' ? 'تجربة الاستدلال' : lang === 'fr' ? 'Playground' : 'Open Inference Playground', nav: 'inference-playground' as NavSection },
          ].map((qa) => (
            <button
              key={qa.label}
              onClick={() => onNavigate(qa.nav)}
              className="px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#12151d] hover:border-emerald-500/50 text-xs font-medium text-slate-800 dark:text-slate-200 whitespace-nowrap shrink-0 transition-colors"
            >
              {qa.label}
            </button>
          ))}
        </div>
      </section>

      {/* Recent Training Jobs, Models & Research Documents */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className="lg:col-span-6 p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100">
              {lang === 'ar' ? 'أحدث مهام التدريب' : lang === 'fr' ? 'Tâches récentes' : 'Recent Training Jobs'}
            </h2>
            <button
              onClick={() => onNavigate('training-jobs')}
              className="text-xs text-emerald-600 dark:text-emerald-400 hover:underline"
            >
              {lang === 'ar' ? 'عرض الكل' : lang === 'fr' ? 'Tout voir' : 'View All'}
            </button>
          </div>
          {db.jobs.length === 0 ? (
            <div className="p-4 text-xs text-slate-500 border border-dashed border-slate-200 dark:border-white/[0.1] rounded-md">
              {lang === 'ar'
                ? 'لا توجد مهام تدريب بعد. ابدأ بضبط نموذج في معالج التدريب.'
                : 'No training jobs yet. Configure a model in the Visual Builder to generate an Unsloth notebook.'}
            </div>
          ) : (
            <div className="space-y-2.5">
              {db.jobs.slice(0, 4).map((job) => (
                <button
                  key={job.id}
                  onClick={() => onNavigate('training-jobs')}
                  className="w-full text-start p-3 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] hover:border-emerald-500/40 transition-colors"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-mono font-medium text-slate-900 dark:text-slate-100 truncate">
                      {job.name}
                    </span>
                    <span className="text-[11px] text-slate-500 whitespace-nowrap">{job.status}</span>
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1 flex items-center gap-2 flex-wrap tabular-nums">
                    <span>{job.method}</span>
                    <span aria-hidden="true">·</span>
                    <span>{job.provider}</span>
                    <span aria-hidden="true">·</span>
                    <span>{job.provenance}</span>
                    {job.latestTrainLoss !== undefined && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>loss {job.latestTrainLoss.toFixed(3)}</span>
                      </>
                    )}
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>

        <div className="lg:col-span-6 space-y-5">
          <section className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100">
                {lang === 'ar' ? 'النماذج المسجلة' : lang === 'fr' ? 'Modèles enregistrés' : 'Recent Registered Models'}
              </h2>
              <button
                onClick={() => onNavigate('my-models')}
                className="text-xs text-emerald-600 dark:text-emerald-400 hover:underline"
              >
                {lang === 'ar' ? 'فتح السجل' : lang === 'fr' ? 'Ouvrir' : 'Registry'}
              </button>
            </div>
            {db.registeredModels.length === 0 ? (
              <div className="p-3 text-xs text-slate-500 border border-dashed border-slate-200 dark:border-white/[0.1] rounded-md">
                {lang === 'ar'
                  ? 'لم تُستورد أي نماذج مدربة بعد. استورد ملف artifact_manifest.json بعد تشغيل الدفتر.'
                  : 'No registered adapters yet. Import an artifact_manifest.json or adapter_config.json after GPU training.'}
              </div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {db.registeredModels.slice(0, 3).map((m) => (
                  <div key={m.id} className="py-2 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="font-mono font-medium text-slate-900 dark:text-slate-100 truncate">{m.name}</div>
                      <div className="text-[11px] text-slate-500 truncate">{m.baseModelId} · {m.method}</div>
                    </div>
                    <span className="text-[11px] font-mono tabular-nums text-slate-500 shrink-0">{m.version}</span>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08]">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-display font-semibold text-slate-900 dark:text-slate-100">
                {lang === 'ar' ? 'مستندات البحث الأخيرة' : lang === 'fr' ? 'Documents récents' : 'Recent Research Documents'}
              </h2>
              <button
                onClick={() => onNavigate('research-studio')}
                className="text-xs text-emerald-600 dark:text-emerald-400 hover:underline"
              >
                {lang === 'ar' ? 'استوديو البحث' : lang === 'fr' ? 'Ouvrir' : 'Research Studio'}
              </button>
            </div>
            {(db.researchSources || []).length === 0 ? (
              <div className="p-3 text-xs text-slate-500 border border-dashed border-slate-200 dark:border-white/[0.1] rounded-md">
                {lang === 'ar'
                  ? 'لا توجد مستندات بعد. ارفع ملف PDF أو DOCX أو أضف رابطاً في استوديو البحث.'
                  : 'No research sources uploaded yet. Upload PDF, DOCX, XLSX, or Markdown in Research Studio.'}
              </div>
            ) : (
              <div className="divide-y divide-slate-200 dark:divide-white/[0.06] text-xs">
                {(db.researchSources || []).slice(0, 3).map((s) => (
                  <div key={s.id} className="py-2 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="font-medium text-slate-900 dark:text-slate-100 truncate">{s.name}</div>
                      <div className="text-[11px] text-slate-500">{s.type} · {s.pageCount} page(s) · {s.language.toUpperCase()}</div>
                    </div>
                    <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400 shrink-0">{s.status}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};

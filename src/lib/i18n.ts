import type { Language, NavSection } from '../types';

export interface NavItemDef {
  id: NavSection;
  group: 'core' | 'tracking' | 'agents' | 'infra';
  labelEn: string;
  labelAr: string;
  labelFr: string;
}

export const NAV_ITEMS: NavItemDef[] = [
  { id: 'overview', group: 'core', labelEn: 'Dashboard', labelAr: 'نظرة عامة', labelFr: 'Tableau de bord' },
  { id: 'research-studio', group: 'core', labelEn: 'Research Studio', labelAr: 'استوديو البحث', labelFr: 'Studio Recherche' },
  { id: 'knowledge-studio', group: 'core', labelEn: 'Knowledge Bases', labelAr: 'قواعد المعرفة', labelFr: 'Bases de connaissances' },
  { id: 'dataset-studio', group: 'core', labelEn: 'Dataset Studio', labelAr: 'استوديو البيانات', labelFr: 'Studio Datasets' },
  { id: 'visual-builder', group: 'core', labelEn: 'Visual Builder', labelAr: 'منشئ التدريب المرئي', labelFr: 'Constructeur Visuel' },
  { id: 'model-hub', group: 'core', labelEn: 'Model Hub', labelAr: 'مستودع النماذج', labelFr: 'Hub Modèles' },
  { id: 'unsloth-training', group: 'core', labelEn: 'Unsloth Training', labelAr: 'تدريب Unsloth', labelFr: 'Entraînement Unsloth' },
  { id: 'notebook-generator', group: 'core', labelEn: 'Notebook Generator', labelAr: 'مولّد الدفاتر', labelFr: 'Générateur Notebooks' },
  { id: 'training-jobs', group: 'tracking', labelEn: 'Training Jobs', labelAr: 'مهام التدريب', labelFr: 'Tâches d’entraînement' },
  { id: 'training-terminal', group: 'tracking', labelEn: 'Terminal & Queue', labelAr: 'الطرفية والطابور', labelFr: 'Terminal & File' },
  { id: 'experiments', group: 'tracking', labelEn: 'Experiments', labelAr: 'التجارب والمؤشرات', labelFr: 'Expériences' },
  { id: 'model-comparison', group: 'tracking', labelEn: 'Model Compare', labelAr: 'مقارنة النماذج', labelFr: 'Comparer Modèles' },
  { id: 'evaluation', group: 'tracking', labelEn: 'Evaluation Lab', labelAr: 'مختبر التقييم', labelFr: 'Labo Évaluation' },
  { id: 'checkpoints', group: 'tracking', labelEn: 'Checkpoints', labelAr: 'نقاط الحفظ', labelFr: 'Checkpoints' },
  { id: 'my-models', group: 'tracking', labelEn: 'My Models', labelAr: 'نماذجي', labelFr: 'Mes Modèles' },
  { id: 'agent-studio', group: 'agents', labelEn: 'Agent Factory', labelAr: 'مصنع الوكلاء', labelFr: 'Usine à Agents' },
  { id: 'marketplace', group: 'agents', labelEn: 'Skills & Library', labelAr: 'سوق المهارات والمكتبة', labelFr: 'Bibliothèque & Skills' },
  { id: 'agent-data-gen', group: 'agents', labelEn: 'Agent Data Gen', labelAr: 'مولّد بيانات الوكلاء', labelFr: 'Données Agents' },
  { id: 'agent-perf-lab', group: 'agents', labelEn: 'Agent Perf Lab', labelAr: 'تقييم أداء الوكلاء', labelFr: 'Perf. Agents' },
  { id: 'multi-agent', group: 'agents', labelEn: 'Multi-Agent Workflows', labelAr: 'سير الوكلاء المتعددين', labelFr: 'Multi-Agents' },
  { id: 'rl-lab', group: 'agents', labelEn: 'RL Laboratory', labelAr: 'التعلم المعزز', labelFr: 'Labo RL / GRPO' },
  { id: 'inference-playground', group: 'infra', labelEn: 'Playground & Gateway', labelAr: 'التشغيل والبوابة API', labelFr: 'Playground & API' },
  { id: 'deployment', group: 'infra', labelEn: 'Deployment', labelAr: 'نشر النماذج', labelFr: 'Déploiement' },
  { id: 'gpu-resources', group: 'infra', labelEn: 'GPU Resources', labelAr: 'موارد GPU', labelFr: 'Ressources GPU' },
  { id: 'storage', group: 'infra', labelEn: 'Storage', labelAr: 'إدارة التخزين', labelFr: 'Stockage' },
  { id: 'team-admin', group: 'infra', labelEn: 'Team & Admin', labelAr: 'الفرق والإدارة', labelFr: 'Équipe & Admin' },
  { id: 'developer-api', group: 'infra', labelEn: 'API & Docs', labelAr: 'واجهة API والتوثيق', labelFr: 'API & Docs' },
  { id: 'api-connections', group: 'infra', labelEn: 'API & Integrations', labelAr: 'ربط المفاتيح والخدمات', labelFr: 'Intégrations API' },
  { id: 'settings', group: 'infra', labelEn: 'Settings', labelAr: 'الإعدادات وبنية Rust', labelFr: 'Paramètres' },
];

export const GROUP_LABELS: Record<'core' | 'tracking' | 'agents' | 'infra', { en: string; ar: string; fr: string }> = {
  core: { en: 'Research & Core', ar: 'البحث والمنصة الأساسية', fr: 'Recherche & Studio' },
  tracking: { en: 'Tracking & Eval', ar: 'التتبع والتقييم', fr: 'Suivi & Évaluation' },
  agents: { en: 'Agent Factory & RL', ar: 'مصنع الوكلاء والتعلم المعزز', fr: 'Agents & RL' },
  infra: { en: 'Infrastructure', ar: 'البنية التحتية', fr: 'Infrastructure' },
};

export function getNavLabel(id: NavSection, lang: Language): string {
  const item = NAV_ITEMS.find((n) => n.id === id);
  if (!item) return id;
  if (lang === 'ar') return item.labelAr;
  if (lang === 'fr') return item.labelFr;
  return item.labelEn;
}

import type { User } from 'firebase/auth';
import {
  Activity,
  Award,
  BarChart3,
  Bell,
  BookOpen,
  BookOpenText,
  Bot,
  Boxes,
  BrainCircuit,
  Cpu,
  Database,
  FileCode2,
  FileJson,
  FlaskConical,
  FolderGit2,
  GitBranch,
  Globe,
  HardDrive,
  KeyRound,
  Layers,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  MessageSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Rocket,
  Scale,
  Search,
  Send,
  Settings,
  Sliders,
  Sparkles,
  Store,
  Sun,
  Terminal,
  Users,
  Wand2,
  X,
} from 'lucide-react';
import React, { useEffect, useState } from 'react';
import type { Language, NavSection, Project, StudioNotification, ThemeMode } from '../types';
import { getNavLabel, GROUP_LABELS, NAV_ITEMS } from '../lib/i18n';

const ICONS: Record<NavSection, React.ElementType> = {
  overview: LayoutDashboard,
  'visual-builder': Wand2,
  'model-hub': Boxes,
  'unsloth-training': Sliders,
  'dataset-studio': Database,
  'notebook-generator': FileCode2,
  'training-jobs': Activity,
  'training-terminal': Terminal,
  experiments: BarChart3,
  'model-comparison': Scale,
  evaluation: FlaskConical,
  checkpoints: Layers,
  'my-models': FolderGit2,
  'agent-studio': Bot,
  'agent-data-gen': Sparkles,
  'agent-perf-lab': Award,
  'multi-agent': GitBranch,
  'rl-lab': BrainCircuit,
  'knowledge-studio': BookOpen,
  'research-studio': BookOpenText,
  marketplace: Store,
  'inference-playground': Terminal,
  deployment: Rocket,
  'gpu-resources': Cpu,
  storage: HardDrive,
  'team-admin': Users,
  'developer-api': FileJson,
  'api-connections': KeyRound,
  settings: Settings,
};

interface StudioShellProps {
  activeNav: NavSection;
  onSelectNav: (nav: NavSection) => void;
  projects: Project[];
  activeProjectId: string;
  onSelectProject: (id: string) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  lang: Language;
  onToggleLang: () => void;
  geminiConfigured: boolean;
  notifications: StudioNotification[];
  onMarkNotificationsRead: () => void;
  authUser: User | null;
  onSignIn: () => void;
  onSignOut: () => void;
  children: React.ReactNode;
}

export const StudioShell: React.FC<StudioShellProps> = ({
  activeNav,
  onSelectNav,
  projects,
  activeProjectId,
  onSelectProject,
  theme,
  onToggleTheme,
  lang,
  onToggleLang,
  geminiConfigured,
  notifications,
  onMarkNotificationsRead,
  authUser,
  onSignIn,
  onSignOut,
  children,
}) => {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem('ucs_sidebar_collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [notifOpen, setNotifOpen] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [assistantInput, setAssistantInput] = useState('');
  const [assistantBusy, setAssistantBusy] = useState(false);
  const [assistantError, setAssistantError] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem('ucs_sidebar_collapsed', sidebarCollapsed ? '1' : '0');
    } catch {
      // ignore storage quota errors
    }
  }, [sidebarCollapsed]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setSearchOpen(false);
        setNotifOpen(false);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const tr = (en: string, ar: string, fr: string) =>
    lang === 'ar' ? ar : lang === 'fr' ? fr : en;
  const [messages, setMessages] = useState<{ role: 'user' | 'assistant'; text: string }[]>([
    {
      role: 'assistant',
      text: 'Optional engineering assistant ready. Ask for Unsloth QLoRA hyperparameters, dataset JSONL formatting, or agent workflow ideas. Core training features work without this assistant.',
    },
  ]);
  const unreadCount = notifications.filter((n) => !n.read).length;

  const activeProject = projects.find((p) => p.id === activeProjectId) || projects[0];
  const groups: Array<'core' | 'tracking' | 'agents' | 'infra'> = ['core', 'tracking', 'agents', 'infra'];

  const filteredNav = NAV_ITEMS.filter(
    (item) =>
      item.labelEn.toLowerCase().includes(searchTerm.toLowerCase()) ||
      item.labelFr.toLowerCase().includes(searchTerm.toLowerCase()) ||
      item.labelAr.includes(searchTerm)
  );

  async function sendAssistantMessage(e: React.FormEvent) {
    e.preventDefault();
    const prompt = assistantInput.trim();
    if (!prompt || assistantBusy) return;
    setAssistantInput('');
    setAssistantError(null);
    setMessages((prev) => [...prev, { role: 'user', text: prompt }]);
    setAssistantBusy(true);
    try {
      const res = await fetch('/api/assistant/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: prompt,
          context: `Active Project: ${activeProject?.name || 'Default'} | Active Module: ${activeNav}`,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      setMessages((prev) => [...prev, { role: 'assistant', text: data.reply }]);
    } catch (err) {
      setAssistantError(err instanceof Error ? err.message : 'Assistant request failed.');
    } finally {
      setAssistantBusy(false);
    }
  }

  return (
    <div
      dir={lang === 'ar' ? 'rtl' : 'ltr'}
      className="min-h-screen flex bg-slate-50 text-slate-900 dark:bg-[#0b0d12] dark:text-slate-100"
    >
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        aria-label={tr('Primary navigation', 'التنقل الرئيسي', 'Navigation principale')}
        className={`fixed lg:sticky top-0 z-40 h-screen ${sidebarCollapsed ? 'lg:w-16 w-64' : 'w-64'} shrink-0 flex flex-col border-slate-200 dark:border-white/[0.08] ${
          lang === 'ar' ? 'right-0 border-l' : 'left-0 border-r'
        } bg-white dark:bg-[#0f1219] transition-transform duration-200 ${
          sidebarOpen
            ? 'translate-x-0'
            : lang === 'ar'
              ? 'translate-x-full lg:translate-x-0'
              : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="h-14 px-3 flex items-center justify-between border-b border-slate-200 dark:border-white/[0.08] shrink-0">
          <button
            onClick={() => onSelectNav('overview')}
            className="flex items-center gap-2.5 text-start whitespace-nowrap shrink-0"
            title="Unsloth Studio"
          >
            <img
              src="/src/assets/images/unsloth_studio_logo_1797976914268.jpg"
              alt="Unsloth Cloud Studio Logo"
              referrerPolicy="no-referrer"
              className="w-7 h-7 rounded-md object-cover border border-emerald-500/30 shrink-0"
            />
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="font-display font-semibold text-sm tracking-tight text-slate-900 dark:text-slate-100 leading-tight">
                  Unsloth Studio
                </div>
                <div className="text-[10px] text-emerald-600 dark:text-emerald-400 truncate leading-tight">
                  Train Lighter. Deploy Anywhere.
                </div>
              </div>
            )}
          </button>
          <button
            onClick={() => setSidebarCollapsed((v) => !v)}
            className="hidden lg:inline-flex p-1.5 rounded-md text-slate-500 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-white/[0.06]"
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {sidebarCollapsed ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden p-1.5 text-slate-500 hover:text-slate-900 dark:hover:text-white"
            aria-label="Close sidebar"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Project selector */}
        {!sidebarCollapsed && (
          <div className="px-3 py-3 border-b border-slate-200 dark:border-white/[0.06] shrink-0">
            <label className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1.5 px-1">
              {tr('Active Workspace', 'المشروع النشط', 'Espace actif')}
            </label>
            <select
              value={activeProjectId}
              onChange={(e) => onSelectProject(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-medium rounded-md bg-slate-100 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08] text-slate-900 dark:text-slate-100"
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Grouped Navigation */}
        <nav className="flex-1 overflow-y-auto px-2 py-3 space-y-5">
          {groups.map((group) => (
            <div key={group}>
              {!sidebarCollapsed && (
                <div className="px-2.5 mb-1.5 text-[11px] font-medium text-slate-500 dark:text-slate-500">
                  {GROUP_LABELS[group][lang]}
                </div>
              )}
              <div className="space-y-0.5">
                {NAV_ITEMS.filter((n) => n.group === group).map((item) => {
                  const Icon = ICONS[item.id];
                  const active = activeNav === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        onSelectNav(item.id);
                        setSidebarOpen(false);
                      }}
                      title={sidebarCollapsed ? getNavLabel(item.id, lang) : undefined}
                      aria-current={active ? 'page' : undefined}
                      className={`w-full flex items-center ${sidebarCollapsed ? 'justify-center px-0' : 'gap-2.5 px-2.5'} py-2 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        active
                          ? 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-400'
                          : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-white/[0.04] hover:text-slate-900 dark:hover:text-slate-100'
                      }`}
                    >
                      <Icon className="w-4 h-4 shrink-0" />
                      {!sidebarCollapsed && <span className="truncate">{getNavLabel(item.id, lang)}</span>}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        {!sidebarCollapsed && (
          <div className="px-4 py-3 border-t border-slate-200 dark:border-white/[0.08] text-[11px] text-slate-500 dark:text-slate-400 shrink-0 space-y-0.5">
            <div>{tr('Free Workspace · Unsloth Engine', 'مساحة مجانية · محرك Unsloth', 'Espace gratuit · Moteur Unsloth')}</div>
            <div className="text-[10px] text-slate-400 dark:text-slate-500">
              Developed by <span className="text-slate-600 dark:text-slate-300 font-medium">Slimani Salim</span>
            </div>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar (compact, clean 3-zone) */}
        <header className="sticky top-0 z-20 h-14 px-4 lg:px-6 flex items-center justify-between gap-4 border-b border-slate-200 dark:border-white/[0.08] bg-white/90 dark:bg-[#0b0d12]/90 backdrop-blur-sm shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-1.5 rounded-md text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 truncate">
              <span className="hidden sm:inline truncate max-w-[160px]">{activeProject?.name}</span>
              <span className="hidden sm:inline" aria-hidden="true">/</span>
              <span className="font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                {getNavLabel(activeNav, lang)}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={() => setSearchOpen(true)}
              className="flex items-center gap-2 px-3 py-1.5 rounded-md text-xs text-slate-600 dark:text-slate-300 bg-slate-100 dark:bg-[#151923] border border-slate-200 dark:border-white/[0.08] hover:border-slate-300 dark:hover:border-white/20 whitespace-nowrap shrink-0"
              aria-label={tr('Quick jump (Ctrl+K)', 'انتقال سريع (Ctrl+K)', 'Accès rapide (Ctrl+K)')}
            >
              <Search className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">{tr('Jump to...', 'انتقال سريع', 'Aller à...')}</span>
            </button>
            <button
              onClick={onToggleLang}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] whitespace-nowrap shrink-0"
              title="Switch language"
              aria-label="Switch language"
            >
              <Globe className="w-3.5 h-3.5" />
              <span>{lang.toUpperCase()}</span>
            </button>
            <div className="relative">
              <button
                onClick={() => setNotifOpen((v) => !v)}
                className="relative p-1.5 rounded-md text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] shrink-0"
                title={tr('Notifications', 'الإشعارات', 'Notifications')}
                aria-label={tr('Notifications', 'الإشعارات', 'Notifications')}
              >
                <Bell className="w-4 h-4" />
                {unreadCount > 0 && (
                  <span className="absolute -top-0.5 -end-0.5 min-w-[14px] h-[14px] px-1 rounded-full bg-emerald-600 text-[9px] font-mono text-white flex items-center justify-center">
                    {unreadCount}
                  </span>
                )}
              </button>
              {notifOpen && (
                <div className={`absolute ${lang === 'ar' ? 'left-0' : 'right-0'} mt-2 w-80 rounded-lg bg-white dark:bg-[#141821] border border-slate-200 dark:border-white/10 shadow-2xl z-50 overflow-hidden`}>
                  <div className="px-3 py-2 flex items-center justify-between border-b border-slate-200 dark:border-white/[0.08]">
                    <span className="text-xs font-semibold">{tr('Notifications', 'الإشعارات', 'Notifications')}</span>
                    <button
                      onClick={() => {
                        onMarkNotificationsRead();
                        setNotifOpen(false);
                      }}
                      className="text-[11px] text-emerald-500 hover:underline"
                    >
                      Mark all read
                    </button>
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-slate-200 dark:divide-white/[0.06]">
                    {notifications.length === 0 ? (
                      <div className="p-4 text-xs text-slate-500 text-center">No notifications.</div>
                    ) : (
                      notifications.map((n) => (
                        <div
                          key={n.id}
                          className={`p-3 text-xs ${n.read ? 'opacity-70' : 'bg-emerald-500/5'}`}
                        >
                          <div className="font-medium text-slate-900 dark:text-slate-100">{n.title}</div>
                          <div className="text-[11px] text-slate-500 mt-0.5">{n.detail}</div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
            <button
              onClick={onToggleTheme}
              className="p-1.5 rounded-md text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] shrink-0"
              title="Toggle theme"
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            {authUser ? (
              <div className="flex items-center gap-1.5 pl-2 border-l border-slate-200 dark:border-white/[0.1] shrink-0">
                <span className="hidden md:inline text-[11px] font-medium text-slate-700 dark:text-slate-300 max-w-[120px] truncate">
                  {authUser.displayName || authUser.email}
                </span>
                <button
                  onClick={onSignOut}
                  className="p-1.5 rounded-md text-slate-500 hover:text-rose-500 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                  title="Sign out"
                  aria-label="Sign out"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button
                onClick={onSignIn}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium border border-slate-200 dark:border-white/[0.12] text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] whitespace-nowrap shrink-0"
              >
                <LogIn className="w-3.5 h-3.5 text-emerald-500" />
                <span className="hidden sm:inline">{lang === 'ar' ? 'دخول' : 'Sign In'}</span>
              </button>
            )}
            <button
              onClick={() => setAssistantOpen((v) => !v)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                assistantOpen
                  ? 'bg-emerald-600 text-white'
                  : 'bg-slate-900 text-white dark:bg-emerald-600 dark:text-white hover:bg-emerald-500'
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">{tr('Context', 'السياق', 'Contexte')}</span>
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 min-w-0 p-4 lg:p-6 overflow-x-hidden">
          {children}
        </main>
      </div>

      {/* Quick Jump Modal */}
      {searchOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center pt-20 px-4 bg-black/60"
          onClick={() => setSearchOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label={tr('Quick module jump', 'انتقال سريع للوحدات', 'Accès rapide aux modules')}
        >
          <div
            className="w-full max-w-md rounded-lg bg-white dark:bg-[#141821] border border-slate-200 dark:border-white/10 shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2 px-3 py-2.5 border-b border-slate-200 dark:border-white/[0.08]">
              <Search className="w-4 h-4 text-slate-400" />
              <input
                autoFocus
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder={tr('Search modules...', 'ابحث عن قسم...', 'Rechercher un module...')}
                className="flex-1 bg-transparent text-sm text-slate-900 dark:text-slate-100 focus:outline-none"
              />
              <button onClick={() => setSearchOpen(false)} className="text-slate-400 hover:text-slate-200" aria-label="Close">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="max-h-80 overflow-y-auto p-1.5">
              {filteredNav.map((item) => {
                const Icon = ICONS[item.id];
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      onSelectNav(item.id);
                      setSearchOpen(false);
                      setSearchTerm('');
                    }}
                    className="w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                  >
                    <Icon className="w-4 h-4 text-emerald-500" />
                    <span>{getNavLabel(item.id, lang)}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Optional Contextual Panel & Assistant Drawer */}
      {assistantOpen && (
        <aside
          aria-label={tr('Contextual panel', 'اللوحة السياقية', 'Panneau contextuel')}
          className={`fixed lg:sticky top-14 ${lang === 'ar' ? 'left-0 border-r' : 'right-0 border-l'} z-30 h-[calc(100vh-3.5rem)] w-80 shrink-0 flex flex-col border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#0f1219]`}
        >
          <div className="px-4 py-3 flex items-center justify-between border-b border-slate-200 dark:border-white/[0.08]">
            <div>
              <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                {tr('Context & Assistant', 'السياق والمساعد', 'Contexte et assistant')}
              </h3>
              <p className="text-[11px] text-slate-500">
                {geminiConfigured
                  ? tr('Ready · Server-side model', 'جاهز · نموذج خادمي', 'Prêt · Modèle serveur')
                  : tr('Optional · Core tools work offline', 'اختياري · الأدوات تعمل دون الاتصال', 'Optionnel · Outils autonomes')}
              </p>
            </div>
            <button
              onClick={() => setAssistantOpen(false)}
              className="p-1 text-slate-400 hover:text-slate-900 dark:hover:text-white"
              aria-label="Close context panel"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="px-4 py-2.5 border-b border-slate-200 dark:border-white/[0.06] text-[11px] space-y-1 bg-slate-50/70 dark:bg-white/[0.02]">
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">{tr('Workspace', 'المشروع', 'Espace')}</span>
              <span className="font-medium text-slate-800 dark:text-slate-200 truncate">{activeProject?.name || '—'}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">{tr('Module', 'الوحدة', 'Module')}</span>
              <span className="font-medium text-slate-800 dark:text-slate-200 truncate">{getNavLabel(activeNav, lang)}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">{tr('Unread alerts', 'تنبيهات غير مقروءة', 'Alertes non lues')}</span>
              <span className="font-mono tabular-nums text-slate-800 dark:text-slate-200">{unreadCount}</span>
            </div>
          </div>
          <div className="flex-1 overflow-y-auto p-3 space-y-3">
            {messages.map((m, i) => (
              <div
                key={i}
                className={`p-2.5 rounded-md text-xs leading-relaxed whitespace-pre-wrap ${
                  m.role === 'user'
                    ? 'bg-emerald-600/15 text-slate-900 dark:text-slate-100 ml-4'
                    : 'bg-slate-100 dark:bg-[#171b24] text-slate-700 dark:text-slate-300 mr-2'
                }`}
              >
                {m.text}
              </div>
            ))}
            {assistantBusy && (
              <div className="text-xs text-slate-400 px-2">Thinking...</div>
            )}
            {assistantError && (
              <div className="p-2.5 rounded-md bg-rose-500/10 border border-rose-500/20 text-xs text-rose-600 dark:text-rose-400">
                {assistantError}
              </div>
            )}
          </div>
          <form onSubmit={sendAssistantMessage} className="p-3 border-t border-slate-200 dark:border-white/[0.08] flex gap-2">
            <input
              type="text"
              value={assistantInput}
              onChange={(e) => setAssistantInput(e.target.value)}
              placeholder="Ask about QLoRA, datasets..."
              className="flex-1 px-2.5 py-2 text-xs rounded-md bg-slate-100 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08] focus:outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={assistantBusy || !assistantInput.trim()}
              className="px-3 py-2 rounded-md bg-emerald-600 text-white hover:bg-emerald-500 disabled:opacity-50"
              aria-label="Send message"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        </aside>
      )}
    </div>
  );
};

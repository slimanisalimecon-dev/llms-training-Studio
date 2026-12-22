import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpenText,
  CheckSquare,
  Database,
  Download,
  FileText,
  Globe,
  Layers,
  Plus,
  Search,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  Language,
  NavSection,
  ResearchCitation,
  ResearchMessage,
  ResearchOutput,
  ResearchSource,
} from '../../types';
import { downloadTextFile, formatBytes } from '../../lib/download';

interface ResearchStudioViewProps {
  projectId: string;
  lang: Language;
  onRefreshWorkspace: () => void;
  onNavigate: (nav: NavSection) => void;
}

const DISCIPLINES = [
  'Economics',
  'Finance',
  'Marketing',
  'Digital Economics',
  'Statistics',
  'Econometrics',
  'Machine Learning',
  'Deep Learning',
  'Data Science',
];

const CITATION_STYLES: Array<'APA' | 'Harvard' | 'Chicago' | 'IEEE'> = [
  'APA',
  'Harvard',
  'Chicago',
  'IEEE',
];

const STUDIO_OUTPUT_TYPES: ResearchOutput['type'][] = [
  'Research Report',
  'Summary',
  'Study Guide',
  'FAQ',
  'Flashcards',
  'Quiz',
  'Presentation Outline',
  'Mind Map',
  'Literature Review',
  'Research Gaps',
  'Bibliography',
];

const DATASET_FORMATS = [
  'Instruction',
  'Input/Output',
  'Chat messages',
  'Question/Answer',
  'Multi-turn',
  'Classification',
] as const;

export const ResearchStudioView: React.FC<ResearchStudioViewProps> = ({
  projectId,
  lang,
  onRefreshWorkspace,
  onNavigate,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [sources, setSources] = useState<ResearchSource[]>([]);
  const [messages, setMessages] = useState<ResearchMessage[]>([]);
  const [outputs, setOutputs] = useState<ResearchOutput[]>([]);
  const [loading, setLoading] = useState(true);

  // Add source state
  const [showAdd, setShowAdd] = useState(false);
  const [addMode, setAddMode] = useState<'file' | 'url' | 'paste'>('file');
  const [urlInput, setUrlInput] = useState('');
  const [pasteName, setPasteName] = useState('');
  const [pasteText, setPasteText] = useState('');
  const [folderInput, setFolderInput] = useState('General');
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [sourceSearch, setSourceSearch] = useState('');

  // Chat state
  const [chatInput, setChatInput] = useState('');
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [discipline, setDiscipline] = useState('Economics');
  const [citationStyle, setCitationStyle] = useState<'APA' | 'Harvard' | 'Chicago' | 'IEEE'>('APA');
  const [depth, setDepth] = useState('Standard');
  const [activeCitation, setActiveCitation] = useState<ResearchCitation | null>(null);

  // Right Studio tab
  const [studioTab, setStudioTab] = useState<'outputs' | 'dataset'>('outputs');
  const [outputType, setOutputType] = useState<ResearchOutput['type']>('Research Report');
  const [generatingOutput, setGeneratingOutput] = useState(false);
  const [selectedOutput, setSelectedOutput] = useState<ResearchOutput | null>(null);
  const [studioError, setStudioError] = useState<string | null>(null);

  // Doc-to-Dataset state
  const [dsFormat, setDsFormat] = useState<(typeof DATASET_FORMATS)[number]>('Instruction');
  const [dsExportFormat, setDsExportFormat] = useState<'JSONL' | 'JSON' | 'CSV'>('JSONL');
  const [dsName, setDsName] = useState('');
  const [dsMaxRecords, setDsMaxRecords] = useState(20);
  const [dsBusy, setDsBusy] = useState(false);
  const [dsResult, setDsResult] = useState<{
    serialized: string;
    report: {
      totalGenerated: number;
      validCount: number;
      duplicatesRemoved: number;
      emptyRemoved: number;
      tooShortRemoved: number;
      piiWarningsCount: number;
      trainCount: number;
      valCount: number;
      testCount: number;
    };
    savedDatasetName?: string;
  } | null>(null);

  async function loadAll() {
    setLoading(true);
    try {
      const [sRes, hRes] = await Promise.all([
        fetch(`/api/research/sources?projectId=${encodeURIComponent(projectId)}`),
        fetch(`/api/research/history?projectId=${encodeURIComponent(projectId)}`),
      ]);
      if (sRes.ok) {
        const sd = await sRes.json();
        setSources(sd.sources || []);
      }
      if (hRes.ok) {
        const hd = await hRes.json();
        setMessages(hd.messages || []);
        const outs = hd.outputs || [];
        setOutputs(outs);
        if (outs.length > 0 && !selectedOutput) setSelectedOutput(outs[0]);
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const selectedSourceIds = sources.filter((s) => s.selectedForChat).map((s) => s.id);
  const filteredSources = sources.filter(
    (s) =>
      s.name.toLowerCase().includes(sourceSearch.toLowerCase()) ||
      s.folder.toLowerCase().includes(sourceSearch.toLowerCase())
  );

  async function toggleSourceSelection(src: ResearchSource) {
    const next = !src.selectedForChat;
    setSources((prev) => prev.map((s) => (s.id === src.id ? { ...s, selectedForChat: next } : s)));
    await fetch(`/api/research/sources/${src.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ selectedForChat: next }),
    });
  }

  async function deleteSource(id: string) {
    await fetch(`/api/research/sources/${id}`, { method: 'DELETE' });
    setSources((prev) => prev.filter((s) => s.id !== id));
  }

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadBusy(true);
    setUploadError(null);
    try {
      const reader = new FileReader();
      const base64 = await new Promise<string>((resolve, reject) => {
        reader.onload = () => resolve(String(reader.result || ''));
        reader.onerror = () => reject(new Error('Failed to read file'));
        reader.readAsDataURL(file);
      });
      const res = await fetch('/api/research/sources/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          folder: folderInput || 'General',
          name: file.name,
          contentBase64: base64,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Upload failed');
      setSources((prev) => [data.source, ...prev]);
      setShowAdd(false);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to upload file.');
    } finally {
      setUploadBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  async function handleUrlSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!urlInput.trim()) return;
    setUploadBusy(true);
    setUploadError(null);
    try {
      const res = await fetch('/api/research/sources/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          folder: folderInput || 'Web Sources',
          name: urlInput.trim(),
          url: urlInput.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'URL indexing failed');
      setSources((prev) => [data.source, ...prev]);
      setUrlInput('');
      setShowAdd(false);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to fetch URL.');
    } finally {
      setUploadBusy(false);
    }
  }

  async function handlePasteSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!pasteName.trim() || !pasteText.trim()) return;
    setUploadBusy(true);
    setUploadError(null);
    try {
      const res = await fetch('/api/research/sources/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          folder: folderInput || 'Notes',
          name: pasteName.trim(),
          rawText: pasteText,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Indexing failed');
      setSources((prev) => [data.source, ...prev]);
      setPasteName('');
      setPasteText('');
      setShowAdd(false);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to index text.');
    } finally {
      setUploadBusy(false);
    }
  }

  async function handleSendChat(e: React.FormEvent, presetPrompt?: string) {
    e.preventDefault();
    const prompt = (presetPrompt ?? chatInput).trim();
    if (!prompt || chatBusy) return;
    setChatBusy(true);
    setChatError(null);
    if (!presetPrompt) setChatInput('');
    try {
      const res = await fetch('/api/research/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          message: prompt,
          sourceIds: selectedSourceIds,
          discipline,
          citationStyle,
          language: lang,
          depth,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Chat request failed');
      setMessages((prev) => [...prev, data.userMessage, data.assistantMessage]);
      if (data.assistantMessage?.citations?.length) {
        setActiveCitation(data.assistantMessage.citations[0]);
      }
    } catch (err) {
      setChatError(err instanceof Error ? err.message : 'Unable to complete research query.');
    } finally {
      setChatBusy(false);
    }
  }

  async function generateStudioOutput() {
    setGeneratingOutput(true);
    setStudioError(null);
    try {
      const res = await fetch('/api/research/studio/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          type: outputType,
          citationStyle,
          language: lang,
          sourceIds: selectedSourceIds,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Generation failed');
      setOutputs((prev) => [data.output, ...prev]);
      setSelectedOutput(data.output);
    } catch (err) {
      setStudioError(err instanceof Error ? err.message : 'Unable to generate output.');
    } finally {
      setGeneratingOutput(false);
    }
  }

  async function generateDatasetFromDocs(saveToStudio: boolean) {
    setDsBusy(true);
    setStudioError(null);
    try {
      const res = await fetch('/api/research/dataset/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId,
          sourceIds: selectedSourceIds,
          format: dsFormat,
          exportFormat: dsExportFormat,
          maxRecords: dsMaxRecords,
          datasetName: dsName || undefined,
          saveToDatasetStudio: saveToStudio,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Dataset generation failed');
      setDsResult({
        serialized: data.serialized,
        report: data.report,
        savedDatasetName: data.savedDataset?.name,
      });
      if (saveToStudio) onRefreshWorkspace();
    } catch (err) {
      setStudioError(err instanceof Error ? err.message : 'Unable to generate dataset.');
    } finally {
      setDsBusy(false);
    }
  }

  async function clearHistory() {
    await fetch(`/api/research/history?projectId=${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
    });
    setMessages([]);
    setActiveCitation(null);
  }

  const titleText =
    lang === 'ar'
      ? 'استوديو البحث بالذكاء الاصطناعي'
      : lang === 'fr'
        ? 'Studio de Recherche IA'
        : 'AI Research Studio';

  const subtitleText =
    lang === 'ar'
      ? 'ارفع المستندات، اطرح أسئلة موثقة بالمصادر وأرقام الصفحات، وأنشئ تقارير ومجموعات بيانات تدريب.'
      : lang === 'fr'
        ? 'Importez vos documents, posez des questions sourcées et générez rapports ou jeux de données.'
        : 'Upload PDF, DOCX, XLSX, CSV, Markdown, or web sources for citation-grounded RAG and Doc-to-Dataset export.';

  return (
    <div className="max-w-[1600px] mx-auto space-y-4">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <BookOpenText className="w-5 h-5 text-emerald-500" />
            <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
              {titleText}
            </h1>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">{subtitleText}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={discipline}
            onChange={(e) => setDiscipline(e.target.value)}
            className="px-2.5 py-1.5 rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.1]"
            aria-label="Academic discipline"
          >
            {DISCIPLINES.map((d) => (
              <option key={d} value={d}>{d}</option>
            ))}
          </select>
          <select
            value={citationStyle}
            onChange={(e) => setCitationStyle(e.target.value as 'APA' | 'Harvard' | 'Chicago' | 'IEEE')}
            className="px-2.5 py-1.5 rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.1]"
            aria-label="Citation style"
          >
            {CITATION_STYLES.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
          <select
            value={depth}
            onChange={(e) => setDepth(e.target.value)}
            className="px-2.5 py-1.5 rounded-md bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.1]"
            aria-label="Summary depth"
          >
            <option value="Concise">Concise</option>
            <option value="Standard">Standard</option>
            <option value="Deep Academic">Deep Academic</option>
          </select>
        </div>
      </div>

      {/* 3-Panel NotebookLM-Style Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
        {/* LEFT PANEL — SOURCES */}
        <section className="xl:col-span-3 flex flex-col rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden min-h-[600px] max-h-[calc(100vh-12rem)]">
          <div className="px-3.5 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between gap-2">
            <div className="text-xs font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-emerald-500" />
              <span>{lang === 'ar' ? 'المصادر' : lang === 'fr' ? 'Sources' : 'Sources'}</span>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                ({selectedSourceIds.length}/{sources.length})
              </span>
            </div>
            <button
              onClick={() => setShowAdd((v) => !v)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-medium"
            >
              <Plus className="w-3 h-3" />
              <span>{lang === 'ar' ? 'إضافة' : lang === 'fr' ? 'Ajouter' : 'Add'}</span>
            </button>
          </div>

          {showAdd && (
            <div className="p-3 border-b border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0e1118] space-y-2.5 text-xs">
              <div className="flex gap-1">
                {(['file', 'url', 'paste'] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => {
                      setAddMode(m);
                      setUploadError(null);
                    }}
                    className={`flex-1 py-1 rounded text-[11px] font-medium ${
                      addMode === m
                        ? 'bg-emerald-600 text-white'
                        : 'bg-white dark:bg-[#171b24] text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-white/[0.08]'
                    }`}
                  >
                    {m === 'file' ? 'File' : m === 'url' ? 'URL' : 'Text'}
                  </button>
                ))}
              </div>
              <input
                value={folderInput}
                onChange={(e) => setFolderInput(e.target.value)}
                placeholder="Folder (e.g. Macroeconomics)"
                className="w-full px-2.5 py-1.5 rounded bg-white dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
              {addMode === 'file' && (
                <div className="space-y-1.5">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,.docx,.pptx,.txt,.md,.csv,.xlsx,.json,.html,.htm,.mp3,.wav,.m4a"
                    onChange={handleFileSelect}
                    className="hidden"
                  />
                  <button
                    type="button"
                    disabled={uploadBusy}
                    onClick={() => fileInputRef.current?.click()}
                    className="w-full flex items-center justify-center gap-1.5 py-2.5 rounded border border-dashed border-emerald-500/40 text-emerald-600 dark:text-emerald-400 hover:bg-emerald-500/5"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>{uploadBusy ? 'Extracting...' : 'Upload PDF / DOCX / XLSX / CSV / TXT'}</span>
                  </button>
                  <p className="text-[10px] text-slate-500">Max 10 MB. Scanned PDFs, PPTX, and audio flag OCR/worker needs honestly.</p>
                </div>
              )}
              {addMode === 'url' && (
                <form onSubmit={handleUrlSubmit} className="flex gap-1.5">
                  <input
                    type="url"
                    required
                    value={urlInput}
                    onChange={(e) => setUrlInput(e.target.value)}
                    placeholder="https://example.org/paper"
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded bg-white dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                  />
                  <button
                    type="submit"
                    disabled={uploadBusy}
                    className="px-3 py-1.5 rounded bg-emerald-600 text-white font-medium disabled:opacity-50"
                  >
                    Fetch
                  </button>
                </form>
              )}
              {addMode === 'paste' && (
                <form onSubmit={handlePasteSubmit} className="space-y-1.5">
                  <input
                    required
                    value={pasteName}
                    onChange={(e) => setPasteName(e.target.value)}
                    placeholder="Document title"
                    className="w-full px-2.5 py-1.5 rounded bg-white dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                  />
                  <textarea
                    required
                    rows={3}
                    value={pasteText}
                    onChange={(e) => setPasteText(e.target.value)}
                    placeholder="Paste transcript, notes, or paper excerpt..."
                    className="w-full p-2 rounded bg-white dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                  />
                  <button
                    type="submit"
                    disabled={uploadBusy}
                    className="w-full py-1.5 rounded bg-emerald-600 text-white font-medium disabled:opacity-50"
                  >
                    {uploadBusy ? 'Indexing...' : 'Index Text'}
                  </button>
                </form>
              )}
              {uploadError && <div className="text-[11px] text-rose-500">{uploadError}</div>}
            </div>
          )}

          <div className="p-2.5 border-b border-slate-200 dark:border-white/[0.06]">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                value={sourceSearch}
                onChange={(e) => setSourceSearch(e.target.value)}
                placeholder="Filter sources or folder..."
                className="w-full pl-8 pr-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
              />
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-2.5 space-y-2">
            {loading ? (
              <div className="text-xs text-slate-500 p-3">Loading sources...</div>
            ) : filteredSources.length === 0 ? (
              <div className="text-xs text-slate-500 p-3">
                No sources yet. Upload PDF, DOCX, XLSX, CSV, TXT, or a web URL.
              </div>
            ) : (
              filteredSources.map((src) => (
                <div
                  key={src.id}
                  className={`p-2.5 rounded-md border text-xs transition-colors ${
                    src.selectedForChat
                      ? 'bg-emerald-500/8 border-emerald-500/35'
                      : 'bg-slate-50 dark:bg-[#161a23] border-slate-200 dark:border-white/[0.06] opacity-75'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <button
                      onClick={() => toggleSourceSelection(src)}
                      className="mt-0.5 text-emerald-500 shrink-0"
                      title="Include in grounded answers"
                    >
                      {src.selectedForChat ? (
                        <CheckSquare className="w-4 h-4" />
                      ) : (
                        <Square className="w-4 h-4 text-slate-400" />
                      )}
                    </button>
                    <div className="min-w-0 flex-1">
                      <div className="font-medium text-slate-900 dark:text-slate-100 truncate flex items-center gap-1">
                        {src.type === 'URL' || src.type === 'YouTube' ? (
                          <Globe className="w-3 h-3 shrink-0 text-blue-400" />
                        ) : (
                          <FileText className="w-3 h-3 shrink-0 text-slate-400" />
                        )}
                        <span className="truncate">{src.name}</span>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                        {src.type} · {src.pageCount}p · {src.chunks.length} chunks · {src.language.toUpperCase()}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-0.5">
                        {src.folder} · {formatBytes(src.sizeBytes)} ·{' '}
                        <span
                          className={
                            src.status === 'Indexed'
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : 'text-amber-500'
                          }
                        >
                          {src.status}
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => deleteSource(src.id)}
                      className="text-slate-400 hover:text-rose-500 shrink-0"
                      title="Delete source"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </section>

        {/* CENTER PANEL — GROUNDED AI CHAT */}
        <section className="xl:col-span-5 flex flex-col rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden min-h-[600px] max-h-[calc(100vh-12rem)]">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-white/[0.08] flex items-center justify-between gap-2">
            <div className="text-xs font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-emerald-500" />
              <span>
                {lang === 'ar'
                  ? 'المحادثة الموثقة بالمصادر'
                  : lang === 'fr'
                    ? 'Chat IA Sourcé'
                    : 'Source-Grounded Research Chat'}
              </span>
            </div>
            {messages.length > 0 && (
              <button
                onClick={clearHistory}
                className="text-[11px] text-slate-500 hover:text-rose-500"
              >
                Clear
              </button>
            )}
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {messages.length === 0 ? (
              <div className="space-y-4 py-6">
                <p className="text-xs text-slate-500 leading-relaxed">
                  Ask questions across your {selectedSourceIds.length} selected source(s). Retrieved passages are treated as untrusted data and cited by document and page number.
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {[
                    'Summarize the main arguments and cite pages.',
                    'Compare monetary policy and fiscal policy risks.',
                    'Extract key definitions and research questions.',
                    'What empirical limitations or gaps are mentioned?',
                  ].map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={(e) => handleSendChat(e, q)}
                      className="text-left p-2.5 rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] text-xs text-slate-700 dark:text-slate-300 hover:border-emerald-500/40"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => (
                <div key={m.id} className={m.role === 'user' ? 'flex justify-end' : 'space-y-2'}>
                  <div
                    className={`rounded-lg px-3.5 py-2.5 text-xs leading-relaxed whitespace-pre-wrap ${
                      m.role === 'user'
                        ? 'bg-emerald-600 text-white max-w-[85%]'
                        : 'bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06] text-slate-800 dark:text-slate-200'
                    }`}
                  >
                    {m.content}
                    {m.groundingMode && (
                      <div className="mt-2 pt-2 border-t border-slate-200 dark:border-white/[0.08] text-[10px] text-slate-500">
                        Mode: {m.groundingMode} · Hallucination control reduces but cannot guarantee zero errors — verify cited passages.
                      </div>
                    )}
                  </div>
                  {m.citations && m.citations.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {m.citations.map((c) => (
                        <button
                          key={`${m.id}-${c.refIndex}`}
                          onClick={() => setActiveCitation(c)}
                          className={`px-2 py-1 rounded text-[10px] font-mono border transition-colors ${
                            activeCitation?.refIndex === c.refIndex &&
                            activeCitation?.sourceId === c.sourceId
                              ? 'bg-emerald-500/15 border-emerald-500 text-emerald-600 dark:text-emerald-300'
                              : 'bg-white dark:bg-[#12151d] border-slate-200 dark:border-white/[0.08] text-slate-500 hover:border-emerald-500/40'
                          }`}
                        >
                          [{c.refIndex}] {c.sourceName.slice(0, 22)} · p.{c.pageNumber}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}
            {chatBusy && <div className="text-xs text-slate-500">Retrieving & synthesizing...</div>}
            {chatError && (
              <div className="p-2.5 rounded bg-rose-500/10 border border-rose-500/20 text-xs text-rose-500">
                {chatError}
              </div>
            )}
          </div>

          {activeCitation && (
            <div className="px-4 py-2.5 border-t border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0e1118] text-[11px] space-y-1">
              <div className="flex items-center justify-between text-emerald-600 dark:text-emerald-400 font-mono">
                <span>
                  [{activeCitation.refIndex}] {activeCitation.sourceName} · p.{activeCitation.pageNumber} · {activeCitation.sectionHeading}
                </span>
                <span>score {activeCitation.score}</span>
              </div>
              <p className="text-slate-600 dark:text-slate-300 line-clamp-3">{activeCitation.excerpt}</p>
            </div>
          )}

          <form
            onSubmit={handleSendChat}
            className="p-3 border-t border-slate-200 dark:border-white/[0.08] flex gap-2"
          >
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder={
                lang === 'ar'
                  ? 'اسأل حول المصادر المحددة...'
                  : lang === 'fr'
                    ? 'Posez une question sur les sources...'
                    : 'Ask a grounded question across selected sources...'
              }
              className="flex-1 px-3 py-2 text-xs rounded-md bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08] focus:outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={chatBusy || !chatInput.trim()}
              className="px-3.5 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        </section>

        {/* RIGHT PANEL — STUDIO OUTPUTS & DOC-TO-DATASET */}
        <section className="xl:col-span-4 flex flex-col rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] overflow-hidden min-h-[600px] max-h-[calc(100vh-12rem)]">
          <div className="px-3 py-2.5 border-b border-slate-200 dark:border-white/[0.08] flex gap-1.5">
            <button
              onClick={() => setStudioTab('outputs')}
              className={`flex-1 py-1.5 rounded text-xs font-medium ${
                studioTab === 'outputs'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-slate-100 dark:bg-[#171b24] text-slate-600 dark:text-slate-300'
              }`}
            >
              {lang === 'ar' ? 'مخرجات الاستوديو' : lang === 'fr' ? 'Studio' : 'Studio Outputs'}
            </button>
            <button
              onClick={() => setStudioTab('dataset')}
              className={`flex-1 inline-flex items-center justify-center gap-1.5 py-1.5 rounded text-xs font-medium ${
                studioTab === 'dataset'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-slate-100 dark:bg-[#171b24] text-slate-600 dark:text-slate-300'
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              <span>Doc → Dataset</span>
            </button>
          </div>

          {studioError && (
            <div className="mx-3 mt-2.5 p-2 rounded bg-rose-500/10 border border-rose-500/20 text-[11px] text-rose-500">
              {studioError}
            </div>
          )}

          {studioTab === 'outputs' ? (
            <div className="flex-1 flex flex-col min-h-0 p-3.5 space-y-3">
              <div className="flex gap-2">
                <select
                  value={outputType}
                  onChange={(e) => setOutputType(e.target.value as ResearchOutput['type'])}
                  className="flex-1 px-2.5 py-1.5 text-xs rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {STUDIO_OUTPUT_TYPES.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
                <button
                  onClick={generateStudioOutput}
                  disabled={generatingOutput || selectedSourceIds.length === 0}
                  className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium disabled:opacity-50 whitespace-nowrap"
                >
                  {generatingOutput ? 'Generating...' : 'Generate'}
                </button>
              </div>

              {outputs.length > 0 && (
                <div className="flex gap-1.5 overflow-x-auto pb-1">
                  {outputs.map((o) => (
                    <button
                      key={o.id}
                      onClick={() => setSelectedOutput(o)}
                      className={`px-2 py-1 rounded text-[11px] whitespace-nowrap border ${
                        selectedOutput?.id === o.id
                          ? 'bg-emerald-500/15 border-emerald-500 text-emerald-600 dark:text-emerald-300'
                          : 'bg-slate-50 dark:bg-[#171b24] border-slate-200 dark:border-white/[0.08] text-slate-500'
                      }`}
                    >
                      {o.type}
                    </button>
                  ))}
                </div>
              )}

              <div className="flex-1 min-h-0 flex flex-col">
                {selectedOutput ? (
                  <>
                    <div className="flex items-center justify-between gap-2 mb-1.5 text-[11px] text-slate-500">
                      <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                        {selectedOutput.title}
                      </span>
                      <button
                        onClick={() =>
                          downloadTextFile(
                            `${selectedOutput.type.toLowerCase().replace(/\s+/g, '_')}.md`,
                            selectedOutput.content
                          )
                        }
                        className="inline-flex items-center gap-1 text-emerald-500 hover:underline shrink-0"
                      >
                        <Download className="w-3 h-3" />
                        <span>Export .md</span>
                      </button>
                    </div>
                    <textarea
                      value={selectedOutput.content}
                      onChange={(e) => {
                        const updated = { ...selectedOutput, content: e.target.value };
                        setSelectedOutput(updated);
                        setOutputs((prev) => prev.map((o) => (o.id === updated.id ? updated : o)));
                      }}
                      className="flex-1 w-full p-3 text-xs font-mono leading-relaxed rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.08] resize-none"
                    />
                  </>
                ) : (
                  <div className="text-xs text-slate-500 py-8 text-center">
                    Generate a Research Report, Summary, Study Guide, FAQ, Flashcards, Quiz, Mind Map, Literature Review, or Bibliography from your selected sources.
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex-1 overflow-y-auto p-3.5 space-y-3 text-xs">
              <p className="text-[11px] text-slate-500 leading-relaxed">
                Transform selected documents into source-traceable Unsloth training datasets with automatic deduplication, length validation, and PII scanning.
              </p>
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={dsFormat}
                  onChange={(e) => setDsFormat(e.target.value as (typeof DATASET_FORMATS)[number])}
                  className="px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  {DATASET_FORMATS.map((f) => (
                    <option key={f} value={f}>{f}</option>
                  ))}
                </select>
                <select
                  value={dsExportFormat}
                  onChange={(e) => setDsExportFormat(e.target.value as 'JSONL' | 'JSON' | 'CSV')}
                  className="px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                >
                  <option value="JSONL">JSONL</option>
                  <option value="JSON">JSON</option>
                  <option value="CSV">CSV</option>
                </select>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <input
                  value={dsName}
                  onChange={(e) => setDsName(e.target.value)}
                  placeholder="Dataset name..."
                  className="col-span-2 px-2.5 py-1.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <input
                  type="number"
                  min={2}
                  max={100}
                  value={dsMaxRecords}
                  onChange={(e) => setDsMaxRecords(Number(e.target.value))}
                  className="px-2.5 py-1.5 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                  title="Max records"
                />
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => generateDatasetFromDocs(false)}
                  disabled={dsBusy || selectedSourceIds.length === 0}
                  className="flex-1 py-2 rounded border border-emerald-500/40 text-emerald-600 dark:text-emerald-400 font-medium disabled:opacity-50"
                >
                  Preview & Validate
                </button>
                <button
                  onClick={() => generateDatasetFromDocs(true)}
                  disabled={dsBusy || selectedSourceIds.length === 0}
                  className="flex-1 py-2 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium disabled:opacity-50"
                >
                  Save to Dataset Studio
                </button>
              </div>

              {dsResult && (
                <div className="space-y-2.5">
                  <div className="grid grid-cols-3 gap-2 text-center font-mono">
                    <div className="p-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
                      <div className="text-sm font-semibold text-emerald-500">{dsResult.report.validCount}</div>
                      <div className="text-[10px] text-slate-500">Valid</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
                      <div className="text-sm font-semibold">{dsResult.report.duplicatesRemoved}</div>
                      <div className="text-[10px] text-slate-500">Dupes dropped</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
                      <div className={`text-sm font-semibold ${dsResult.report.piiWarningsCount > 0 ? 'text-amber-500' : 'text-emerald-500'}`}>
                        {dsResult.report.piiWarningsCount}
                      </div>
                      <div className="text-[10px] text-slate-500">PII flags</div>
                    </div>
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono">
                    Split: {dsResult.report.trainCount} train / {dsResult.report.valCount} val / {dsResult.report.testCount} test
                  </div>
                  {dsResult.report.piiWarningsCount > 0 && (
                    <div className="p-2 rounded bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-600 dark:text-amber-400 flex items-start gap-1.5">
                      <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>PII patterns detected in {dsResult.report.piiWarningsCount} row(s). Review before fine-tuning.</span>
                    </div>
                  )}
                  {dsResult.savedDatasetName && (
                    <div className="p-2 rounded bg-emerald-500/10 border border-emerald-500/25 text-[11px] text-emerald-700 dark:text-emerald-300 flex items-center justify-between gap-2">
                      <span>Saved "{dsResult.savedDatasetName}" to Dataset Studio.</span>
                      <button
                        onClick={() => onNavigate('unsloth-training')}
                        className="underline font-medium whitespace-nowrap"
                      >
                        Train QLoRA →
                      </button>
                    </div>
                  )}
                  <pre className="p-2.5 rounded bg-slate-50 dark:bg-[#0d1017] border border-slate-200 dark:border-white/[0.06] text-[10px] font-mono overflow-x-auto max-h-56">
                    {dsResult.serialized}
                  </pre>
                  <button
                    onClick={() =>
                      downloadTextFile(
                        `research_dataset.${dsExportFormat.toLowerCase()}`,
                        dsResult.serialized
                      )
                    }
                    className="w-full py-1.5 rounded bg-slate-900 dark:bg-white/10 text-white text-[11px] font-medium inline-flex items-center justify-center gap-1.5"
                  >
                    <Download className="w-3 h-3" />
                    <span>Export {dsExportFormat}</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

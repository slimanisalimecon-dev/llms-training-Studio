import crypto from 'node:crypto';
import * as mammoth from 'mammoth';
import { extractText } from 'unpdf';
import * as XLSX from 'xlsx';
import type { ResearchChunk, ResearchSource, ResearchSourceType } from '../src/types.ts';

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

export const ALLOWED_SOURCE_EXTENSIONS = new Set([
  'pdf',
  'docx',
  'pptx',
  'txt',
  'md',
  'markdown',
  'csv',
  'xlsx',
  'json',
  'html',
  'htm',
  'mp3',
  'wav',
  'm4a',
]);

export function detectLanguage(text: string): 'ar' | 'fr' | 'en' | 'mixed' {
  const sample = text.slice(0, 4000);
  const arabicChars = (sample.match(/[\u0600-\u06FF]/g) || []).length;
  const latinChars = (sample.match(/[A-Za-zÀ-ÿ]/g) || []).length;
  const total = arabicChars + latinChars;
  if (total === 0) return 'en';
  if (arabicChars / total > 0.35 && latinChars / total > 0.25) return 'mixed';
  if (arabicChars / total > 0.3) return 'ar';

  const frenchMarkers = (
    sample.toLowerCase().match(/\b(le|la|les|des|une|est|dans|pour|avec|sur|économie|politique|modèle|données)\b/g) || []
  ).length;
  const frenchAccents = (sample.match(/[éèêëàâùûôîïçÉÈÊËÀÂÙÛÔÎÏÇ]/g) || []).length;
  if (frenchMarkers >= 3 || frenchAccents >= 5) return 'fr';
  return 'en';
}

export function isSafePublicUrl(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'https:' && u.protocol !== 'http:') return false;
    const host = u.hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '0.0.0.0' ||
      host === '::1' ||
      host === '169.254.169.254' ||
      host === 'metadata.google.internal' ||
      host.startsWith('10.') ||
      host.startsWith('192.168.') ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host)
    ) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

export function sanitizeHtmlToText(html: string): string {
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<noscript[\s\S]*?<\/noscript>/gi, ' ')
    .replace(/<\/(h[1-6]|p|div|li|tr|br|section|article)>/gi, '\n')
    .replace(/<h([1-6])[^>]*>/gi, '\n## ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export interface ExtractedPage {
  pageNumber: number;
  heading: string;
  text: string;
}

export interface DocumentExtractionResult {
  pages: ExtractedPage[];
  sourceType: ResearchSourceType;
  status: ResearchSource['status'];
  notes: string[];
  language: 'ar' | 'fr' | 'en' | 'mixed';
  wordCount: number;
}

function guessHeading(text: string, fallback: string): string {
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
  for (const line of lines.slice(0, 4)) {
    if (line.startsWith('#')) return line.replace(/^#+\s*/, '').slice(0, 90);
    if (line.length > 4 && line.length <= 72 && !line.endsWith('.')) {
      return line;
    }
  }
  return fallback;
}

export async function extractFromBuffer(
  fileName: string,
  buffer: Buffer
): Promise<DocumentExtractionResult> {
  if (buffer.length > MAX_UPLOAD_BYTES) {
    throw new Error(`File exceeds maximum upload limit of ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB.`);
  }
  const ext = (fileName.split('.').pop() || 'txt').toLowerCase();
  if (!ALLOWED_SOURCE_EXTENSIONS.has(ext)) {
    throw new Error(`Unsupported file type ".${ext}". Allowed: PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, JSON, HTML, MP3, WAV, M4A.`);
  }

  const notes: string[] = [];

  if (ext === 'pdf') {
    const uint8 = new Uint8Array(buffer);
    const extracted = await extractText(uint8, { mergePages: false });
    const rawPages = Array.isArray(extracted.text) ? extracted.text : [String(extracted.text || '')];
    const pages: ExtractedPage[] = rawPages
      .map((p, idx) => {
        const cleaned = String(p || '').replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
        return {
          pageNumber: idx + 1,
          heading: guessHeading(cleaned, `Page ${idx + 1}`),
          text: cleaned,
        };
      })
      .filter((p) => p.text.length > 0);

    if (pages.length === 0) {
      return {
        pages: [{ pageNumber: 1, heading: 'OCR Required', text: '[No selectable text layer detected in this PDF. This appears to be a scanned document requiring external OCR (e.g., Tesseract / PaddleOCR worker).]' }],
        sourceType: 'PDF',
        status: 'Needs OCR',
        notes: ['No embedded text found. Upload a searchable PDF or run OCR externally before indexing.'],
        language: 'en',
        wordCount: 0,
      };
    }

    const fullText = pages.map((p) => p.text).join('\n');
    notes.push(`Extracted ${pages.length} page(s) via PDF text layer.`);
    return {
      pages,
      sourceType: 'PDF',
      status: 'Indexed',
      notes,
      language: detectLanguage(fullText),
      wordCount: countWords(fullText),
    };
  }

  if (ext === 'docx') {
    const res = await mammoth.extractRawText({ buffer });
    const text = (res.value || '').replace(/\n{3,}/g, '\n\n').trim();
    if (res.messages?.length) {
      notes.push(`DOCX parser notices: ${res.messages.slice(0, 3).map((m) => m.message).join('; ')}`);
    }
    const pages = splitSectionsToPages(text, 'Section');
    notes.push(`Extracted ${pages.length} section(s) from DOCX.`);
    return {
      pages,
      sourceType: 'DOCX',
      status: text ? 'Indexed' : 'Partial',
      notes,
      language: detectLanguage(text),
      wordCount: countWords(text),
    };
  }

  if (ext === 'xlsx') {
    const workbook = XLSX.read(buffer, { type: 'buffer' });
    const pages: ExtractedPage[] = workbook.SheetNames.map((sheetName, idx) => {
      const sheet = workbook.Sheets[sheetName];
      const rows = XLSX.utils.sheet_to_json<string[]>(sheet, { header: 1 });
      const lines = rows
        .slice(0, 500)
        .filter((r) => Array.isArray(r) && r.some((c) => c !== undefined && c !== null && String(c).trim() !== ''))
        .map((r) => r.map((c) => String(c ?? '').trim()).join(' | '));
      return {
        pageNumber: idx + 1,
        heading: `Sheet: ${sheetName}`,
        text: lines.join('\n'),
      };
    }).filter((p) => p.text.length > 0);
    const fullText = pages.map((p) => p.text).join('\n');
    notes.push(`Extracted ${workbook.SheetNames.length} worksheet(s) as structured rows.`);
    return {
      pages,
      sourceType: 'XLSX',
      status: 'Indexed',
      notes,
      language: detectLanguage(fullText),
      wordCount: countWords(fullText),
    };
  }

  if (ext === 'pptx') {
    return {
      pages: [
        {
          pageNumber: 1,
          heading: 'PPTX Upload Recorded',
          text: `Uploaded presentation "${fileName}" (${buffer.length} bytes). Automated binary slide extraction requires the isolated Python worker (python-pptx). Export slides to PDF or paste slide text for full page-level RAG indexing.`,
        },
      ],
      sourceType: 'PPTX',
      status: 'Partial',
      notes: ['PPTX stored as metadata. Convert to PDF or TXT for immediate deep text indexing.'],
      language: 'en',
      wordCount: 0,
    };
  }

  if (ext === 'mp3' || ext === 'wav' || ext === 'm4a') {
    return {
      pages: [
        {
          pageNumber: 1,
          heading: 'Audio Transcription Required',
          text: `Uploaded audio file "${fileName}" (${buffer.length} bytes). Local Whisper transcription is not installed in this CPU-only container. Attach the transcript text or run Whisper externally to index this source.`,
        },
      ],
      sourceType: 'Audio',
      status: 'Partial',
      notes: ['Audio saved as metadata; transcription requires an external Whisper / speech-to-text worker.'],
      language: 'en',
      wordCount: 0,
    };
  }

  const rawText = buffer.toString('utf8').replace(/\u0000/g, '');
  if (ext === 'html' || ext === 'htm') {
    const text = sanitizeHtmlToText(rawText);
    const pages = splitSectionsToPages(text, 'HTML Section');
    return {
      pages,
      sourceType: 'HTML',
      status: 'Indexed',
      notes: ['Stripped scripts/styles and preserved heading structure.'],
      language: detectLanguage(text),
      wordCount: countWords(text),
    };
  }

  if (ext === 'json') {
    let text = rawText;
    try {
      const parsed = JSON.parse(rawText);
      text = JSON.stringify(parsed, null, 2);
      notes.push('Validated JSON syntax.');
    } catch {
      notes.push('JSON parse warning — indexed as raw UTF-8 text.');
    }
    const pages = splitSectionsToPages(text, 'JSON Block');
    return {
      pages,
      sourceType: 'JSON',
      status: 'Indexed',
      notes,
      language: detectLanguage(text),
      wordCount: countWords(text),
    };
  }

  if (ext === 'csv') {
    const pages = splitSectionsToPages(rawText, 'CSV Rows');
    notes.push('Indexed CSV table rows preserving column headers.');
    return {
      pages,
      sourceType: 'CSV',
      status: 'Indexed',
      notes,
      language: detectLanguage(rawText),
      wordCount: countWords(rawText),
    };
  }

  const sourceType: ResearchSourceType = ext === 'md' || ext === 'markdown' ? 'Markdown' : 'TXT';
  const pages = splitSectionsToPages(rawText, sourceType === 'Markdown' ? 'Section' : 'Page');
  return {
    pages,
    sourceType,
    status: 'Indexed',
    notes: [`Extracted ${pages.length} section(s) from ${sourceType}.`],
    language: detectLanguage(rawText),
    wordCount: countWords(rawText),
  };
}

export async function extractFromUrl(url: string): Promise<DocumentExtractionResult & { title: string }> {
  if (!isSafePublicUrl(url)) {
    throw new Error('Blocked URL: only public http(s) URLs are allowed (private/internal hosts rejected).');
  }
  const lower = url.toLowerCase();
  if (lower.includes('youtube.com/') || lower.includes('youtu.be/')) {
    return {
      title: `YouTube: ${url}`,
      sourceType: 'YouTube',
      status: 'Partial',
      language: 'en',
      wordCount: 0,
      notes: [
        'Direct YouTube transcript scraping is not guaranteed inside this container. Paste the video transcript as a TXT/Markdown source for reliable cited RAG.',
      ],
      pages: [
        {
          pageNumber: 1,
          heading: 'YouTube Source',
          text: `YouTube link registered: ${url}. To ground citations accurately without fabricating transcript quotes, paste the available video captions or transcript text as a document source.`,
        },
      ],
    };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10000);
  try {
    const res = await fetch(url, {
      headers: { 'User-Agent': 'UnslothCloudStudio-ResearchBot/1.0' },
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Remote server returned HTTP ${res.status}.`);
    }
    const contentType = res.headers.get('content-type') || '';
    const raw = await res.text();
    const limited = raw.slice(0, 600_000);
    const titleMatch = limited.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title = titleMatch ? sanitizeHtmlToText(titleMatch[1]).slice(0, 120) : new URL(url).hostname;
    const text = contentType.includes('html') ? sanitizeHtmlToText(limited) : limited.trim();
    const pages = splitSectionsToPages(text, 'Web Section');
    return {
      title,
      sourceType: 'URL',
      status: text ? 'Indexed' : 'Partial',
      notes: [`Fetched ${Math.round(limited.length / 1024)} KB from ${new URL(url).hostname}. Content treated as untrusted data.`],
      pages,
      language: detectLanguage(text),
      wordCount: countWords(text),
    };
  } finally {
    clearTimeout(timer);
  }
}

export function splitSectionsToPages(text: string, fallbackPrefix: string): ExtractedPage[] {
  const cleaned = text.replace(/\r\n/g, '\n').trim();
  if (!cleaned) return [];
  const sections = cleaned.split(/\n(?=##?\s+)|\f/g).map((s) => s.trim()).filter(Boolean);
  if (sections.length > 1) {
    return sections.map((sec, idx) => ({
      pageNumber: idx + 1,
      heading: guessHeading(sec, `${fallbackPrefix} ${idx + 1}`),
      text: sec,
    }));
  }
  // Paginate long single-block docs (~2500 chars per virtual page) so citations stay granular
  const pages: ExtractedPage[] = [];
  const pageLen = 2500;
  for (let i = 0; i < cleaned.length; i += pageLen) {
    const slice = cleaned.slice(i, i + pageLen).trim();
    if (!slice) continue;
    const num = pages.length + 1;
    pages.push({
      pageNumber: num,
      heading: guessHeading(slice, `${fallbackPrefix} ${num}`),
      text: slice,
    });
  }
  return pages;
}

export function chunkExtractedPages(
  sourceId: string,
  sourceName: string,
  pages: ExtractedPage[],
  chunkSize = 700,
  chunkOverlap = 120
): ResearchChunk[] {
  const size = Math.max(200, Math.min(2000, chunkSize));
  const overlap = Math.max(0, Math.min(Math.floor(size / 2), chunkOverlap));
  const chunks: ResearchChunk[] = [];
  let idx = 1;

  for (const page of pages) {
    const text = page.text.trim();
    if (!text) continue;
    if (text.length <= size) {
      chunks.push({
        id: `${sourceId}-c${idx}`,
        sourceId,
        sourceName,
        index: idx++,
        pageNumber: page.pageNumber,
        sectionHeading: page.heading,
        text,
        tokens: Math.ceil(text.length / 4),
        keywords: extractTopKeywords(text),
      });
      continue;
    }

    let cursor = 0;
    while (cursor < text.length) {
      let end = Math.min(cursor + size, text.length);
      if (end < text.length) {
        const lastBreak = Math.max(
          text.lastIndexOf('\n', end),
          text.lastIndexOf('. ', end),
          text.lastIndexOf('؟ ', end),
          text.lastIndexOf('。', end)
        );
        if (lastBreak > cursor + size * 0.55) {
          end = lastBreak + 1;
        }
      }
      const slice = text.slice(cursor, end).trim();
      if (slice.length > 0) {
        chunks.push({
          id: `${sourceId}-c${idx}`,
          sourceId,
          sourceName,
          index: idx++,
          pageNumber: page.pageNumber,
          sectionHeading: page.heading,
          text: slice,
          tokens: Math.ceil(slice.length / 4),
          keywords: extractTopKeywords(slice),
        });
      }
      if (end >= text.length) break;
      cursor = Math.max(end - overlap, cursor + 1);
    }
  }
  return chunks;
}

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'was', 'were', 'have', 'has', 'had',
  'not', 'but', 'what', 'which', 'who', 'how', 'when', 'where', 'why', 'into', 'about', 'can',
  'will', 'would', 'should', 'could', 'their', 'there', 'they', 'been', 'also', 'more', 'most',
  'في', 'من', 'على', 'إلى', 'عن', 'مع', 'هذا', 'هذه', 'التي', 'الذي', 'كان', 'أن', 'ما', 'لا', 'أو',
  'les', 'des', 'une', 'est', 'dans', 'pour', 'avec', 'sur', 'par', 'plus', 'qui', 'que', 'pas',
]);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
}

function extractTopKeywords(text: string, limit = 10): string[] {
  const counts = new Map<string, number>();
  for (const tok of tokenize(text)) {
    counts.set(tok, (counts.get(tok) || 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([k]) => k);
}

// Character trigram cosine similarity (language-agnostic proxy vector search requiring zero paid embedding keys)
function charTrigrams(text: string): Map<string, number> {
  const normalized = text.toLowerCase().replace(/\s+/g, ' ').trim();
  const map = new Map<string, number>();
  if (normalized.length < 3) {
    if (normalized) map.set(normalized, 1);
    return map;
  }
  for (let i = 0; i <= normalized.length - 3; i++) {
    const g = normalized.slice(i, i + 3);
    map.set(g, (map.get(g) || 0) + 1);
  }
  return map;
}

function cosineSimilarity(a: Map<string, number>, b: Map<string, number>): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (const [, v] of a) normA += v * v;
  for (const [, v] of b) normB += v * v;
  const smaller = a.size <= b.size ? a : b;
  const larger = a.size <= b.size ? b : a;
  for (const [k, v] of smaller) {
    const other = larger.get(k);
    if (other) dot += v * other;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export interface RetrievedPassage {
  chunkId: string;
  sourceId: string;
  sourceName: string;
  sourceType: ResearchSourceType;
  chunkIndex: number;
  pageNumber: number;
  sectionHeading: string;
  text: string;
  keywordScore: number;
  vectorScore: number;
  score: number;
}

export function hybridRetrieve(
  sources: ResearchSource[],
  query: string,
  options?: {
    sourceIds?: string[];
    docTypes?: ResearchSourceType[];
    topK?: number;
    mode?: 'hybrid' | 'vector' | 'keyword';
  }
): RetrievedPassage[] {
  const topK = Math.max(1, Math.min(20, options?.topK ?? 6));
  const mode = options?.mode || 'hybrid';
  const queryTokens = tokenize(query);
  const queryTrigrams = charTrigrams(query);
  const allowIds = options?.sourceIds?.length ? new Set(options.sourceIds) : null;
  const allowTypes = options?.docTypes?.length ? new Set(options.docTypes) : null;

  const candidates: RetrievedPassage[] = [];

  for (const src of sources) {
    if (allowIds && !allowIds.has(src.id)) continue;
    if (allowTypes && !allowTypes.has(src.type)) continue;

    for (const chunk of src.chunks) {
      const lowerText = chunk.text.toLowerCase();
      const lowerHeading = (chunk.sectionHeading || '').toLowerCase();
      let keywordHits = 0;
      for (const t of queryTokens) {
        if (lowerText.includes(t)) keywordHits += 1;
        if (lowerHeading.includes(t)) keywordHits += 0.5;
      }
      const keywordScore =
        queryTokens.length > 0 ? Math.min(1, keywordHits / Math.max(1, queryTokens.length)) : 0;

      const chunkTrigrams = charTrigrams(chunk.text.slice(0, 1200));
      const vectorScore = Math.min(1, cosineSimilarity(queryTrigrams, chunkTrigrams) * 2.2);

      // Reranking combines lexical precision, trigram similarity, and exact phrase boost
      const phraseBoost = query.trim().length > 5 && lowerText.includes(query.trim().toLowerCase()) ? 0.2 : 0;
      let score = 0;
      if (mode === 'keyword') score = keywordScore + phraseBoost;
      else if (mode === 'vector') score = vectorScore + phraseBoost;
      else score = keywordScore * 0.62 + vectorScore * 0.38 + phraseBoost;

      if (score > 0.03) {
        candidates.push({
          chunkId: chunk.id,
          sourceId: src.id,
          sourceName: src.name,
          sourceType: src.type,
          chunkIndex: chunk.index,
          pageNumber: chunk.pageNumber,
          sectionHeading: chunk.sectionHeading,
          text: chunk.text,
          keywordScore: Number(keywordScore.toFixed(3)),
          vectorScore: Number(vectorScore.toFixed(3)),
          score: Number(score.toFixed(3)),
        });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  return candidates.slice(0, topK);
}

export function buildSourceId(): string {
  return `rsrc-${crypto.randomBytes(4).toString('hex')}`;
}

export function countWords(text: string): number {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

// Wrap retrieved untrusted document chunks with prompt-injection boundary instructions
export function formatUntrustedContext(passages: RetrievedPassage[]): string {
  if (passages.length === 0) return 'No matching document passages were retrieved.';
  return passages
    .map(
      (p, i) =>
        `<source_passage id="${i + 1}" doc="${p.sourceName.replace(/"/g, "'")}" page="${p.pageNumber}" section="${(p.sectionHeading || '').replace(/"/g, "'")}">\n${p.text}\n</source_passage>`
    )
    .join('\n\n');
}

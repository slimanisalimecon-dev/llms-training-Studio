import type { ResearchSource } from '../src/types.ts';

export type DocDatasetFormat =
  | 'Instruction'
  | 'Input/Output'
  | 'Chat messages'
  | 'Question/Answer'
  | 'Multi-turn'
  | 'Classification';

export interface GeneratedDocRecord {
  record: Record<string, unknown>;
  sourceDoc: string;
  pageNumber: number;
  language: string;
  piiFlags: string[];
  valid: boolean;
  validationReason?: string;
}

export interface DatasetQualityReport {
  totalGenerated: number;
  validCount: number;
  duplicatesRemoved: number;
  emptyRemoved: number;
  tooShortRemoved: number;
  piiWarningsCount: number;
  trainCount: number;
  valCount: number;
  testCount: number;
}

const PII_PATTERNS: Array<{ label: string; regex: RegExp }> = [
  { label: 'email', regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b/ },
  { label: 'phone', regex: /(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}/ },
  { label: 'api_key', regex: /\b(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})\b/ },
  { label: 'ssn_like', regex: /\b\d{3}-\d{2}-\d{4}\b/ },
];

export function scanPii(text: string): string[] {
  const flags: string[] = [];
  for (const p of PII_PATTERNS) {
    if (p.regex.test(text)) flags.push(p.label);
  }
  return flags;
}

export function buildExtractiveRecordsFromSources(
  sources: ResearchSource[],
  format: DocDatasetFormat,
  maxRecords = 24
): GeneratedDocRecord[] {
  const out: GeneratedDocRecord[] = [];

  for (const src of sources) {
    for (const chunk of src.chunks) {
      if (out.length >= maxRecords) break;
      const cleanText = chunk.text.replace(/\s+/g, ' ').trim();
      if (cleanText.length < 40) continue;

      const heading = chunk.sectionHeading || `${src.name} (p.${chunk.pageNumber})`;
      const sentences = cleanText
        .split(/(?<=[.!?؟])\s+/)
        .map((s) => s.trim())
        .filter((s) => s.length > 20);
      const answerText = (sentences.slice(0, 3).join(' ') || cleanText).slice(0, 900);
      const question =
        src.language === 'ar'
          ? `ما الذي يوضحه القسم "${heading}" في وثيقة "${src.name}"؟`
          : src.language === 'fr'
            ? `Que précise la section "${heading}" du document "${src.name}" ?`
            : `Based on "${src.name}" (${heading}), what key points are stated?`;

      let record: Record<string, unknown>;
      if (format === 'Chat messages') {
        record = {
          messages: [
            { role: 'system', content: 'Answer strictly from the provided source material with citations.' },
            { role: 'user', content: question },
            { role: 'assistant', content: `${answerText} [Source: ${src.name}, p.${chunk.pageNumber}]` },
          ],
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      } else if (format === 'Question/Answer') {
        record = {
          question,
          answer: answerText,
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      } else if (format === 'Multi-turn') {
        record = {
          conversations: [
            { from: 'human', value: question },
            { from: 'gpt', value: answerText },
            { from: 'human', value: src.language === 'ar' ? 'اذكر المصدر والصفحة.' : 'Cite the source and page.' },
            { from: 'gpt', value: `Source: ${src.name}, page ${chunk.pageNumber} (${heading}).` },
          ],
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      } else if (format === 'Classification') {
        record = {
          text: answerText.slice(0, 400),
          label: heading.slice(0, 60),
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      } else if (format === 'Input/Output') {
        record = {
          input: question,
          output: answerText,
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      } else {
        record = {
          instruction: question,
          input: `Document: ${src.name}, page ${chunk.pageNumber}`,
          output: answerText,
          source_doc: src.name,
          page_number: chunk.pageNumber,
        };
      }

      const serialized = JSON.stringify(record);
      out.push({
        record,
        sourceDoc: src.name,
        pageNumber: chunk.pageNumber,
        language: src.language,
        piiFlags: scanPii(serialized),
        valid: true,
      });
    }
  }

  return out;
}

export function validateAndFilterRecords(
  records: GeneratedDocRecord[],
  options?: { minLength?: number; trainPct?: number; valPct?: number }
): { cleaned: GeneratedDocRecord[]; report: DatasetQualityReport } {
  const minLength = options?.minLength ?? 20;
  const trainPct = options?.trainPct ?? 80;
  const valPct = options?.valPct ?? 10;

  const seen = new Set<string>();
  const cleaned: GeneratedDocRecord[] = [];
  let duplicatesRemoved = 0;
  let emptyRemoved = 0;
  let tooShortRemoved = 0;
  let piiWarningsCount = 0;

  for (const item of records) {
    const raw = JSON.stringify(item.record);
    if (!raw || raw === '{}') {
      emptyRemoved++;
      continue;
    }
    const contentValues = Object.values(item.record)
      .map((v) => (typeof v === 'string' ? v : JSON.stringify(v)))
      .join(' ')
      .trim();
    if (contentValues.length < minLength) {
      tooShortRemoved++;
      continue;
    }
    const normalizedKey = contentValues.toLowerCase().replace(/\s+/g, ' ');
    if (seen.has(normalizedKey)) {
      duplicatesRemoved++;
      continue;
    }
    seen.add(normalizedKey);
    const pii = scanPii(raw);
    if (pii.length > 0) piiWarningsCount++;
    cleaned.push({ ...item, piiFlags: pii, valid: true });
  }

  const total = cleaned.length;
  const trainCount = Math.floor((total * trainPct) / 100);
  const valCount = Math.floor((total * valPct) / 100);
  const testCount = Math.max(0, total - trainCount - valCount);

  return {
    cleaned,
    report: {
      totalGenerated: records.length,
      validCount: total,
      duplicatesRemoved,
      emptyRemoved,
      tooShortRemoved,
      piiWarningsCount,
      trainCount,
      valCount,
      testCount,
    },
  };
}

export function serializeDatasetRecords(
  records: GeneratedDocRecord[],
  exportFormat: 'JSONL' | 'JSON' | 'CSV'
): string {
  const objs = records.map((r) => r.record);
  if (exportFormat === 'JSON') return JSON.stringify(objs, null, 2);
  if (exportFormat === 'CSV') {
    const keys = Array.from(new Set(objs.flatMap((o) => Object.keys(o))));
    const escape = (v: unknown) => {
      const s = typeof v === 'string' ? v : JSON.stringify(v ?? '');
      return `"${s.replace(/"/g, '""')}"`;
    };
    return [keys.join(','), ...objs.map((o) => keys.map((k) => escape(o[k])).join(','))].join('\n');
  }
  return objs.map((o) => JSON.stringify(o)).join('\n');
}

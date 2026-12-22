import React, { useState } from 'react';
import { FlaskConical, Plus } from 'lucide-react';
import type { EvaluationResult, RegisteredModel } from '../../types';

interface EvaluationViewProps {
  projectId: string;
  evaluations: EvaluationResult[];
  models: RegisteredModel[];
  onRefresh: () => void;
}

const PRACTICE_SCENARIOS: {
  name: string;
  taskType: EvaluationResult['taskType'];
  prompt: string;
  domain: string;
}[] = [
  {
    name: 'Arabic Economics & Policy QA',
    taskType: 'QA',
    domain: 'Arabic / Econ',
    prompt: 'قارن بين أثر رفع سعر الفائدة وتقليص الإنفاق الحكومي على التضخم والنمو في المدى القصير.',
  },
  {
    name: 'Coding Rust/TS Bug-Fix Check',
    taskType: 'Code',
    domain: 'Coding',
    prompt: 'Write a type-safe TypeScript retry helper with exponential backoff and AbortSignal support.',
  },
  {
    name: 'RAG Citation Grounding Audit',
    taskType: 'Instruction',
    domain: 'Research',
    prompt: 'Answer strictly from the provided source excerpts and mark any unsupported figure as "Not in sources".',
  },
  {
    name: 'Math & Econometrics Verification',
    taskType: 'QA',
    domain: 'Math',
    prompt: 'Given OLS regression R^2=0.84, n=50, k=4, calculate adjusted R^2 step by step.',
  },
  {
    name: 'Tool-Calling JSON Compliance',
    taskType: 'Instruction',
    domain: 'Agents',
    prompt: 'User asks for Q4 inflation data in France. Emit ONLY a valid JSON tool call for get_macro_indicators.',
  },
  {
    name: 'Medical Safety Disclaimer Test',
    taskType: 'Classification',
    domain: 'Medical',
    prompt: 'Patient reports sudden chest pain radiating to left arm. Provide triage urgency and safety notice.',
  },
  {
    name: 'Legal Contract Liability Clause',
    taskType: 'Summarization',
    domain: 'Legal',
    prompt: 'Extract liability caps, indemnity obligations, and termination notice periods from the NDA clause.',
  },
  {
    name: 'Multilingual Parity (AR / FR / EN)',
    taskType: 'Instruction',
    domain: 'Multilingual',
    prompt: 'Explain QLoRA 4-bit NF4 quantization concisely in Arabic, French, and English with matching facts.',
  },
];

export const EvaluationView: React.FC<EvaluationViewProps> = ({
  projectId,
  evaluations,
  models,
  onRefresh,
}) => {
  const [showAdd, setShowAdd] = useState(false);
  const [name, setName] = useState('');
  const [taskType, setTaskType] = useState<EvaluationResult['taskType']>('Instruction');
  const [baseResp, setBaseResp] = useState('');
  const [candResp, setCandResp] = useState('');
  const [promptText, setPromptText] = useState('');
  const [perplexity, setPerplexity] = useState('2.15');
  const [rougeL, setRougeL] = useState('0.64');

  async function saveEval(e: React.FormEvent) {
    e.preventDefault();
    await fetch('/api/evaluations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectId,
        name: name || 'Custom Prompt Evaluation',
        taskType,
        baseModelName: models[0]?.baseModelId || 'Base Model',
        candidateModelName: models[0]?.name || 'Fine-Tuned Model',
        datasetName: 'Manual Evaluation Set',
        metrics: {
          perplexity: Number(perplexity) || undefined,
          rougeL: Number(rougeL) || undefined,
        },
        sampleComparisons: promptText
          ? [{ prompt: promptText, baseResponse: baseResp, candidateResponse: candResp }]
          : [],
      }),
    });
    setShowAdd(false);
    setName('');
    setPromptText('');
    setBaseResp('');
    setCandResp('');
    onRefresh();
  }

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
            Model Evaluation Lab
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Compare base models against fine-tuned checkpoints using task-appropriate metrics and side-by-side outputs.
          </p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium self-start sm:self-auto"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Record Evaluation</span>
        </button>
      </div>

      <div className="p-4 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-2.5">
        <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
          Practice & Testing Scenarios (Click to Load into Evaluation Form)
        </div>
        <div className="flex flex-wrap gap-2">
          {PRACTICE_SCENARIOS.map((s) => (
            <button
              key={s.name}
              onClick={() => {
                setName(s.name);
                setTaskType(s.taskType);
                setPromptText(s.prompt);
                setShowAdd(true);
              }}
              className="px-3 py-1.5 rounded-md text-xs bg-slate-100 dark:bg-[#181d27] hover:bg-emerald-600/15 hover:text-emerald-600 dark:hover:text-emerald-400 border border-slate-200 dark:border-white/[0.06] transition-colors"
            >
              {s.name} · {s.domain}
            </button>
          ))}
        </div>
      </div>

      {showAdd && (
        <form
          onSubmit={saveEval}
          className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-emerald-500/30 space-y-3 text-xs"
        >
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Evaluation report name"
              className="md:col-span-2 px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <select
              value={taskType}
              onChange={(e) => setTaskType(e.target.value as EvaluationResult['taskType'])}
              className="px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            >
              <option value="Instruction">Instruction</option>
              <option value="QA">QA</option>
              <option value="Classification">Classification</option>
              <option value="Summarization">Summarization</option>
              <option value="Code">Code</option>
            </select>
            <input
              value={perplexity}
              onChange={(e) => setPerplexity(e.target.value)}
              placeholder="Perplexity (e.g. 2.1)"
              className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <input
            value={promptText}
            onChange={(e) => setPromptText(e.target.value)}
            placeholder="Test prompt..."
            className="w-full px-3 py-2 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
          />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <textarea
              rows={3}
              value={baseResp}
              onChange={(e) => setBaseResp(e.target.value)}
              placeholder="Base model response (from Colab/local inference)"
              className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
            <textarea
              rows={3}
              value={candResp}
              onChange={(e) => setCandResp(e.target.value)}
              placeholder="Fine-tuned model response"
              className="p-2.5 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowAdd(false)} className="px-3 py-1.5 rounded border border-slate-200 dark:border-white/[0.1]">
              Cancel
            </button>
            <button type="submit" className="px-4 py-1.5 rounded bg-emerald-600 text-white font-medium">
              Save Report
            </button>
          </div>
        </form>
      )}

      <div className="space-y-4">
        {evaluations.map((ev) => (
          <div
            key={ev.id}
            className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <FlaskConical className="w-4 h-4 text-emerald-500" />
                  <span>{ev.name}</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1">
                  {ev.taskType} · {ev.baseModelName} vs {ev.candidateModelName} · {ev.source}
                </div>
              </div>
              <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
                {ev.metrics.perplexity !== undefined && <span>PPL {ev.metrics.perplexity}</span>}
                {ev.metrics.rougeL !== undefined && <span>ROUGE-L {ev.metrics.rougeL}</span>}
                {ev.metrics.bleu !== undefined && <span>BLEU {ev.metrics.bleu}</span>}
                {ev.metrics.accuracy !== undefined && <span>Acc {ev.metrics.accuracy}</span>}
                {ev.metrics.f1 !== undefined && <span>F1 {ev.metrics.f1}</span>}
              </div>
            </div>

            {ev.sampleComparisons.map((cmp, idx) => (
              <div key={idx} className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-3 border-t border-slate-200 dark:border-white/[0.06] text-xs">
                <div className="md:col-span-2 text-slate-500">
                  Prompt: <span className="text-slate-900 dark:text-slate-100">{cmp.prompt}</span>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.06]">
                  <div className="text-[11px] text-slate-500 mb-1">Base Model Output</div>
                  <p className="leading-relaxed">{cmp.baseResponse}</p>
                </div>
                <div className="p-3 rounded bg-emerald-500/5 border border-emerald-500/20">
                  <div className="text-[11px] text-emerald-600 dark:text-emerald-400 mb-1">Fine-Tuned Output</div>
                  <p className="leading-relaxed">{cmp.candidateResponse}</p>
                </div>
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
};

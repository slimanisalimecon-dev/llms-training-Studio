import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { MetricPoint, TrainingJob } from '../src/types.ts';

export type AuditCheckStatus = 'pass' | 'warn' | 'fail';

export interface AuditCheckItem {
  id: string;
  category: 'integrity' | 'forensics' | 'efficiency' | 'generalization';
  title: string;
  titleAr: string;
  status: AuditCheckStatus;
  detail: string;
  detailAr: string;
}

export type AuditVerdict =
  | 'VERIFIED_AUTHENTIC'
  | 'WARNING_LOW_EFFICIENCY'
  | 'REJECTED_SUSPICIOUS_OR_FAKE';

export interface TrainingAuditInput {
  jobId?: string;
  jobName?: string;
  baseModelId?: string;
  provenance?: string;
  expectedSteps?: number;
  expectedLoraRank?: number;
  metrics?: MetricPoint[];
  trainerStateJson?: string;
  artifactManifestJson?: string;
  adapterConfigJson?: string;
  /** Optional local file path (safetensors, .k3l, or directory) inside safe workspace/tmp for binary check */
  artifactFilePath?: string;
  /** Optional raw base64/Buffer header bytes for .k3l or .safetensors binary verification */
  artifactBuffer?: Buffer;
}

export interface TrainingAuditReport {
  auditId: string;
  auditedAt: string;
  verdict: AuditVerdict;
  efficiencyScore: number;
  efficiencyGrade: 'A' | 'B' | 'C' | 'D' | 'F';
  fraudRiskScore: number;
  fraudRiskLevel: 'LOW' | 'MEDIUM' | 'CRITICAL';
  summary: string;
  summaryAr: string;
  metricsSummary: {
    pointsCount: number;
    stepsCovered: number;
    initialLoss: number | null;
    finalLoss: number | null;
    lossDropPct: number | null;
    meanGradNorm: number | null;
    finalValLoss: number | null;
  };
  artifactSummary: {
    hasManifest: boolean;
    hasAdapterConfig: boolean;
    binaryVerified: boolean;
    binaryFormat: string | null;
    verifiedFilesCount: number;
    totalBytes: number;
  };
  checks: AuditCheckItem[];
  auditSealSha256: string;
  metricsDigestSha256: string;
}

const K3L_MAGIC = 0x004c334b; /* "K3L\0" matching streaming_moe.c */

function parseTrainerStateMetrics(rawJson: string): MetricPoint[] {
  const parsed = JSON.parse(rawJson) as Record<string, unknown>;
  const hist = Array.isArray(parsed?.log_history)
    ? parsed.log_history
    : Array.isArray(parsed)
      ? parsed
      : [];
  const points: MetricPoint[] = [];
  for (const row of hist) {
    if (!row || typeof row !== 'object') continue;
    const r = row as Record<string, unknown>;
    const step = Number(r.step ?? r.global_step ?? points.length + 1);
    const trainLoss =
      typeof r.loss === 'number'
        ? r.loss
        : typeof r.train_loss === 'number'
          ? r.train_loss
          : undefined;
    const valLoss =
      typeof r.eval_loss === 'number'
        ? r.eval_loss
        : typeof r.val_loss === 'number'
          ? r.val_loss
          : undefined;
    const learningRate = typeof r.learning_rate === 'number' ? r.learning_rate : undefined;
    const gradNorm = typeof r.grad_norm === 'number' ? r.grad_norm : undefined;
    const epoch = typeof r.epoch === 'number' ? r.epoch : undefined;
    if (trainLoss !== undefined || valLoss !== undefined) {
      points.push({ step, epoch, trainLoss, valLoss, learningRate, gradNorm });
    }
  }
  return points;
}

function inspectK3lBinary(buf: Buffer): {
  valid: boolean;
  reason: string;
  reasonAr: string;
  rank?: number;
  layers?: number;
  experts?: number;
  l2Norm?: number;
} {
  if (buf.length < 36) {
    return {
      valid: false,
      reason: `Binary .k3l file too small (${buf.length} bytes < 36 byte header).`,
      reasonAr: `ملف الأوزان الثنائي .k3l صغير جداً (${buf.length} بايت).`,
    };
  }
  const magic = buf.readUInt32LE(0);
  if (magic !== K3L_MAGIC) {
    return {
      valid: false,
      reason: `Invalid K3L magic header 0x${magic.toString(16)} (expected 0x${K3L_MAGIC.toString(16)}).`,
      reasonAr: `ترويسة ملف الأوزان .k3l غير صحيحة (فشل التوقيع الثنائي).`,
    };
  }
  const rank = buf.readUInt32LE(8);
  const layers = buf.readUInt32LE(12);
  const experts = buf.readUInt32LE(16);
  const dim = buf.readUInt32LE(20);
  const hiddenDim = buf.readUInt32LE(24);
  const vocab = buf.readUInt32LE(28);
  if (rank === 0 || layers === 0 || experts === 0 || dim === 0 || hiddenDim === 0 || vocab === 0) {
    return {
      valid: false,
      reason: 'K3L header declares zero dimensions.',
      reasonAr: 'أبعاد المصفوفات في ملف .k3l تساوي صفراً.',
    };
  }
  // Sample float weights after 36-byte header to verify weights are NOT all zeros / NaN
  const weightStart = 36;
  const numFloats = Math.min(2048, Math.floor((buf.length - weightStart) / 4));
  let sumSq = 0;
  let hasNaN = false;
  for (let i = 0; i < numFloats; i++) {
    const v = buf.readFloatLE(weightStart + i * 4);
    if (!Number.isFinite(v)) {
      hasNaN = true;
      break;
    }
    sumSq += v * v;
  }
  if (hasNaN) {
    return {
      valid: false,
      reason: 'Corrupted NaN/Inf weights inside .k3l LoRA checkpoint.',
      reasonAr: 'يحتوي ملف الأوزان .k3l على قيم تالفة (NaN/Inf).',
    };
  }
  const l2Norm = Math.sqrt(sumSq);
  if (l2Norm < 1e-7) {
    return {
      valid: false,
      reason: 'Dummy all-zero tensor weights detected in .k3l checkpoint.',
      reasonAr: 'تم اكتشاف ملف أوزان فارغ (جميع القيم أصفار — غير مدرّب).',
    };
  }
  return {
    valid: true,
    reason: `Verified .k3l binary (rank=${rank}, layers=${layers}, experts=${experts}, sampled L2=${l2Norm.toFixed(3)}).`,
    reasonAr: `تم التحقق من ملف الأوزان الثنائي .k3l (رتبة ${rank}، طاقة أوزان غير صفرية ${l2Norm.toFixed(3)}).`,
    rank,
    layers,
    experts,
    l2Norm,
  };
}

function inspectSafetensorsBinary(buf: Buffer): {
  valid: boolean;
  reason: string;
  reasonAr: string;
  tensorCount: number;
  loraTensorCount: number;
} {
  if (buf.length < 16) {
    return {
      valid: false,
      reason: 'Safetensors file smaller than 16 bytes.',
      reasonAr: 'ملف safetensors صغير جداً وتالف.',
      tensorCount: 0,
      loraTensorCount: 0,
    };
  }
  const headerLenBig = buf.readBigUInt64LE(0);
  const headerLen = Number(headerLenBig);
  if (!Number.isFinite(headerLen) || headerLen <= 2 || headerLen > Math.min(buf.length - 8, 32 * 1024 * 1024)) {
    return {
      valid: false,
      reason: `Invalid safetensors header length (${headerLen}).`,
      reasonAr: `ترويسة ملف safetensors غير صالحة.`,
      tensorCount: 0,
      loraTensorCount: 0,
    };
  }
  try {
    const headerJson = JSON.parse(buf.subarray(8, 8 + headerLen).toString('utf8')) as Record<string, unknown>;
    const tensorKeys = Object.keys(headerJson).filter((k) => k !== '__metadata__');
    const loraKeys = tensorKeys.filter((k) => k.toLowerCase().includes('lora_'));
    if (tensorKeys.length === 0) {
      return {
        valid: false,
        reason: 'Safetensors file contains zero tensors.',
        reasonAr: 'ملف safetensors لا يحتوي على أي مصفوفات أوزان.',
        tensorCount: 0,
        loraTensorCount: 0,
      };
    }
    return {
      valid: true,
      reason: `Verified safetensors binary (${tensorKeys.length} tensors, ${loraKeys.length} LoRA matrices).`,
      reasonAr: `تم التحقق من ملف safetensors (${tensorKeys.length} مصفوفة، منها ${loraKeys.length} مصفوفة LoRA).`,
      tensorCount: tensorKeys.length,
      loraTensorCount: loraKeys.length,
    };
  } catch {
    return {
      valid: false,
      reason: 'Malformed JSON metadata in safetensors header.',
      reasonAr: 'بيانات JSON داخل ملف safetensors غير صالحة.',
      tensorCount: 0,
      loraTensorCount: 0,
    };
  }
}

export function auditTrainingRun(input: TrainingAuditInput): TrainingAuditReport {
  const checks: AuditCheckItem[] = [];
  const auditedAt = new Date().toISOString();
  let metrics: MetricPoint[] = Array.isArray(input.metrics) ? [...input.metrics] : [];

  if (input.trainerStateJson && input.trainerStateJson.trim()) {
    try {
      const parsed = parseTrainerStateMetrics(input.trainerStateJson);
      if (parsed.length > 0) {
        metrics = parsed;
      }
    } catch {
      checks.push({
        id: 'trainer_state_json_parse',
        category: 'integrity',
        title: 'Trainer State JSON Syntax',
        titleAr: 'سلامة صيغة ملف trainer_state.json',
        status: 'fail',
        detail: 'Provided trainer_state.json is invalid JSON.',
        detailAr: 'ملف trainer_state.json غير صالح أو تالف.',
      });
    }
  }

  // 1. Provenance & Reference Example check
  if (input.provenance === 'Reference Example') {
    checks.push({
      id: 'provenance_check',
      category: 'integrity',
      title: 'Training Provenance Verification',
      titleAr: 'التحقق من مصدر التدريب الفعلي',
      status: 'fail',
      detail: 'Run is marked "Reference Example" — illustrative baseline only, not real customer-trained weights.',
      detailAr: 'هذه الوظيفة "مثال مرجعي" فقط وليست تدريباً فعلياً على بيانات الزبون.',
    });
  } else if (input.provenance === 'User Notebook Export' && metrics.length === 0) {
    checks.push({
      id: 'provenance_check',
      category: 'integrity',
      title: 'Training Provenance Verification',
      titleAr: 'التحقق من مصدر التدريب الفعلي',
      status: 'fail',
      detail: 'Notebook was exported, but no real training metrics or checkpoint artifacts have been returned yet.',
      detailAr: 'تم تصدير الدفتر فقط دون إرجاع أي سجلات تدريب أو أوزان حقيقية بعد.',
    });
  } else {
    checks.push({
      id: 'provenance_check',
      category: 'integrity',
      title: 'Training Provenance Verification',
      titleAr: 'التحقق من مصدر التدريب الفعلي',
      status: 'pass',
      detail: `Provenance verified (${input.provenance || 'Direct Submission'}).`,
      detailAr: `مصدر التدريب موثق (${input.provenance || 'فحص مباشر'}).`,
    });
  }

  // 2. Loss Curve Presence & Numerical Validity
  const trainLosses = metrics
    .map((m) => m.trainLoss)
    .filter((v): v is number => typeof v === 'number');
  const valLosses = metrics
    .map((m) => m.valLoss)
    .filter((v): v is number => typeof v === 'number');
  const gradNorms = metrics
    .map((m) => m.gradNorm)
    .filter((v): v is number => typeof v === 'number');
  const lrs = metrics
    .map((m) => m.learningRate)
    .filter((v): v is number => typeof v === 'number');

  const initialLoss = trainLosses.length > 0 ? trainLosses[0] : null;
  const finalLoss = trainLosses.length > 0 ? trainLosses[trainLosses.length - 1] : null;
  const finalValLoss = valLosses.length > 0 ? valLosses[valLosses.length - 1] : null;
  const lossDropPct =
    initialLoss !== null && finalLoss !== null && initialLoss > 0
      ? Number((((initialLoss - finalLoss) / initialLoss) * 100).toFixed(2))
      : null;
  const meanGradNorm =
    gradNorms.length > 0
      ? Number((gradNorms.reduce((a, b) => a + b, 0) / gradNorms.length).toFixed(4))
      : null;

  if (trainLosses.length < 3) {
    checks.push({
      id: 'metrics_sample_size',
      category: 'forensics',
      title: 'Training Metric Continuity',
      titleAr: 'استمرارية نقاط قياس الخسارة',
      status: 'fail',
      detail: `Only ${trainLosses.length} loss point(s) recorded (minimum 3 steps required to verify learning dynamics).`,
      detailAr: `تم تسجيل ${trainLosses.length} نقطة خسارة فقط (الحد الأدنى 3 خطوات للتحقق من حدوث تعلم حقيقي).`,
    });
  } else {
    const hasInvalidNumber = trainLosses.some((v) => !Number.isFinite(v) || v < 0);
    if (hasInvalidNumber) {
      checks.push({
        id: 'numerical_stability',
        category: 'forensics',
        title: 'Numerical Loss Stability',
        titleAr: 'الاستقرار الرقمي للخسارة',
        status: 'fail',
        detail: 'Detected NaN, Infinity, or negative cross-entropy loss values.',
        detailAr: 'تم اكتشاف قيم غير رقمية (NaN/Inf) أو سالبة في منحنى الخسارة.',
      });
    } else {
      checks.push({
        id: 'numerical_stability',
        category: 'forensics',
        title: 'Numerical Loss Stability',
        titleAr: 'الاستقرار الرقمي للخسارة',
        status: 'pass',
        detail: `${trainLosses.length} finite loss measurements verified across steps ${metrics[0]?.step ?? 1}..${metrics[metrics.length - 1]?.step ?? trainLosses.length}.`,
        detailAr: `تم التحقق من سلامة ${trainLosses.length} نقطة خسارة رقمية صالحة.`,
      });
    }
  }

  // 3. Frozen weights / Fake Straight-Line Loss Forensics
  if (trainLosses.length >= 4 && initialLoss !== null && finalLoss !== null) {
    const meanL = trainLosses.reduce((a, b) => a + b, 0) / trainLosses.length;
    const variance =
      trainLosses.reduce((a, b) => a + (b - meanL) * (b - meanL), 0) / trainLosses.length;

    if (variance < 1e-8 || Math.abs(initialLoss - finalLoss) < 1e-4) {
      checks.push({
        id: 'weight_update_activity',
        category: 'forensics',
        title: 'Active Parameter Learning Check',
        titleAr: 'التحقق من تحديث الأوزان فعلياً',
        status: 'fail',
        detail: 'Loss remained flat/frozen across steps — weights did not learn or dummy constant logs were returned.',
        detailAr: 'الخسارة بقيت جامدة بدون تغير — الأوزان لم تتدرب أو السجلات وهمية ثابتة.',
      });
    } else {
      // Check second differences for suspicious constant linear line fabrication
      const diffs: number[] = [];
      for (let i = 1; i < trainLosses.length; i++) {
        diffs.push(trainLosses[i] - trainLosses[i - 1]);
      }
      const secondDiffs: number[] = [];
      for (let i = 1; i < diffs.length; i++) {
        secondDiffs.push(Math.abs(diffs[i] - diffs[i - 1]));
      }
      const maxD2 = secondDiffs.length > 0 ? Math.max(...secondDiffs) : 1;
      if (trainLosses.length >= 6 && maxD2 < 1e-4) {
        checks.push({
          id: 'synthetic_linear_curve',
          category: 'forensics',
          title: 'Anti-Synthetic Loss Trajectory Forensics',
          titleAr: 'كشف التلاعب بالمنحنى الخطي المصطنع',
          status: 'fail',
          detail: 'Suspicious perfectly constant linear step delta (max Δ²loss < 1e-4). Genuine SGD/AdamW curves exhibit non-linear decay.',
          detailAr: 'اشتباه في تلاعب: الخسارة تنخفض بخط مستقيم ثابت تماماً (منحنى مصطنع وليس ناتجاً عن AdamW/SGD حقيقي).',
        });
      } else {
        checks.push({
          id: 'synthetic_linear_curve',
          category: 'forensics',
          title: 'Anti-Synthetic Loss Trajectory Forensics',
          titleAr: 'كشف التلاعب بالمنحنى الخطي المصطنع',
          status: 'pass',
          detail: 'Natural non-linear optimization curvature confirmed (passes anti-fabrication check).',
          detailAr: 'تم التأكد من أن منحنى التحسين غير خطي وطبيعي (اجتاز فحص كشف التزييف).',
        });
      }
    }
  }

  // 4. Gradient Norm & Learning Rate Schedule Health
  if (gradNorms.length > 0) {
    const zeroGrads = gradNorms.filter((g) => Math.abs(g) < 1e-9).length;
    const explodingGrads = gradNorms.filter((g) => g > 50 || !Number.isFinite(g)).length;
    if (zeroGrads === gradNorms.length) {
      checks.push({
        id: 'gradient_health',
        category: 'forensics',
        title: 'Gradient Flow Integrity',
        titleAr: 'سلامة تدفق التدرجات (Gradients)',
        status: 'fail',
        detail: 'All recorded gradient norms are zero — LoRA parameters received no gradients.',
        detailAr: 'جميع قيم التدرج (grad_norm) صفرية — لم يحدث تدريب فعلي للمعاملات.',
      });
    } else if (explodingGrads > 0) {
      checks.push({
        id: 'gradient_health',
        category: 'forensics',
        title: 'Gradient Flow Integrity',
        titleAr: 'سلامة تدفق التدرجات (Gradients)',
        status: 'warn',
        detail: `Detected ${explodingGrads} step(s) with high gradient spikes (> 50). Consider tightening gradient clipping or lowering LR.`,
        detailAr: `تم رصد ${explodingGrads} خطوة بارتفاع حاد في التدرج (> 50). يُنصح بتقليل معدل التعلم.`,
      });
    } else {
      checks.push({
        id: 'gradient_health',
        category: 'forensics',
        title: 'Gradient Flow Integrity',
        titleAr: 'سلامة تدفق التدرجات (Gradients)',
        status: 'pass',
        detail: `Healthy gradient norms recorded (mean=${meanGradNorm}).`,
        detailAr: `تدفق تدرجات سليم ومستقر (المتوسط ${meanGradNorm}).`,
      });
    }
  } else if (trainLosses.length >= 3) {
    checks.push({
      id: 'gradient_health',
      category: 'forensics',
      title: 'Gradient Flow Integrity',
      titleAr: 'سلامة تدفق التدرجات (Gradients)',
      status: 'warn',
      detail: 'grad_norm telemetry missing from logs; gradient clipping stability cannot be independently verified.',
      detailAr: 'سجلات grad_norm غير مرفقة في التقرير لتأكيد استقرار التدرجات.',
    });
  }

  if (lrs.some((lr) => lr <= 0 && trainLosses.length > 1)) {
    // Allow final cosine step near 0, warn only if ALL steps have LR == 0
    if (lrs.every((lr) => lr <= 0)) {
      checks.push({
        id: 'lr_schedule',
        category: 'efficiency',
        title: 'Learning Rate Schedule',
        titleAr: 'جدول معدل التعلم (LR)',
        status: 'fail',
        detail: 'Learning rate was 0.0 across all steps — optimizer weights could not update.',
        detailAr: 'معدل التعلم كان صفراً في كل الخطوات — يستحيل تحديث الأوزان.',
      });
    }
  }

  // 5. Efficiency & Loss Reduction Evaluation
  if (lossDropPct !== null) {
    if (finalLoss !== null && initialLoss !== null && finalLoss > initialLoss * 1.15) {
      checks.push({
        id: 'loss_efficiency',
        category: 'efficiency',
        title: 'Training Loss Convergence',
        titleAr: 'كفاءة تقارب وانخفاض الخسارة',
        status: 'fail',
        detail: `Loss diverged upward by ${Math.abs(lossDropPct).toFixed(1)}% (${initialLoss.toFixed(4)} -> ${finalLoss.toFixed(4)}).`,
        detailAr: `ارتفعت الخسارة وتشتت التدريب (${initialLoss.toFixed(4)} -> ${finalLoss.toFixed(4)}).`,
      });
    } else if (lossDropPct < 10) {
      checks.push({
        id: 'loss_efficiency',
        category: 'efficiency',
        title: 'Training Loss Convergence',
        titleAr: 'كفاءة تقارب وانخفاض الخسارة',
        status: 'warn',
        detail: `Marginal loss reduction of ${lossDropPct.toFixed(1)}% (${initialLoss?.toFixed(4)} -> ${finalLoss?.toFixed(4)}). Training may need more epochs or higher LR.`,
        detailAr: `انخفاض ضعيف في الخسارة بنسبة ${lossDropPct.toFixed(1)}% فقط — التدريب غير كافٍ.`,
      });
    } else {
      checks.push({
        id: 'loss_efficiency',
        category: 'efficiency',
        title: 'Training Loss Convergence',
        titleAr: 'كفاءة تقارب وانخفاض الخسارة',
        status: 'pass',
        detail: `Strong convergence: loss dropped ${lossDropPct.toFixed(1)}% (${initialLoss?.toFixed(4)} -> ${finalLoss?.toFixed(4)}).`,
        detailAr: `تقارب ممتاز: انخفضت الخسارة بنسبة ${lossDropPct.toFixed(1)}% (${initialLoss?.toFixed(4)} -> ${finalLoss?.toFixed(4)}).`,
      });
    }
  }

  // 6. Generalization & Validation Leakage Check
  if (valLosses.length > 0 && trainLosses.length > 0) {
    const minLen = Math.min(valLosses.length, trainLosses.length);
    const exactCopies = valLosses.filter((v, idx) => idx < minLen && Math.abs(v - trainLosses[idx]) < 1e-6).length;
    if (minLen >= 3 && exactCopies === minLen) {
      checks.push({
        id: 'generalization_check',
        category: 'generalization',
        title: 'Validation Leakage & Overfitting Check',
        titleAr: 'فحص تسرب بيانات التحقق والإفراط في التخصيص',
        status: 'fail',
        detail: 'Validation loss is bit-identical to train loss across steps — suspected copied/leaked eval split.',
        detailAr: 'خسارة التحقق مطابقة حرفياً لخسارة التدريب — اشتباه بنسخ أو تسرب بيانات التحقق.',
      });
    } else if (finalValLoss !== null && finalLoss !== null && finalLoss > 0 && finalValLoss > finalLoss * 1.65) {
      checks.push({
        id: 'generalization_check',
        category: 'generalization',
        title: 'Validation Leakage & Overfitting Check',
        titleAr: 'فحص تسرب بيانات التحقق والإفراط في التخصيص',
        status: 'warn',
        detail: `Validation loss (${finalValLoss.toFixed(4)}) exceeds train loss (${finalLoss.toFixed(4)}) by >65% — risk of overfitting.`,
        detailAr: `خسارة التحقق (${finalValLoss.toFixed(4)}) أعلى بكثير من خسارة التدريب — خطر الإفراط في الحفظ (Overfitting).`,
      });
    } else {
      checks.push({
        id: 'generalization_check',
        category: 'generalization',
        title: 'Validation Leakage & Overfitting Check',
        titleAr: 'فحص تسرب بيانات التحقق والإفراط في التخصيص',
        status: 'pass',
        detail: `Validation loss (${finalValLoss?.toFixed(4)}) tracks train loss cleanly without leakage or severe overfitting.`,
        detailAr: `خسارة التحقق (${finalValLoss?.toFixed(4)}) متوازنة وتؤكد تعميماً سليماً دون تسرب.`,
      });
    }
  }

  // 7. Artifact Manifest, Adapter Config, and Real Binary File Inspection
  let hasManifest = false;
  let hasAdapterConfig = false;
  let binaryVerified = false;
  let binaryFormat: string | null = null;
  let verifiedFilesCount = 0;
  let totalBytes = 0;
  const artifactShaList: string[] = [];

  if (input.artifactManifestJson && input.artifactManifestJson.trim()) {
    try {
      const m = JSON.parse(input.artifactManifestJson) as Record<string, unknown>;
      hasManifest = true;
      const filesObj =
        m.artifact_files && typeof m.artifact_files === 'object'
          ? (m.artifact_files as Record<string, { size_bytes?: number; sha256?: string }>)
          : {};
      const entries = Object.entries(filesObj);
      verifiedFilesCount = entries.length;
      let badChecksum = false;
      let emptyFile = false;
      for (const [, info] of entries) {
        const sz = Number(info?.size_bytes || 0);
        totalBytes += sz;
        if (sz <= 0) emptyFile = true;
        if (info?.sha256) {
          if (!/^[a-fA-F0-9]{64}$/.test(info.sha256)) badChecksum = true;
          else artifactShaList.push(info.sha256.toLowerCase());
        }
      }
      if (entries.length === 0 || totalBytes <= 0 || emptyFile) {
        checks.push({
          id: 'artifact_manifest',
          category: 'integrity',
          title: 'Trained Artifact Manifest & Sizes',
          titleAr: 'سلامة ملفات الأوزان وأحجامها',
          status: 'fail',
          detail: 'Manifest declares 0 artifact files or zero-byte trained weights (empty deliverable).',
          detailAr: 'ملف الأوزان فارغ أو بحجم 0 بايت — لم يتم تسليم نموذج مدرّب فعلي.',
        });
      } else if (badChecksum) {
        checks.push({
          id: 'artifact_manifest',
          category: 'integrity',
          title: 'Trained Artifact Manifest & Sizes',
          titleAr: 'سلامة ملفات الأوزان وأحجامها',
          status: 'fail',
          detail: 'Manifest contains invalid/malformed SHA-256 checksum string.',
          detailAr: 'بصمة SHA-256 داخل سجل الأوزان تالفة أو مزيفة.',
        });
      } else {
        checks.push({
          id: 'artifact_manifest',
          category: 'integrity',
          title: 'Trained Artifact Manifest & Sizes',
          titleAr: 'سلامة ملفات الأوزان وأحجامها',
          status: 'pass',
          detail: `Verified ${entries.length} artifact file(s) totaling ${(totalBytes / 1024).toFixed(1)} KB with valid metadata.`,
          detailAr: `تم التحقق من وجود ${entries.length} ملف أوزان بحجم إجمالي ${(totalBytes / 1024).toFixed(1)} كيلوبايت.`,
        });
      }
    } catch {
      checks.push({
        id: 'artifact_manifest',
        category: 'integrity',
        title: 'Trained Artifact Manifest & Sizes',
        titleAr: 'سلامة ملفات الأوزان وأحجامها',
        status: 'fail',
        detail: 'artifact_manifest.json is invalid JSON.',
        detailAr: 'ملف artifact_manifest.json غير صالح.',
      });
    }
  }

  if (input.adapterConfigJson && input.adapterConfigJson.trim()) {
    try {
      const cfg = JSON.parse(input.adapterConfigJson) as Record<string, unknown>;
      hasAdapterConfig = true;
      const rVal = Number(cfg.r || 0);
      const peftType = String(cfg.peft_type || 'LORA');
      if (rVal <= 0) {
        checks.push({
          id: 'adapter_config',
          category: 'integrity',
          title: 'PEFT / LoRA Config Verification',
          titleAr: 'التحقق من إعدادات LoRA',
          status: 'fail',
          detail: 'adapter_config.json specifies invalid LoRA rank r <= 0.',
          detailAr: 'رتبة LoRA غير صالحة (<= 0).',
        });
      } else if (input.expectedLoraRank && rVal !== input.expectedLoraRank) {
        checks.push({
          id: 'adapter_config',
          category: 'integrity',
          title: 'PEFT / LoRA Config Verification',
          titleAr: 'التحقق من إعدادات LoRA',
          status: 'warn',
          detail: `Requested LoRA rank r=${input.expectedLoraRank}, delivered adapter_config specifies r=${rVal}.`,
          detailAr: `الرتبة المطلوبة كانت ${input.expectedLoraRank} بينما الملف المسلّم يحمل رتبة ${rVal}.`,
        });
      } else {
        checks.push({
          id: 'adapter_config',
          category: 'integrity',
          title: 'PEFT / LoRA Config Verification',
          titleAr: 'التحقق من إعدادات LoRA',
          status: 'pass',
          detail: `Verified ${peftType} adapter config (rank=${rVal}, alpha=${cfg.lora_alpha ?? rVal * 2}).`,
          detailAr: `تطابق كامل لإعدادات ${peftType} (رتبة ${rVal}).`,
        });
      }
    } catch {
      checks.push({
        id: 'adapter_config',
        category: 'integrity',
        title: 'PEFT / LoRA Config Verification',
        titleAr: 'التحقق من إعدادات LoRA',
        status: 'fail',
        detail: 'adapter_config.json is invalid JSON.',
        detailAr: 'ملف adapter_config.json تالف.',
      });
    }
  }

  // Binary inspection (.k3l or .safetensors from Buffer or local file)
  let binBuf: Buffer | null = input.artifactBuffer || null;
  let ext = '';
  if (!binBuf && input.artifactFilePath) {
    const resolved = path.resolve(input.artifactFilePath);
    if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
      binBuf = fs.readFileSync(resolved);
      ext = path.extname(resolved).toLowerCase();
      totalBytes = Math.max(totalBytes, binBuf.length);
    }
  }
  if (binBuf) {
    const digest = crypto.createHash('sha256').update(binBuf).digest('hex');
    artifactShaList.push(digest);
    const isK3l = ext === '.k3l' || (binBuf.length >= 4 && binBuf.readUInt32LE(0) === K3L_MAGIC);
    if (isK3l) {
      binaryFormat = 'k3l';
      const k3 = inspectK3lBinary(binBuf);
      binaryVerified = k3.valid;
      checks.push({
        id: 'binary_weights',
        category: 'integrity',
        title: 'Binary LoRA Tensor Integrity (.k3l)',
        titleAr: 'فحص مصفوفات الأوزان الثنائية (.k3l)',
        status: k3.valid ? 'pass' : 'fail',
        detail: k3.reason,
        detailAr: k3.reasonAr,
      });
    } else {
      binaryFormat = 'safetensors';
      const st = inspectSafetensorsBinary(binBuf);
      binaryVerified = st.valid;
      checks.push({
        id: 'binary_weights',
        category: 'integrity',
        title: 'Binary LoRA Tensor Integrity (safetensors)',
        titleAr: 'فحص مصفوفات الأوزان الثنائية (safetensors)',
        status: st.valid ? 'pass' : 'fail',
        detail: st.reason,
        detailAr: st.reasonAr,
      });
    }
  }

  // Compute Efficiency & Fraud Risk Scores
  const failCount = checks.filter((c) => c.status === 'fail').length;
  const warnCount = checks.filter((c) => c.status === 'warn').length;

  let efficiencyScore = 100;
  efficiencyScore -= failCount * 35;
  efficiencyScore -= warnCount * 12;
  if (lossDropPct !== null && lossDropPct >= 50) efficiencyScore += 5;
  else if (lossDropPct !== null && lossDropPct < 15) efficiencyScore -= 15;
  efficiencyScore = Math.max(0, Math.min(100, Math.round(efficiencyScore)));

  let fraudRiskScore = failCount * 34 + warnCount * 10;
  if (input.provenance === 'Reference Example') fraudRiskScore = Math.max(fraudRiskScore, 75);
  if (trainLosses.length === 0) fraudRiskScore = Math.max(fraudRiskScore, 80);
  fraudRiskScore = Math.max(0, Math.min(100, Math.round(fraudRiskScore)));

  const efficiencyGrade: TrainingAuditReport['efficiencyGrade'] =
    efficiencyScore >= 90
      ? 'A'
      : efficiencyScore >= 75
        ? 'B'
        : efficiencyScore >= 60
          ? 'C'
          : efficiencyScore >= 40
            ? 'D'
            : 'F';

  const fraudRiskLevel: TrainingAuditReport['fraudRiskLevel'] =
    fraudRiskScore >= 50 ? 'CRITICAL' : fraudRiskScore >= 20 ? 'MEDIUM' : 'LOW';

  const verdict: AuditVerdict =
    failCount > 0 || fraudRiskScore >= 50
      ? 'REJECTED_SUSPICIOUS_OR_FAKE'
      : warnCount > 0 || efficiencyScore < 75
        ? 'WARNING_LOW_EFFICIENCY'
        : 'VERIFIED_AUTHENTIC';

  const metricsDigestSha256 = crypto
    .createHash('sha256')
    .update(JSON.stringify(metrics))
    .digest('hex');

  const auditId = `audcert-${crypto.randomBytes(5).toString('hex')}`;
  const sealPayload = JSON.stringify({
    auditId,
    auditedAt,
    jobId: input.jobId || null,
    verdict,
    efficiencyScore,
    fraudRiskScore,
    metricsDigestSha256,
    artifactShaList,
    checkStatuses: checks.map((c) => `${c.id}:${c.status}`),
  });
  const auditSealSha256 = crypto.createHash('sha256').update(sealPayload).digest('hex');

  const summary =
    verdict === 'VERIFIED_AUTHENTIC'
      ? `Training integrity & efficiency verified (Score ${efficiencyScore}/100, Grade ${efficiencyGrade}). No deception or synthetic logs detected.`
      : verdict === 'WARNING_LOW_EFFICIENCY'
        ? `Training appears real but flagged efficiency/telemetry warnings (Score ${efficiencyScore}/100, ${warnCount} warning(s)).`
        : `Training REJECTED (${failCount} integrity/forensic failure(s)). Do not accept deliverable until issues are resolved.`;

  const summaryAr =
    verdict === 'VERIFIED_AUTHENTIC'
      ? `تم التحقق بنجاح: التدريب حقيقي وسليم وعالي الكفاءة (${efficiencyScore}/100 · درجة ${efficiencyGrade}) ولا توجد مؤشرات تلاعب.`
      : verdict === 'WARNING_LOW_EFFICIENCY'
        ? `التدريب حقيقي ولكن توجد ملاحظات على الكفاءة أو السجلات (${efficiencyScore}/100 · ${warnCount} تنبيه).`
        : `مرفوض — تم رصد ${failCount} خلل أو شبهة تلاعب في التدريب أو الأوزان. لا تعتمد المخرجات قبل الإصلاح.`;

  return {
    auditId,
    auditedAt,
    verdict,
    efficiencyScore,
    efficiencyGrade,
    fraudRiskScore,
    fraudRiskLevel,
    summary,
    summaryAr,
    metricsSummary: {
      pointsCount: metrics.length,
      stepsCovered: metrics.length > 0 ? metrics[metrics.length - 1].step : 0,
      initialLoss,
      finalLoss,
      lossDropPct,
      meanGradNorm,
      finalValLoss,
    },
    artifactSummary: {
      hasManifest,
      hasAdapterConfig,
      binaryVerified,
      binaryFormat,
      verifiedFilesCount,
      totalBytes,
    },
    checks,
    auditSealSha256,
    metricsDigestSha256,
  };
}

export function auditExistingJob(
  job: TrainingJob,
  extras?: {
    hasImportedCheckpoint?: boolean;
    artifactManifestJson?: string;
    adapterConfigJson?: string;
    artifactFilePath?: string;
  }
): TrainingAuditReport {
  return auditTrainingRun({
    jobId: job.id,
    jobName: job.name,
    baseModelId: job.config.baseModelId,
    provenance: job.provenance,
    expectedSteps: job.totalSteps,
    expectedLoraRank: job.config.loraRank,
    metrics: job.metrics,
    artifactManifestJson: extras?.artifactManifestJson,
    adapterConfigJson: extras?.adapterConfigJson,
    artifactFilePath: extras?.artifactFilePath,
  });
}

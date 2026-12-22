import type { TrainingConfig, UnslothMethod } from '../src/types.ts';

export interface MemoryBreakdown {
  paramsBillion: number;
  modelMemoryGb: number;
  adapterMemoryGb: number;
  optimizerMemoryGb: number;
  activationMemoryGb: number;
  overheadGb: number;
  totalVramGb: number;
  fitsT4_16gb: boolean;
  fits24gb: boolean;
  fits48gb: boolean;
  fits80gb: boolean;
  warnings: string[];
  disclaimer: string;
}

export interface OptimizerProfile {
  id: 'memory-efficient' | 'balanced' | 'performance';
  label: string;
  summary: string;
  recommendedConfig: Partial<TrainingConfig>;
  estimate: MemoryBreakdown;
}

export function inferParamsBillion(modelId: string, fallback = 7): number {
  const m = modelId.match(/(\d+(?:\.\d+)?)\s*[bB](?!it)/);
  if (m) return Math.max(0.5, parseFloat(m[1]));
  return fallback;
}

export function estimateGpuMemory(
  input: {
    baseModelId?: string;
    paramsBillion?: number;
    method: UnslothMethod;
    precision: TrainingConfig['precision'];
    maxSeqLength: number;
    batchSize: number;
    gradientAccumulation?: number;
    loraRank: number;
    optimizer: string;
    gradientCheckpointing: TrainingConfig['gradientCheckpointing'];
  }
): MemoryBreakdown {
  const p = input.paramsBillion ?? inferParamsBillion(input.baseModelId || '7B');
  const is4bit = input.precision === '4bit-nf4' || input.method === 'QLoRA';
  const is8bit = input.precision === '8bit';
  const isFull = input.method === 'Full Fine-Tuning';

  // Model weights memory (GB)
  const bytesPerParam = is4bit ? 0.56 : is8bit ? 1.05 : 2.0;
  const modelMemoryGb = Number((p * bytesPerParam).toFixed(2));

  // Trainable adapter / gradient parameters memory (GB)
  const rankFactor = input.loraRank / 16;
  const adapterMemoryGb = isFull
    ? Number((p * 4.0).toFixed(2)) // full grads + fp32 master
    : Number((p * 0.045 * rankFactor + 0.15).toFixed(2));

  // Optimizer states memory (GB)
  const optBytes = input.optimizer.includes('8bit') ? 2 : 8;
  const optimizerMemoryGb = isFull
    ? Number((p * optBytes).toFixed(2))
    : Number((adapterMemoryGb * (optBytes === 2 ? 0.65 : 1.9)).toFixed(2));

  // Activation memory (GB), heavily reduced with Unsloth gradient checkpointing
  const seqFactor = input.maxSeqLength / 2048;
  const batchFactor = Math.max(1, input.batchSize) / 2;
  const ckptMult =
    input.gradientCheckpointing === 'unsloth'
      ? 0.42
      : input.gradientCheckpointing === 'true'
        ? 0.6
        : 2.1;
  const activationMemoryGb = Number((p * 0.36 * seqFactor * batchFactor * ckptMult).toFixed(2));

  // CUDA / Triton / KV overhead
  const overheadGb = Number((1.1 + (seqFactor > 1.5 ? 0.45 : 0)).toFixed(2));

  const totalVramGb = Number(
    (modelMemoryGb + adapterMemoryGb + optimizerMemoryGb + activationMemoryGb + overheadGb).toFixed(2)
  );

  const warnings: string[] = [];
  if (totalVramGb > 14.8) {
    warnings.push(
      `Estimated ${totalVramGb} GB may OOM on a free Google Colab T4 (16 GB). Reduce sequence length, lower batch size to 1, or enable Unsloth gradient checkpointing.`
    );
  }
  if (isFull && p >= 7 && totalVramGb > 48) {
    warnings.push(
      'Full Fine-Tuning on 7B+ models requires high-VRAM GPUs (80 GB+). Consider QLoRA for free-tier sessions.'
    );
  }
  if (input.gradientCheckpointing === 'false' && input.maxSeqLength >= 2048) {
    warnings.push(
      'Gradient checkpointing is disabled; activation memory grows sharply with sequence length.'
    );
  }

  return {
    paramsBillion: p,
    modelMemoryGb,
    adapterMemoryGb,
    optimizerMemoryGb,
    activationMemoryGb,
    overheadGb,
    totalVramGb,
    fitsT4_16gb: totalVramGb <= 15.0,
    fits24gb: totalVramGb <= 22.5,
    fits48gb: totalVramGb <= 45.0,
    fits80gb: totalVramGb <= 76.0,
    warnings,
    disclaimer:
      'Estimates model typical Unsloth/PyTorch allocations and are not guaranteed runtime outcomes. Actual peak VRAM depends on dataset token distribution and CUDA allocator fragmentation.',
  };
}

export function buildOptimizerProfiles(
  baseConfig: Pick<TrainingConfig, 'baseModelId' | 'method'>,
  targetVramGb = 16
): OptimizerProfile[] {
  const p = inferParamsBillion(baseConfig.baseModelId);

  const memEff: Partial<TrainingConfig> = {
    method: baseConfig.method === 'Full Fine-Tuning' ? 'QLoRA' : baseConfig.method,
    precision: '4bit-nf4',
    batchSize: 1,
    gradientAccumulation: 8,
    maxSeqLength: 1024,
    loraRank: 8,
    loraAlpha: 16,
    learningRate: 0.0002,
    optimizer: 'adamw_8bit',
    gradientCheckpointing: 'unsloth',
    checkpointSteps: 50,
  };

  const balanced: Partial<TrainingConfig> = {
    method: baseConfig.method === 'Full Fine-Tuning' && targetVramGb < 48 ? 'QLoRA' : baseConfig.method,
    precision: targetVramGb >= 40 && baseConfig.method === 'LoRA' ? 'bf16' : '4bit-nf4',
    batchSize: targetVramGb >= 24 ? 4 : 2,
    gradientAccumulation: targetVramGb >= 24 ? 2 : 4,
    maxSeqLength: 2048,
    loraRank: 16,
    loraAlpha: 16,
    learningRate: baseConfig.method === 'GRPO' || baseConfig.method === 'DPO' ? 0.00005 : 0.0002,
    optimizer: 'adamw_8bit',
    gradientCheckpointing: 'unsloth',
    checkpointSteps: 40,
  };

  const perf: Partial<TrainingConfig> = {
    method: baseConfig.method,
    precision: targetVramGb >= 24 ? 'bf16' : '4bit-nf4',
    batchSize: targetVramGb >= 40 ? 8 : targetVramGb >= 24 ? 4 : 2,
    gradientAccumulation: 2,
    maxSeqLength: targetVramGb >= 24 ? 4096 : 2048,
    loraRank: 32,
    loraAlpha: 64,
    learningRate: baseConfig.method === 'GRPO' || baseConfig.method === 'DPO' ? 0.00004 : 0.00015,
    optimizer: targetVramGb >= 40 ? 'adamw_torch' : 'paged_adamw_8bit',
    gradientCheckpointing: targetVramGb >= 48 ? 'false' : 'unsloth',
    checkpointSteps: 25,
  };

  return [
    {
      id: 'memory-efficient',
      label: 'Memory Efficient',
      summary: 'Safest footprint for free Colab T4 (16 GB) and long-running sessions with zero OOM risk.',
      recommendedConfig: memEff,
      estimate: estimateGpuMemory({
        baseModelId: baseConfig.baseModelId,
        paramsBillion: p,
        method: memEff.method!,
        precision: memEff.precision!,
        maxSeqLength: memEff.maxSeqLength!,
        batchSize: memEff.batchSize!,
        loraRank: memEff.loraRank!,
        optimizer: memEff.optimizer!,
        gradientCheckpointing: memEff.gradientCheckpointing!,
      }),
    },
    {
      id: 'balanced',
      label: 'Balanced',
      summary: 'Recommended Unsloth default balancing convergence quality, speed, and VRAM headroom.',
      recommendedConfig: balanced,
      estimate: estimateGpuMemory({
        baseModelId: baseConfig.baseModelId,
        paramsBillion: p,
        method: balanced.method!,
        precision: balanced.precision!,
        maxSeqLength: balanced.maxSeqLength!,
        batchSize: balanced.batchSize!,
        loraRank: balanced.loraRank!,
        optimizer: balanced.optimizer!,
        gradientCheckpointing: balanced.gradientCheckpointing!,
      }),
    },
    {
      id: 'performance',
      label: 'Performance Optimized',
      summary: 'Higher LoRA rank, wider sequence context, and faster throughput for 24–80 GB GPUs.',
      recommendedConfig: perf,
      estimate: estimateGpuMemory({
        baseModelId: baseConfig.baseModelId,
        paramsBillion: p,
        method: perf.method!,
        precision: perf.precision!,
        maxSeqLength: perf.maxSeqLength!,
        batchSize: perf.batchSize!,
        loraRank: perf.loraRank!,
        optimizer: perf.optimizer!,
        gradientCheckpointing: perf.gradientCheckpointing!,
      }),
    },
  ];
}

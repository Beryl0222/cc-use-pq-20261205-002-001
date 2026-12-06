import { LabError } from '../contracts/check.js';
import type { Experiment, Stage } from '../contracts/experiment.js';
import { responseKey, type Local, type Propagation } from '../kernels/transfer.js';
import { planFft, type FftSchedule } from './schedule.js';

export type Group =
  | { kind: 'spectral'; items: Propagation[]; checkpoint: string | null; key: string }
  | { kind: 'spatial'; items: Local[]; checkpoint: string | null };

export interface Plan {
  groups: Group[];
  fieldBytes: number;
  fftBytes: number;
  fft: FftSchedule | null;
  resident: string[];
  tableBytes: number;
  peakBytes: number;
  limit: number;
  transformsPerFrame: number;
  unfusedTransformsPerFrame: number;
  visitsPerFrame: number;
}

function seal(items: Stage[], checkpoints: ReadonlySet<string>): Group {
  const last = items.at(-1)!;
  const checkpoint = checkpoints.has(last.id) ? last.id : null;
  if (last.kind === 'propagate') {
    const stages = items as Propagation[];
    return { kind: 'spectral', items: stages, checkpoint, key: responseKey(stages) };
  }
  return { kind: 'spatial', items: items as Local[], checkpoint };
}

function groups(spec: Experiment): Group[] {
  const result: Group[] = [];
  const checkpoints = new Set(spec.focus);
  let pending: Stage[] = [];
  for (const stage of spec.stages) {
    const last = pending.at(-1);
    if (last && ((!spec.settings.fuse)
      || (last.kind === 'propagate') !== (stage.kind === 'propagate')
      || checkpoints.has(last.id))) {
      result.push(seal(pending, checkpoints));
      pending = [];
    }
    pending.push(stage);
  }
  if (pending.length) {
    result.push(seal(pending, checkpoints));
  }
  return result;
}

interface Candidate {
  key: string;
  uses: number;
  weight: number;
  first: number;
}

function usefulTables(schedule: Group[], frames: number, capacity: number): string[] {
  const candidates = new Map<string, Candidate>();
  for (const [index, group] of schedule.entries()) {
    if (group.kind !== 'spectral') {
      continue;
    }
    const existing = candidates.get(group.key);
    if (existing) {
      existing.uses += frames;
    } else {
      candidates.set(group.key, { key: group.key, uses: frames, weight: group.items.length, first: index });
    }
  }
  const saving = (value: Candidate): number => (value.uses - 1) * value.weight;
  return [...candidates.values()]
    .filter(value => saving(value) > 0)
    .sort((a, b) => saving(b) - saving(a) || a.first - b.first)
    .slice(0, capacity)
    .map(value => value.key);
}

export function compile(spec: Experiment): Plan {
  const schedule = groups(spec);
  const fieldBytes = spec.grid.width * spec.grid.height * 2 * (spec.settings.precision === 'float32' ? 4 : 8);
  const transforms = schedule.filter(group => group.kind === 'spectral').length;
  const limit = spec.settings.memoryBytes;
  let fft: FftSchedule | null = null;
  let transformBytes = 0;
  if (transforms) {
    try {
      fft = planFft(spec.grid, spec.settings.precision, limit - fieldBytes);
    } catch (error) {
      if (error instanceof RangeError) {
        throw new LabError('budget', '候选算子需要至少 ' + fieldBytes + ' 个场缓冲字节加上 FFT 缓冲，预算仅 ' + limit + '：' + error.message);
      }
      throw error;
    }
    transformBytes = fft.fftBytes;
  }
  const base = fieldBytes + transformBytes;
  if (limit < base) {
    throw new LabError('budget', '候选算子需要至少 ' + base + ' 个缓冲字节，预算仅 ' + limit);
  }
  const resident = usefulTables(schedule, spec.frames.length, Math.floor((limit - base) / fieldBytes));
  return {
    groups: schedule,
    fieldBytes,
    fftBytes: transformBytes,
    fft,
    resident,
    tableBytes: resident.length * fieldBytes,
    peakBytes: base + resident.length * fieldBytes,
    limit,
    transformsPerFrame: 2 * transforms,
    unfusedTransformsPerFrame: 2 * spec.stages.filter(stage => stage.kind === 'propagate').length,
    visitsPerFrame: (schedule.length + 2 * transforms) * spec.grid.width * spec.grid.height,
  };
}

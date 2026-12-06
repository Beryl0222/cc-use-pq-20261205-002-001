import type { Precision, Shape } from '../contracts/experiment.js';
import { fftBytes, isPowerOfTwo, type AxisMethod } from '../kernels/fft.js';

export type FftStrategy = 'fast' | 'compact';

export interface AxisSchedule {
  length: number;
  powerOfTwo: boolean;
  fast: AxisMethod;
  compact: AxisMethod;
  selected: AxisMethod;
}

export interface FftSchedule {
  row: AxisSchedule;
  column: AxisSchedule;
  strategy: FftStrategy;
  fastBytes: number;
  compactBytes: number;
  fftBytes: number;
  transformNote: string;
}

function preferred(length: number): AxisMethod {
  return isPowerOfTwo(length) ? 'radix2' : 'bluestein';
}

function fallback(length: number): AxisMethod {
  // 二次幂轴继续用基二；非二次幂轴退到不放大网格的直接 DFT。
  return isPowerOfTwo(length) ? 'radix2' : 'direct';
}

function axis(length: number, selected: AxisMethod): AxisSchedule {
  return {
    length,
    powerOfTwo: isPowerOfTwo(length),
    fast: preferred(length),
    compact: fallback(length),
    selected,
  };
}

function methodsOf(row: AxisMethod, column: AxisMethod) {
  return { row, column };
}

/**
 * 启动前确定每轴的真实执行方式。快速路径允许 Bluestein 使用内部
 * 额外格点（真实缓冲计入预算）；紧凑路径只保留原网格、接受较慢的
 * 直接 DFT。任何情况下都不改写网格尺寸或误差阈值。
 */
export function planFft(
  shape: Shape,
  precision: Precision,
  availableBytes: number,
): FftSchedule {
  const fast = methodsOf(preferred(shape.width), preferred(shape.height));
  const compact = methodsOf(fallback(shape.width), fallback(shape.height));
  const fastBytes = fftBytes(shape, precision, fast);
  const compactBytes = fftBytes(shape, precision, compact);
  if (availableBytes < compactBytes) {
    const demand = compactBytes - availableBytes;
    throw new RangeError('紧凑执行仍需至少 ' + compactBytes + ' 字节 FFT 缓冲，缺口 ' + demand);
  }
  const strategy: FftStrategy = availableBytes >= fastBytes ? 'fast' : 'compact';
  const chosen = strategy === 'fast' ? fast : compact;
  const note = strategy === 'fast'
    ? '预算覆盖快速路径缓冲，按原网格频点执行'
    : '预算不足以容纳快速路径的额外缓冲，改用原网格直接 DFT，执行较慢且不改网格、不放宽误差';
  return {
    row: axis(shape.width, chosen.row),
    column: axis(shape.height, chosen.column),
    strategy,
    fastBytes,
    compactBytes,
    fftBytes: strategy === 'fast' ? fastBytes : compactBytes,
    transformNote: note,
  };
}

/** 单轴一维变换的等效复数乘加运算量，用于 inspect/cost 的理论统计。 */
export function axisOperations(method: AxisMethod, length: number): number {
  switch (method) {
    case 'radix2':
      return length * Math.log2(length);
    case 'direct':
      return length * length;
    case 'bluestein': {
      const m = 1 << Math.ceil(Math.log2(2 * length - 1));
      // 两次长度 M 的基二变换，加上预卷积、相乘和前后乘啁啾的线性项。
      return 2 * m * Math.log2(m) + 6 * length;
    }
  }
}

/** 一整组二维正/逆变换对（行变换 + 列变换）的运算量。 */
export function transformOperations(schedule: FftSchedule, shape: Shape): number {
  return shape.height * axisOperations(schedule.row.selected, shape.width)
    + shape.width * axisOperations(schedule.column.selected, shape.height);
}

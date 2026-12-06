import { LabError } from '../contracts/check.js';
import type { Precision, Shape } from '../contracts/experiment.js';
import { typed, type Numeric } from '../grid/field.js';

export type AxisMethod = 'radix2' | 'bluestein' | 'direct';
export type PlanPurpose = 'dft' | 'convolution';

function bytesPerElement(precision: Precision): number {
  return precision === 'float32' ? 4 : 8;
}

export function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n >= 2 && (n & (n - 1)) === 0;
}

export function nextPowerOfTwo(n: number): number {
  let m = 1;
  while (m < n) {
    m *= 2;
  }
  return m;
}

export interface AxisTransform {
  readonly length: number;
  readonly method: AxisMethod;
  readonly bytes: number;
  transform(re: Numeric, im: Numeric, start: number, inverse: boolean): void;
}

/**
 * 原地基二蝶形计划。外层 DFT 轴最长 128；Bluestein 内部卷积长度
 * 最长 255，因此这里允许到 256。
 */
export class Radix2Plan implements AxisTransform {
  readonly method = 'radix2' as const;
  readonly reversed: Uint16Array;
  readonly cos: Float64Array;
  readonly sin: Float64Array;

  constructor(readonly length: number) {
    if (!isPowerOfTwo(length) || length > 256) {
      throw new LabError('radix', '基二 FFT 长度必须为不超过 256 的二次幂');
    }
    const bits = Math.log2(length);
    this.reversed = new Uint16Array(length);
    this.cos = new Float64Array(length / 2);
    this.sin = new Float64Array(length / 2);
    for (let n = 0; n < length; n++) {
      let index = n;
      let output = 0;
      for (let bit = 0; bit < bits; bit++) {
        output = (output << 1) | (index & 1);
        index >>>= 1;
      }
      this.reversed[n] = output;
      if (n < length / 2) {
        const angle = -2 * Math.PI * n / length;
        this.cos[n] = Math.cos(angle);
        this.sin[n] = Math.sin(angle);
      }
    }
  }

  get bytes(): number {
    return this.reversed.byteLength + this.cos.byteLength + this.sin.byteLength;
  }

  transform(re: Numeric, im: Numeric, start: number, inverse: boolean): void {
    const n = this.length;
    for (let i = 0; i < n; i++) {
      const j = this.reversed[i]!;
      if (j > i) {
        const a = i + start;
        const b = j + start;
        [re[a], re[b]] = [re[b]!, re[a]!];
        [im[a], im[b]] = [im[b]!, im[a]!];
      }
    }
    for (let span = 2; span <= n; span *= 2) {
      const half = span / 2;
      const spacing = n / span;
      for (let base = 0; base < n; base += span) {
        for (let j = 0; j < half; j++) {
          const left = start + base + j;
          const right = left + half;
          const wr = this.cos[j * spacing]!;
          const wi = inverse ? -this.sin[j * spacing]! : this.sin[j * spacing]!;
          const rr = re[right]!;
          const ri = im[right]!;
          const tr = rr * wr - ri * wi;
          const ti = rr * wi + ri * wr;
          const lr = re[left]!;
          const li = im[left]!;
          re[left] = lr + tr;
          im[left] = li + ti;
          re[right] = lr - tr;
          im[right] = li - ti;
        }
      }
    }
    if (inverse) {
      for (let i = start; i < start + n; i++) {
        re[i] = re[i]! / n;
        im[i] = im[i]! / n;
      }
    }
  }
}

/**
 * 紧凑 O(N²) 直接 DFT。只预存旋转因子和一份工作缓冲，
 * 不放大网格，预算紧张时的慢路径。
 */
export class DirectPlan implements AxisTransform {
  readonly method = 'direct' as const;
  readonly cos: Float64Array;
  readonly sin: Float64Array;
  readonly workRe: Numeric;
  readonly workIm: Numeric;

  constructor(readonly length: number, precision: Precision) {
    if (!Number.isInteger(length) || length < 2 || length > 128) {
      throw new LabError('radix', '直接 DFT 长度须为 2 至 128 的整数');
    }
    this.cos = new Float64Array(length);
    this.sin = new Float64Array(length);
    for (let n = 0; n < length; n++) {
      const angle = 2 * Math.PI * n / length;
      this.cos[n] = Math.cos(angle);
      this.sin[n] = Math.sin(angle);
    }
    this.workRe = typed(length, precision);
    this.workIm = typed(length, precision);
  }

  get bytes(): number {
    return this.cos.byteLength + this.sin.byteLength
      + this.workRe.byteLength + this.workIm.byteLength;
  }

  transform(re: Numeric, im: Numeric, start: number, inverse: boolean): void {
    const n = this.length;
    for (let k = 0; k < n; k++) {
      let sumRe = 0;
      let sumIm = 0;
      for (let x = 0; x < n; x++) {
        const root = (k * x) % n;
        const cr = this.cos[root]!;
        const cs = this.sin[root]!;
        // 正向 DFT 用 e^{-iθ}，逆向用 e^{+iθ}。
        const ci = inverse ? cs : -cs;
        const sr = re[start + x]!;
        const si = im[start + x]!;
        sumRe += sr * cr - si * ci;
        sumIm += sr * ci + si * cr;
      }
      this.workRe[k] = sumRe;
      this.workIm[k] = sumIm;
    }
    for (let k = 0; k < n; k++) {
      re[start + k] = inverse ? this.workRe[k]! / n : this.workRe[k]!;
      im[start + k] = inverse ? this.workIm[k]! / n : this.workIm[k]!;
    }
  }
}

/**
 * Bluestein/chirp-z 快速路径：任意长度 N 的 DFT 拆成
 * 长度 M（二次幂，M ≥ 2N−1）的线性卷积。内部卷积计划与
 * 外层 DFT 计划分属不同用途命名空间，即使长度相同也不混用。
 */
export class BluesteinPlan implements AxisTransform {
  readonly method = 'bluestein' as const;
  private readonly m: number;
  private readonly chirpCos: Float64Array;
  private readonly chirpSin: Float64Array;
  private readonly kernelRe: Numeric;
  private readonly kernelIm: Numeric;
  private readonly workRe: Numeric;
  private readonly workIm: Numeric;
  private readonly convolution: Radix2Plan;

  constructor(readonly length: number, precision: Precision, registry: AxisPlanRegistry) {
    if (!Number.isInteger(length) || length < 2 || length > 128) {
      throw new LabError('radix', 'Bluestein 长度须为 2 至 128 的整数');
    }
    this.m = nextPowerOfTwo(2 * length - 1);
    this.chirpCos = new Float64Array(length);
    this.chirpSin = new Float64Array(length);
    for (let n = 0; n < length; n++) {
      const angle = Math.PI * n * n / length;
      this.chirpCos[n] = Math.cos(angle);
      this.chirpSin[n] = Math.sin(angle);
    }
    this.convolution = registry.get(this.m, 'radix2', precision, 'convolution') as Radix2Plan;
    this.kernelRe = typed(this.m, precision);
    this.kernelIm = typed(this.m, precision);
    this.workRe = typed(this.m, precision);
    this.workIm = typed(this.m, precision);
    // 正向 DFT 的卷积核 h[j] = e^{+iπj²/N}，且 h[j] = h[-j]。
    this.kernelRe[0] = this.chirpCos[0]!;
    for (let j = 1; j < length; j++) {
      this.kernelRe[j] = this.chirpCos[j]!;
      this.kernelIm[j] = this.chirpSin[j]!;
      this.kernelRe[this.m - j] = this.chirpCos[j]!;
      this.kernelIm[this.m - j] = this.chirpSin[j]!;
    }
    this.convolution.transform(this.kernelRe, this.kernelIm, 0, false);
  }

  get bytes(): number {
    return this.chirpCos.byteLength + this.chirpSin.byteLength
      + this.kernelRe.byteLength + this.kernelIm.byteLength
      + this.workRe.byteLength + this.workIm.byteLength
      + this.convolution.bytes;
  }

  private forward(re: Numeric, im: Numeric, start: number): void {
    const n = this.length;
    const m = this.m;
    for (let index = 0; index < m; index++) {
      if (index < n) {
        // u[n] = x[n] · a[n]，a[n] = e^{-iπn²/N} = (cos, -sin)。
        const xr = re[start + index]!;
        const xi = im[start + index]!;
        const cr = this.chirpCos[index]!;
        const cs = this.chirpSin[index]!;
        this.workRe[index] = xr * cr - xi * (-cs);
        this.workIm[index] = xr * (-cs) + xi * cr;
      } else {
        this.workRe[index] = 0;
        this.workIm[index] = 0;
      }
    }
    this.convolution.transform(this.workRe, this.workIm, 0, false);
    for (let index = 0; index < m; index++) {
      const ur = this.workRe[index]!;
      const ui = this.workIm[index]!;
      const kr = this.kernelRe[index]!;
      const ki = this.kernelIm[index]!;
      this.workRe[index] = ur * kr - ui * ki;
      this.workIm[index] = ur * ki + ui * kr;
    }
    this.convolution.transform(this.workRe, this.workIm, 0, true);
    for (let k = 0; k < n; k++) {
      const cr = this.chirpCos[k]!;
      const cs = this.chirpSin[k]!;
      const xr = this.workRe[k]!;
      const xi = this.workIm[k]!;
      re[start + k] = xr * cr - xi * (-cs);
      im[start + k] = xr * (-cs) + xi * cr;
    }
  }

  transform(re: Numeric, im: Numeric, start: number, inverse: boolean): void {
    if (!inverse) {
      this.forward(re, im, start);
      return;
    }
    // IDFT(x) = (1/N) conj(DFT(conj(x)))，复用同一套正向卷积核。
    for (let index = 0; index < this.length; index++) {
      im[start + index] = -im[start + index]!;
    }
    this.forward(re, im, start);
    for (let index = 0; index < this.length; index++) {
      const cell = start + index;
      re[cell] = re[cell]! / this.length;
      im[cell] = -im[cell]! / this.length;
    }
  }
}

/**
 * 计划注册表：同一命名空间内按 方法+长度+精度 复用计划；
 * 不同用途（外层 DFT、内部卷积）的计划即使长度与公式相同也严格区分。
 */
export class AxisPlanRegistry {
  private readonly stores: Record<PlanPurpose, Map<string, AxisTransform>> = {
    dft: new Map(),
    convolution: new Map(),
  };

  get(length: number, method: AxisMethod, precision: Precision, purpose: PlanPurpose): AxisTransform {
    const key = method + ':' + length + ':' + precision;
    const store = this.stores[purpose];
    let plan = store.get(key);
    if (!plan) {
      switch (method) {
        case 'radix2':
          plan = new Radix2Plan(length);
          break;
        case 'direct':
          plan = new DirectPlan(length, precision);
          break;
        case 'bluestein':
          plan = new BluesteinPlan(length, precision, this);
          break;
      }
      store.set(key, plan);
    }
    return plan;
  }
}

export function axisPlanBytes(method: AxisMethod, length: number, precision: Precision): number {
  switch (method) {
    case 'radix2':
      return 10 * length;
    case 'direct':
      return 16 * length + 2 * length * bytesPerElement(precision);
    case 'bluestein': {
      const m = nextPowerOfTwo(2 * length - 1);
      return 4 * m * bytesPerElement(precision) + 16 * length + 10 * m;
    }
  }
}

export function fftBytes(
  shape: Shape,
  precision: Precision,
  methods?: { row: AxisMethod; column: AxisMethod },
): number {
  const row = methods?.row ?? (isPowerOfTwo(shape.width) ? 'radix2' : 'bluestein');
  const column = methods?.column ?? (isPowerOfTwo(shape.height) ? 'radix2' : 'bluestein');
  const scratch = 2 * shape.height * bytesPerElement(precision);
  const shared = shape.width === shape.height && row === column;
  return axisPlanBytes(row, shape.width, precision)
    + (shared ? 0 : axisPlanBytes(column, shape.height, precision))
    + scratch;
}

export class FFT {
  readonly row: AxisTransform;
  readonly column: AxisTransform;
  readonly methods: { row: AxisMethod; column: AxisMethod };
  private readonly re: Numeric;
  private readonly im: Numeric;

  constructor(
    readonly shape: Shape,
    readonly precision: Precision,
    methods?: { row: AxisMethod; column: AxisMethod },
    private readonly registry = new AxisPlanRegistry(),
  ) {
    const rowMethod = methods?.row ?? (isPowerOfTwo(shape.width) ? 'radix2' : 'bluestein');
    const columnMethod = methods?.column ?? (isPowerOfTwo(shape.height) ? 'radix2' : 'bluestein');
    this.methods = { row: rowMethod, column: columnMethod };
    this.row = registry.get(shape.width, rowMethod, precision, 'dft');
    this.column = shape.height === shape.width && rowMethod === columnMethod
      ? this.row
      : registry.get(shape.height, columnMethod, precision, 'dft');
    this.re = typed(shape.height, precision);
    this.im = typed(shape.height, precision);
  }

  get bytes(): number {
    return this.row.bytes + (this.column === this.row ? 0 : this.column.bytes)
      + this.re.byteLength + this.im.byteLength;
  }

  transform(field: import('../grid/field.js').Field, inverse: boolean): void {
    const { width, height } = this.shape;
    if (field.width !== width || field.height !== height || field.precision !== this.precision) {
      throw new LabError('fft_shape', 'FFT 计划与场的形状或精度不相符');
    }
    for (let y = 0; y < height; y++) {
      this.row.transform(field.re, field.im, field.index(0, y), inverse);
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        const cell = field.index(x, y);
        this.re[y] = field.re[cell]!;
        this.im[y] = field.im[cell]!;
      }
      this.column.transform(this.re, this.im, 0, inverse);
      for (let y = 0; y < height; y++) {
        const cell = field.index(x, y);
        field.re[cell] = this.re[y]!;
        field.im[cell] = this.im[y]!;
      }
    }
  }
}

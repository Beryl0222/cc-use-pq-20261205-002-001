import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import test from 'node:test';
import { readExperiment } from '../dist/contracts/experiment.js';
import { Field, fill } from '../dist/grid/field.js';
import {
  AxisPlanRegistry, BluesteinPlan, DirectPlan, FFT, Radix2Plan, fftBytes, isPowerOfTwo,
} from '../dist/kernels/fft.js';
import { planFft, transformOperations, axisOperations } from '../dist/planner/schedule.js';
import { compile } from '../dist/planner/compile.js';
import { verify } from '../dist/operator/verify.js';
import { inspect } from '../dist/operator/inspect.js';
import { probeMode, wrapBin } from '../dist/operator/modes.js';
import { verifyAdjoint } from '../dist/kernels/adjoint.js';
import { isolate } from '../dist/operator/trace.js';
import { compareVariants } from '../dist/operator/variants.js';
import { energy } from '../dist/grid/readout.js';
import { close } from './support.mjs';

function load(name) {
  return readExperiment(JSON.parse(readFileSync(new URL('../fixtures/' + name, import.meta.url), 'utf8')));
}

function naiveDft(field, inverse) {
  const { width: W, height: H } = field;
  const out = Field.allocate({ width: W, height: H }, 'float64');
  const sign = inverse ? 1 : -1;
  for (let ky = 0; ky < H; ky++) {
    for (let kx = 0; kx < W; kx++) {
      let re = 0, im = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const theta = sign * 2 * Math.PI * (kx * x / W + ky * y / H);
          const cr = Math.cos(theta), ci = Math.sin(theta);
          const p = field.index(x, y);
          re += field.re[p] * cr - field.im[p] * ci;
          im += field.re[p] * ci + field.im[p] * cr;
        }
      }
      if (inverse) { re /= W * H; im /= W * H; }
      const q = out.index(kx, ky);
      out.re[q] = re; out.im[q] = im;
    }
  }
  return out;
}

test('contract accepts mixed integer dimensions and uses symmetric odd-length bin ranges', () => {
  const spec = load('mixed-45x30.json');
  assert.equal(spec.grid.width, 45);
  assert.equal(spec.grid.height, 30);
  assert.equal(isPowerOfTwo(45), false);
  const raw = JSON.parse(readFileSync(new URL('../fixtures/mixed-45x30.json', import.meta.url), 'utf8'));
  raw.frames[0].pattern = undefined;
  // 奇数长度 45 的合法极值 ±22；越界应被拒
  let bad = JSON.parse(JSON.stringify(raw));
  bad.frames = [{ id: 'x', kind: 'plane', binX: 23, binY: 0 }];
  assert.throws(() => readExperiment(bad), { code: 'number' });
  bad = JSON.parse(JSON.stringify(raw));
  bad.frames = [{ id: 'x', kind: 'plane', binX: -22, binY: -15 }];
  assert.equal(readExperiment(bad).frames[0].pattern.binX, -22);
  // 偶数长度 30 的 Nyquist 仍取负号 -15
  bad = JSON.parse(JSON.stringify(raw));
  bad.frames = [{ id: 'x', kind: 'plane', binX: 0, binY: 15 }];
  assert.throws(() => readExperiment(bad), { code: 'number' });
});

test('direct and bluestein 1-D transforms match a naive DFT for odd and composite lengths', () => {
  const registry = new AxisPlanRegistry();
  for (const n of [3, 5, 9, 15, 30, 45, 63]) {
    const re = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 1.3) + 0.2);
    const im = Float64Array.from({ length: n }, (_, i) => Math.cos(i * 0.7) - 0.1);
    const plans = [new DirectPlan(n, 'float64'), new BluesteinPlan(n, 'float64', registry)];
    for (const plan of plans) {
      const r = re.slice(), m = im.slice();
      const pristineR = re.slice(), pristineI = im.slice();
      plan.transform(r, m, 0, false);
      // 用 2 维朴素 DFT 的单行做一维参照
      const line = Field.allocate({ width: n, height: 1 }, 'float64');
      for (let i = 0; i < n; i++) { line.re[i] = re[i]; line.im[i] = im[i]; }
      const ref = naiveDft(line, false);
      let err = 0;
      for (let k = 0; k < n; k++) err = Math.max(err, Math.hypot(r[k] - ref.re[k], m[k] - ref.im[k]));
      assert.ok(err < 1e-9, `${n} ${plan.method} forward err=${err}`);
      plan.transform(r, m, 0, true);
      err = 0;
      for (let k = 0; k < n; k++) err = Math.max(err, Math.hypot(r[k] - pristineR[k], m[k] - pristineI[k]));
      assert.ok(err < 1e-9, `${n} ${plan.method} roundtrip err=${err}`);
    }
  }
});

test('plane waves land on a single original-grid integer bin for both engines', () => {
  const shape = { width: 45, height: 30 };
  const pattern = { kind: 'plane', binX: 10, binY: -7, amplitude: 1.5, phase: 0.3 };
  for (const methods of [
    { row: 'bluestein', column: 'bluestein' },
    { row: 'direct', column: 'direct' },
  ]) {
    const field = Field.allocate(shape, 'float64');
    fill(field, pattern);
    const source = field.copy();
    const fft = new FFT(shape, 'float64', methods);
    fft.transform(field, false);
    const ref = naiveDft(source, false);
    let err = 0, peak = 0, px = -1, py = -1;
    for (let y = 0; y < 30; y++) for (let x = 0; x < 45; x++) {
      const p = field.index(x, y);
      err = Math.max(err, Math.hypot(field.re[p] - ref.re[p], field.im[p] - ref.im[p]));
      const mag = field.re[p] ** 2 + field.im[p] ** 2;
      if (mag > peak) { peak = mag; px = x; py = y; }
    }
    assert.ok(err < 1e-8, `${methods.row} DFT mismatch ${err}`);
    assert.equal(px, 10);
    assert.equal(py, -7 + 30);
    fft.transform(field, true);
    close(energy(field), energy(source), 1e-9);
  }
});

test('plan registry keeps same-length dft and convolution plans as distinct objects', () => {
  const registry = new AxisPlanRegistry();
  const dft = registry.get(16, 'radix2', 'float64', 'dft');
  const convolution = registry.get(16, 'radix2', 'float64', 'convolution');
  assert.notEqual(dft, convolution);
  assert.equal(registry.get(16, 'radix2', 'float64', 'dft'), dft);
  // Bluestein 内部卷积长度与某外层 DFT 长度相同时也不混用
  const outer = registry.get(15, 'bluestein', 'float64', 'dft');
  assert.equal(outer.method, 'bluestein');
  const again = registry.get(15, 'bluestein', 'float64', 'dft');
  assert.equal(again, outer);
});

test('fftBytes accounts for real bluestein and direct buffers, including internal convolution', () => {
  const shape = { width: 45, height: 30 };
  const fast = fftBytes(shape, 'float64', { row: 'bluestein', column: 'bluestein' });
  const compact = fftBytes(shape, 'float64', { row: 'direct', column: 'direct' });
  assert.ok(fast > compact);
  const fftFast = new FFT(shape, 'float64', { row: 'bluestein', column: 'bluestein' });
  const fftCompact = new FFT(shape, 'float64', { row: 'direct', column: 'direct' });
  assert.equal(fftFast.bytes, fast);
  assert.equal(fftCompact.bytes, compact);
  // 二次幂轴仍走基二
  const mixed = new FFT({ width: 9, height: 8 }, 'float64');
  assert.equal(mixed.row.method, 'bluestein');
  assert.equal(mixed.column.method, 'radix2');
  assert.equal(mixed.bytes, fftBytes({ width: 9, height: 8 }, 'float64'));
});

test('planner chooses fast vs compact before startup and never resamples the grid', () => {
  const spec = load('mixed-45x30.json');
  const fieldBytes = 45 * 30 * 16;
  const rich = planFft(spec.grid, 'float64', 4 * 1024 * 1024 - fieldBytes);
  assert.equal(rich.strategy, 'fast');
  assert.equal(rich.row.selected, 'bluestein');
  assert.equal(rich.column.selected, 'bluestein');
  // 预算只够直接 DFT：显式降级，不改网格、不放宽误差
  const tight = planFft(spec.grid, 'float64', 26000 - fieldBytes);
  assert.equal(tight.strategy, 'compact');
  assert.equal(tight.row.selected, 'direct');
  assert.equal(tight.column.selected, 'direct');
  assert.ok(tight.compactBytes <= 26000 - fieldBytes);
  assert.ok(tight.fastBytes > 26000 - fieldBytes);
  // 连紧凑路径都放不下时，启动前即拒绝
  assert.throws(() => planFft(spec.grid, 'float64', 100), RangeError);
  const raw = JSON.parse(readFileSync(new URL('../fixtures/mixed-45x30.json', import.meta.url), 'utf8'));
  raw.settings.memoryBytes = 26000;
  const plan = compile(readExperiment(raw));
  assert.equal(plan.fft.strategy, 'compact');
  assert.equal(plan.peakBytes, 24480);
  assert.equal(plan.limit, 26000);
});

test('fast and compact candidates agree with the reference DFT and with each other', () => {
  const fast = verify(load('mixed-45x30.json'));
  assert.equal(fast.passed, true);
  assert.equal(fast.plan.fft.strategy, 'fast');
  const raw = JSON.parse(readFileSync(new URL('../fixtures/mixed-45x30.json', import.meta.url), 'utf8'));
  raw.settings.memoryBytes = 26000;
  const compact = verify(readExperiment(raw));
  assert.equal(compact.passed, true);
  assert.equal(compact.plan.fft.strategy, 'compact');
  assert.equal(compact.width, 45);
  assert.equal(compact.height, 30);
  for (const [i, frame] of fast.frames.entries()) {
    close(frame.output.energy, compact.frames[i].output.energy, 1e-9);
    for (const [j, region] of frame.output.regions.entries()) {
      close(region.energy, compact.frames[i].output.regions[j].energy, 1e-9);
    }
    assert.ok(frame.error.failing === 0 && compact.frames[i].error.failing === 0);
  }
});

test('cutoff boundary keeps or removes the exact original-grid integer bin', () => {
  const spec = load('mixed-45x30.json');
  // boundary (2,1): r≈0.215 通过 0.22，被 0.18 截掉；inside (1,1): r≈0.145 全保留
  const boundary = probeMode(spec, 'boundary');
  close(boundary.measures[0].expectedEnergy, 5400);
  assert.equal(boundary.measures[1].expectedEnergy, 0);
  assert.equal(boundary.passed, true);
  const inside = probeMode(spec, 'inside');
  close(inside.measures.at(-1).expectedEnergy, 3456);
  // tilt 在奇数轴上的卷绕
  assert.equal(wrapBin(3 + 3, 9), -3);
  assert.equal(wrapBin(2, 45), 2);
  const nine = load('mixed-9x8.json');
  const kept = probeMode(nine, 'kept');
  assert.equal(kept.measures[0].expectedEnergy, 72);
  const dropped = probeMode(nine, 'dropped');
  assert.equal(dropped.measures[0].expectedEnergy, 0);
});

test('one-axis-irregular grid runs inspect, trace, adjoint and compare with declared method', () => {
  const spec = load('mixed-9x8.json');
  const view = inspect(spec);
  assert.equal(view.fft.row.selected, 'bluestein');
  assert.equal(view.fft.column.selected, 'radix2');
  assert.equal(view.retained[0].retained + view.retained[0].removed, 72);
  const trace = isolate(spec, 'pulse');
  assert.equal(trace.firstFailure, null);
  const adjoint = verifyAdjoint(spec, 'pulse', 'kept');
  assert.equal(adjoint.passed, true);
  const comparison = compareVariants(spec, [
    { id: 'fast', precision: 'float64', fuse: true, memoryBytes: 4096 },
    { id: 'small', precision: 'float64', fuse: true, memoryBytes: 1700 },
    { id: 'broke', precision: 'float64', fuse: true, memoryBytes: 1200 },
  ]);
  assert.deepEqual(comparison.order.map(row => row.verdict), ['pass', 'pass', 'memory']);
  assert.equal(comparison.order[0].fft.row.selected, 'bluestein');
  assert.equal(comparison.order[1].fft.strategy, 'compact');
  assert.equal(comparison.order[1].fft.row.selected, 'direct');
  assert.ok(comparison.pareto.includes('small'));
});

test('theoretical transform cost uses the selected per-axis method', () => {
  assert.equal(axisOperations('radix2', 8), 24);
  assert.equal(axisOperations('direct', 9), 81);
  const spec = load('mixed-9x8.json');
  const plan = compile(spec);
  const work = transformOperations(plan.fft, spec.grid);
  // 行 bluestein(9) 每行一次，列 radix2(8) 每列一次
  const expected = 8 * axisOperations('bluestein', 9) + 9 * axisOperations('radix2', 8);
  assert.equal(work, expected);
});

test('Float32 mixed grid passes the reference on the compact direct path', () => {
  const raw = JSON.parse(readFileSync(new URL('../fixtures/mixed-9x8.json', import.meta.url), 'utf8'));
  raw.settings.precision = 'float32';
  delete raw.settings.tolerances;
  // 预算只够紧凑直接 DFT（float32 场 288 + 紧凑 FFT 360）
  raw.settings.memoryBytes = 1000;
  const result = verify(readExperiment(raw));
  assert.equal(result.precision, 'float32');
  assert.equal(result.passed, true);
  assert.equal(result.plan.fft.row.selected, 'direct');
  assert.equal(result.plan.fft.column.selected, 'radix2');
});

test('Float32 bluestein reports its true accuracy instead of hiding convolution leakage', () => {
  const raw = JSON.parse(readFileSync(new URL('../fixtures/mixed-9x8.json', import.meta.url), 'utf8'));
  raw.settings.precision = 'float32';
  delete raw.settings.tolerances;
  const result = verify(readExperiment(raw));
  assert.equal(result.plan.fft.row.selected, 'bluestein');
  // 非零帧的逐点误差仍在默认容差内
  const kept = result.frames.find(frame => frame.id === 'kept');
  assert.equal(kept.error.failing, 0);
  // 被截止圆完全清零的帧暴露 ~1e-13 啁啾卷积残量，而不是被静默当成精确零
  const dropped = result.frames.find(frame => frame.id === 'dropped');
  assert.ok(dropped.output.energy < 1e-10);
});

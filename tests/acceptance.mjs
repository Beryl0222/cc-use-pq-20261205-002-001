import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { run, fixture } from './support.mjs';

const folder = mkdtempSync(join(tmpdir(), 'wave-acceptance-'));
try {
  const input = 'fixtures/bench.json';
  const plan = run(['inspect', input]);
  assert.equal(plan.plan.resident.length, 1);
  assert.equal(plan.plan.transformsPerFrame, 4);
  assert.equal(plan.plan.unfusedTransformsPerFrame, 8);
  const report = run(['verify', input]);
  assert.equal(report.passed, true);
  assert.equal(report.frames.length, 3);
  assert.equal(report.frames[0].focus[0].id, 'phase');
  assert.equal(report.counters.tableBuilds, 1);
  assert.equal(report.counters.tableHits, 6);
  const trace = run(['trace', input, 'pulse']);
  assert.equal(trace.focus.length, 6);
  assert.ok(trace.focus.some(point => point.delta < 0));
  assert.equal(trace.firstFailure, null);
  const adjoint = run(['adjoint', input, 'pulse', 'window']);
  assert.ok(adjoint.passed);
  const mode = run(['mode', input, 'tone']);
  assert.ok(mode.passed);
  const output = join(folder, 'verified');
  const receipt = run(['issue', input, output]);
  const checked = run(['replay', output, receipt.manifestSha]);
  assert.equal(checked.passed, true);
  const tight = fixture();
  tight.settings.memoryBytes = 64;
  const impossible = join(folder, 'too-tight.json');
  writeFileSync(impossible, JSON.stringify(tight));
  assert.equal(run(['verify', impossible], 2).code, 'budget');
  const recovery = join(folder, 'recovered.json');
  tight.settings.memoryBytes = plan.plan.fieldBytes + plan.plan.fftBytes;
  writeFileSync(recovery, JSON.stringify(tight));
  const retried = run(['verify', recovery]);
  assert.equal(retried.passed, true);
  assert.equal(retried.counters.tableBuilds, 0);
  assert.equal(retried.plan.peakBytes, tight.settings.memoryBytes);
  assert.ok(Math.abs(retried.frames[0].output.energy - report.frames[0].output.energy) < 1e-8);

  // 混合长宽（两轴均为奇数、质因数较少）：边界频点与原网格 DFT 对照。
  const odd = 'fixtures/mixed-45x30.json';
  const oddInspect = run(['inspect', odd]);
  assert.equal(oddInspect.shape.width, 45);
  assert.equal(oddInspect.shape.height, 30);
  assert.deepEqual(
    [oddInspect.fft.row.selected, oddInspect.fft.column.selected],
    ['bluestein', 'bluestein'],
  );
  const oddMode = run(['mode', odd, 'boundary']);
  assert.ok(Math.abs(oddMode.measures[0].expectedEnergy - 5400) < 1e-9);
  assert.equal(oddMode.measures[1].expectedEnergy, 0);
  const oddFast = run(['verify', odd]);
  assert.equal(oddFast.passed, true);
  // 紧预算只够较慢的原网格直接 DFT：启动前可见策略，网格与误差不变。
  const tightOdd = JSON.parse(readFileSync(odd, 'utf8'));
  tightOdd.settings.memoryBytes = 26000;
  const oddTightPath = join(folder, 'odd-tight.json');
  writeFileSync(oddTightPath, JSON.stringify(tightOdd));
  const oddCompact = run(['verify', oddTightPath]);
  assert.equal(oddCompact.plan.fft.strategy, 'compact');
  assert.deepEqual(
    [oddCompact.plan.fft.row.selected, oddCompact.plan.fft.column.selected],
    ['direct', 'direct'],
  );
  assert.equal(oddCompact.width, 45);
  assert.equal(oddCompact.height, 30);
  for (const [i, frame] of oddFast.frames.entries()) {
    assert.ok(Math.abs(frame.output.energy - oddCompact.frames[i].output.energy) < 1e-9);
  }
  const impossibleOdd = join(folder, 'odd-broke.json');
  tightOdd.settings.memoryBytes = 24000;
  writeFileSync(impossibleOdd, JSON.stringify(tightOdd));
  assert.equal(run(['verify', impossibleOdd], 2).code, 'budget');

  // 仅一轴不规整（9x8，8 仍为二次幂）：工作区决策与候选结果。
  const one = 'fixtures/mixed-9x8.json';
  const oneInspect = run(['inspect', one]);
  assert.equal(oneInspect.fft.row.selected, 'bluestein');
  assert.equal(oneInspect.fft.column.selected, 'radix2');
  const oneVerify = run(['verify', one]);
  assert.equal(oneVerify.passed, true);
  const variantsPath = join(folder, 'variants-9x8.json');
  writeFileSync(variantsPath, JSON.stringify([
    { id: 'fast', precision: 'float64', fuse: true, memoryBytes: 4096 },
    { id: 'small', precision: 'float64', fuse: true, memoryBytes: 1700 },
    { id: 'broke', precision: 'float64', fuse: true, memoryBytes: 1200 },
  ]));
  const comparison = run(['compare', one, variantsPath]);
  assert.deepEqual(comparison.order.map(row => row.verdict), ['pass', 'pass', 'memory']);
  assert.equal(comparison.order[0].fft.row.selected, 'bluestein');
  assert.equal(comparison.order[1].fft.row.selected, 'direct');
  assert.equal(run(['adjoint', one, 'pulse', 'kept']).passed, true);
  const issuedOdd = run(['issue', odd, join(folder, 'odd-evidence')]);
  assert.equal(run(['replay', join(folder, 'odd-evidence'), issuedOdd.manifestSha]).passed, true);

  console.log(JSON.stringify({
    experiment: plan.name,
    frames: checked.frames,
    transforms: report.counters.transforms,
    manifest: receipt.manifestSha,
    budgetRecovered: retried.passed,
    oddGrid: { strategy: oddCompact.plan.fft.strategy, methods: [oddCompact.plan.fft.row.selected, oddCompact.plan.fft.column.selected] },
    oneIrregular: comparison.preferred,
  }));
} finally {
  rmSync(folder, { recursive: true, force: true });
}

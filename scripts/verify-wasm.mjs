#!/usr/bin/env node
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';

const wasmPath = process.argv[2] || 'econ_core.wasm';
const bytes = fs.readFileSync(wasmPath);
const mod = await WebAssembly.compile(bytes);

const imports = WebAssembly.Module.imports(mod);
if (imports.length > 0) {
  console.error('FAIL: unexpected imports:', imports);
  process.exit(1);
}

const inst = await WebAssembly.instantiate(mod, {});
const ex = inst.exports;
const required = [
  'memory', 'malloc', 'free',
  'dot_f64', 'mat_vec_f64', 'mat_mul_f64', 'maha_dist_batch_f64', 'solve_f64',
  'lyap_f64', 'cov_matrix_f64', 'mc_bank_run', 'mc_food_run'
];
for (const k of required) {
  if (!ex[k]) {
    console.error(`FAIL: missing export ${k}`);
    process.exit(1);
  }
}

let f64 = new Float64Array(ex.memory.buffer);
let i32 = new Int32Array(ex.memory.buffer);
const sync = () => {
  if (f64.buffer !== ex.memory.buffer) {
    f64 = new Float64Array(ex.memory.buffer);
    i32 = new Int32Array(ex.memory.buffer);
  }
};
const close = (a, b, eps = 1e-11) => Math.abs(a - b) <= eps * (1 + Math.max(Math.abs(a), Math.abs(b)));
const assert = (cond, msg) => { if (!cond) { console.error('FAIL:', msg); process.exit(1); } };

const ptr = ex.malloc(1024 * 64);
assert(ptr > 0 && (ptr & 7) === 0, 'malloc alignment failed');
sync();

{
  const n = 32, o = ptr >>> 3;
  let jd = 0;
  for (let i = 0; i < n; i++) { f64[o + i] = i + 1; f64[o + n + i] = n - i; jd += (i + 1) * (n - i); }
  const wd = ex.dot_f64(ptr, ptr + n * 8, n);
  assert(close(jd, wd, 1e-12), `dot_f64 mismatch: ${jd} vs ${wd}`);
}

{
  const n = 3, o = ptr >>> 3;
  f64.set([2, 1, -1, -3, -1, 2, -2, 1, 2], o);
  f64.set([8, -11, -3], o + 9);
  const ok = ex.solve_f64(ptr, (o + 9) * 8, n, (o + 12) * 8, (o + 15) * 8);
  assert(ok === 1 && close(f64[o + 12], 2) && close(f64[o + 13], 3) && close(f64[o + 14], -1), 'solve_f64 failed');
  f64.set([1, 2, 3, 2, 4, 6, 7, 8, 9], o);
  const okS = ex.solve_f64(ptr, (o + 9) * 8, n, (o + 12) * 8, (o + 15) * 8);
  assert(okS === 0, 'solve_f64 singular check failed');
}

{
  const n = 4, o = ptr >>> 3;
  const A = [0.5,0.1,0,0, 0.1,0.4,0.1,0, 0,0.1,0.3,0.1, 0,0,0.1,0.2];
  f64.set(A, o);
  const ok = ex.lyap_f64(ptr, n, 30, 1e-9, 1e7, (o + 16) * 8, (o + 32) * 8);
  assert(ok === 1, 'lyap_f64 did not converge');
  const P = f64.slice(o + 16, o + 32);
  let mx = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) s += A[p * n + i] * P[p * n + q] * A[q * n + j];
      const r = Math.abs(s - P[i * n + j] + (i === j ? 1 : 0));
      if (r > mx) mx = r;
    }
  }
  assert(mx < 1e-10, `lyap_f64 residual too large: ${mx}`);
}

{
  const n = 5, d = 3, o = ptr >>> 3;
  f64.set([1,2,3, 2,3,5, 3,1,4, 4,5,2, 5,4,6], o);
  ex.cov_matrix_f64(ptr, n, d, 0.2, 0.005, 1.0, 1, (o + n * d) * 8, (o + n * d + d * d) * 8);
  const S = f64.slice(o + n * d, o + n * d + d * d);
  assert(close(S[0], 2.5 + 0.005 * 0.005, 1e-12), `cov_matrix_f64 diag mismatch: ${S[0]}`);
  assert(close(S[1], S[3], 1e-12), 'cov_matrix_f64 symmetry failed');
}

{
  const t0 = performance.now(), o = ptr >>> 3;
  f64.set([1.2, 1.05, 0, 0, 0, 0.95, 1.0, 1.1], o);
  ex.mc_food_run(4000, 12345, ptr, (o + 8) * 8);
  const ms = performance.now() - t0;
  assert(f64[o + 8] === 175 && close(f64[o + 9], 4278.530035331411455, 1e-12),
    `mc_food_run mismatch: ${f64[o + 8]}, ${f64[o + 9]}`);
  console.log(`PASS mc_food_run (4000 paths): ${ms.toFixed(2)} ms`);
}

{
  const nb = 5, D0 = [60000,30000,18000,10000,6000], c0 = [0.085,0.095,0.10,0.11,0.12], risk0 = [1.1,1.2,1.0,0.9,0.8];
  const X = new Array(25).fill(0);
  [[1,0,0.18],[2,0,0.17],[3,0,0.14],[4,0,0.16],[0,1,0.03],[3,1,0.07],[4,2,0.08],[2,3,0.04]].forEach(([i,j,r]) => X[i*nb+j] = D0[i]*r);
  const fIn = new Float64Array(8 * nb);
  for (let i = 0; i < nb; i++) {
    let lent = 0, owes = 0;
    for (let j = 0; j < nb; j++) { lent += X[i*nb+j]; owes += X[j*nb+i]; }
    const R = D0[i]*0.12, S = D0[i]*0.2, E = D0[i]*c0[i], L = D0[i]+E+owes-R-S-lent;
    fIn[i]=D0[i]; fIn[nb+i]=R; fIn[2*nb+i]=S; fIn[3*nb+i]=E; fIn[4*nb+i]=L; fIn[5*nb+i]=L*0.02; fIn[6*nb+i]=0; fIn[7*nb+i]=risk0[i];
  }
  const fO = ptr >>> 3, xO = fO + 8*nb, pO = xO + nb*nb, sO = pO + 5, oO = ((sO + 8*nb + nb*nb) * 8) >>> 2;
  f64.set(fIn, fO); f64.set(X, xO); f64.set([0.025, 0.7, 0.08, 0.05, 6], pO);
  const t0 = performance.now();
  ex.mc_bank_run(nb, 4000, 12345, 0, fO*8, xO*8, pO*8, sO*8, oO*4);
  const ms = performance.now() - t0;
  const got = Array.from(i32.subarray(oO, oO + 2 + nb));
  const exp = [53, 52, 52, 53, 52, 52, 52];
  assert(JSON.stringify(got) === JSON.stringify(exp), `mc_bank_run mismatch: ${JSON.stringify(got)} vs ${JSON.stringify(exp)}`);
  console.log(`PASS mc_bank_run (4000 paths): ${ms.toFixed(2)} ms`);
}

ex.free(ptr);
console.log(`ALL CHECKS PASSED (${bytes.length} bytes, 0 imports, ${required.length} exports verified)`);

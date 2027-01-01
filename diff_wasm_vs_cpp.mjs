import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const legacyPath = path.join(root, 'wasm', 'econ_math_legacy.wasm');

const args = process.argv.slice(2);
const candIdx = args.indexOf('--candidate');
const candidateWasmPath = candIdx >= 0 ? path.resolve(args[candIdx + 1]) : null;
const nativeBin = '/tmp/econ_diff_driver';

async function loadWasm(wasmPath) {
  const bytes = fs.readFileSync(wasmPath);
  const mod = await WebAssembly.compile(bytes);
  const imports = { env: {}, wasi_snapshot_preview1: {} };
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (imp.kind === 'function') {
      imports[imp.module] = imports[imp.module] || {};
      imports[imp.module][imp.name] = () => 0;
    }
  }
  const inst = await WebAssembly.instantiate(mod, imports);
  return { mod, ex: inst.exports, bytes };
}

function runSuiteOnWasm(ex) {
  const mem = ex.memory;
  let ptr = ex.malloc(65536);
  const align8 = p => (p + 7) & ~7;
  const f64 = () => new Float64Array(mem.buffer);
  const i32 = () => new Int32Array(mem.buffer);

  const allocF64 = arr => {
    ptr = align8(ptr);
    const base = ptr;
    ptr += arr.length * 8;
    const view = new Float64Array(mem.buffer, base, arr.length);
    view.set(arr);
    return base;
  };
  const zeroF64 = n => {
    ptr = align8(ptr);
    const base = ptr;
    ptr += n * 8;
    new Float64Array(mem.buffer, base, n).fill(0);
    return base;
  };
  const zeroI32 = n => {
    ptr = (ptr + 3) & ~3;
    const base = ptr;
    ptr += n * 4;
    new Int32Array(mem.buffer, base, n).fill(0);
    return base;
  };

  const resetArena = () => {
    ex.free(ptr);
    ptr = ex.malloc(65536);
  };
  const basePtr = ptr;
  const rewind = () => { ptr = basePtr; };

  const out = {};

  // 1. dot
  {
    rewind();
    const a = Array.from({ length: 20 }, (_, i) => i + 1);
    const b = Array.from({ length: 20 }, (_, i) => 20 - i);
    const ap = allocF64(a), bp = allocF64(b);
    out.dot = {
      n20: ex.dot_f64(ap, bp, 20),
      n5: ex.dot_f64(ap, bp, 5),
      n0: ex.dot_f64(ap, bp, 0)
    };
  }

  // 2. mat_vec
  {
    rewind();
    const R = 4, C = 5;
    const M = Array.from({ length: R * C }, (_, i) => i * 0.5 - 3.0);
    const v = Array.from({ length: C }, (_, j) => j + 1.25);
    const mp = allocF64(M), vp = allocF64(v), op = zeroF64(R);
    ex.mat_vec_f64(mp, vp, R, C, op);
    out.mat_vec = Array.from(f64().subarray(op >>> 3, (op >>> 3) + R));
  }

  // 3. mat_mul
  {
    rewind();
    const m = 4, k = 5, n = 3;
    const A = Array.from({ length: m * k }, (_, i) => i * 0.3 - 1.0);
    const B = Array.from({ length: k * n }, (_, i) => i * 0.2 + 0.5);
    const ap = allocF64(A), bp = allocF64(B), cp = zeroF64(m * n);
    ex.mat_mul_f64(ap, bp, m, k, n, cp);
    out.mat_mul = Array.from(f64().subarray(cp >>> 3, (cp >>> 3) + m * n));
  }

  // 4. maha
  {
    rewind();
    const D = [1, -0.5, 0.2, 0.8, -0.4, 1.2, 0.3, -0.6, 0.5, 0.1, -1.0, 0.4];
    const Sinv = [2, 0.2, 0, 0, 0.2, 1.5, 0.1, 0, 0, 0.1, 1.8, 0.2, 0, 0, 0.2, 1.4];
    const dp = allocF64(D), sp = allocF64(Sinv), op = zeroF64(3);
    ex.maha_dist_batch_f64(dp, sp, 3, 4, op);
    out.maha = Array.from(f64().subarray(op >>> 3, (op >>> 3) + 3));
  }

  // 5. solve
  {
    rewind();
    const M = [2, 1, -1, -3, -1, 2, -2, 1, 2];
    const b = [8, -11, -3];
    const mp = allocF64(M), bp = allocF64(b), xp = zeroF64(3), scr = zeroF64(12);
    const ok1 = ex.solve_f64(mp, bp, 3, xp, scr);
    const x = Array.from(f64().subarray(xp >>> 3, (xp >>> 3) + 3));

    const Ms = [1, 2, 3, 2, 4, 6, 7, 8, 9];
    const msp = allocF64(Ms), xsp = zeroF64(3);
    const ok2 = ex.solve_f64(msp, bp, 3, xsp, scr);
    out.solve = { ok: ok1, x, singular_ok: ok2 };
  }

  // 6. lyap
  {
    rewind();
    const A = [0.5, 0.1, 0, 0, 0.1, 0.4, 0.1, 0, 0, 0.1, 0.3, 0.1, 0, 0, 0.1, 0.2];
    const ap = allocF64(A), pp = zeroF64(16), scr = zeroF64(64);
    const ok1 = ex.lyap_f64(ap, 4, 30, 1e-9, 1e7, pp, scr);
    const P = Array.from(f64().subarray(pp >>> 3, (pp >>> 3) + 16));

    const Ad = [2, 0, 0, 2];
    const adp = allocF64(Ad), pdp = zeroF64(4), scrd = zeroF64(16);
    const ok2 = ex.lyap_f64(adp, 2, 30, 1e-9, 1e7, pdp, scrd);
    out.lyap = { ok: ok1, P, div_ok: ok2 };
  }

  // 7. cov
  {
    rewind();
    const r1 = [1, 2, 2, 4, 3, 6];
    const r1p = allocF64(r1), s1p = zeroF64(4), m1p = zeroF64(2);
    ex.cov_matrix_f64(r1p, 3, 2, 0.2, 0.005, 1.0, 1, s1p, m1p);
    const S1 = Array.from(f64().subarray(s1p >>> 3, (s1p >>> 3) + 4));
    const mu1 = Array.from(f64().subarray(m1p >>> 3, (m1p >>> 3) + 2));

    const r2 = [1.0, 2.0, -1.0, 2.5, 3.0, 0.5, 0.5, 1.0, 2.0, 4.0, 2.2, -0.5, 3.1, 5.0, 1.0];
    const r2p = allocF64(r2), s2p = zeroF64(9), m2p = zeroF64(3);
    ex.cov_matrix_f64(r2p, 5, 3, 0.15, 0.01, 2.0, 1, s2p, m2p);
    const S2 = Array.from(f64().subarray(s2p >>> 3, (s2p >>> 3) + 9));
    const mu2 = Array.from(f64().subarray(m2p >>> 3, (m2p >>> 3) + 3));
    out.cov = { S1, mu1, S2, mu2 };
  }

  // 8. mc_bank
  {
    rewind();
    const runBank = (nb, n, seed, panic, f, x, p) => {
      const fp = allocF64(f), xp = allocF64(x), pp = allocF64(p);
      const scr = zeroF64(8 * nb + nb * nb);
      const op = zeroI32(2 + nb);
      ex.mc_bank_run(nb, n, seed, panic, fp, xp, pp, scr, op);
      return Array.from(i32().subarray(op >>> 2, (op >>> 2) + 2 + nb));
    };
    const f5 = [
      1000, 900, 800, 700, 600,
      120, 100, 90, 80, 70,
      200, 180, 160, 140, 120,
      110, 95, 85, 70, 55,
      800, 720, 640, 560, 480,
      16, 14, 13, 11, 10,
      0, 0, 0, 0, 0,
      1.0, 1.1, 1.2, 1.3, 1.5
    ];
    const x5 = [
      0, 50, 30, 20, 10,
      40, 0, 40, 20, 10,
      20, 30, 0, 30, 20,
      10, 20, 30, 0, 25,
      10, 10, 20, 20, 0
    ];
    const p5 = [0.025, 0.7, 0.08, 0.05, 6.0];
    const f3 = [
      1000, 1000, 1000,
      50, 50, 50,
      100, 100, 100,
      25, 25, 25,
      900, 900, 900,
      120, 120, 120,
      0, 0, 0,
      2.0, 2.0, 2.0
    ];
    const x3 = [0, 200, 200, 200, 0, 200, 200, 200, 0];
    const p_hi = [0.35, 0.85, 0.08, 0.05, 6.0];
    out.mc_bank = {
      std12345: runBank(5, 400, 12345, 0.0, f5, x5, p5),
      panic42: runBank(5, 400, 42, 0.25, f5, x5, p5),
      stress3: runBank(3, 400, 42, 0.3, f3, x3, p5),
      highshock: runBank(5, 1000, 2025, 0.15, f5, x5, p_hi)
    };
  }

  // 9. mc_food
  {
    rewind();
    const runFood = (n, seed, p) => {
      const pp = allocF64(p), op = zeroF64(2);
      ex.mc_food_run(n, seed, pp, op);
      return Array.from(f64().subarray(op >>> 3, (op >>> 3) + 2));
    };
    out.mc_food = {
      s1: runFood(400, 12345, [1.2, 1.0, 0, 0, 0, 0.95, 1.0, 1.0]),
      s2: runFood(400, 12345, [1.2, 1.05, 0, 0, 0, 0.95, 1.0, 1.1]),
      s3_lowclim: runFood(600, 777, [0.6, 1.4, 4, 6, 0.18, 0.85, 0.2, 1.3]),
      s4_zeroclim: runFood(400, 99, [1.0, 1.0, 0, 0, 0, 1.0, 0.0, 1.0])
    };
  }

  ex.free(basePtr);
  return out;
}

function maxDiff(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b);
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return Infinity;
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, maxDiff(a[i], b[i]));
    return m;
  }
  return a === b ? 0 : Infinity;
}

const checks = [];
function assertClose(name, legacyVal, candVal, tol = 1e-11) {
  const diff = maxDiff(legacyVal, candVal);
  const ok = diff <= tol;
  checks.push({ name, ok, diff, tol, legacyVal, candVal });
  const tag = ok ? 'PASS' : 'FAIL';
  console.log(`[${tag}] ${name} (maxDiff=${diff}, tol=${tol})`);
  if (!ok) {
    console.log('   legacy:', JSON.stringify(legacyVal));
    console.log('   cand  :', JSON.stringify(candVal));
  }
}

const legacy = await loadWasm(legacyPath);
const requiredExports = [
  'memory', 'malloc', 'free',
  'dot_f64', 'mat_vec_f64', 'mat_mul_f64', 'maha_dist_batch_f64',
  'solve_f64', 'lyap_f64', 'cov_matrix_f64', 'mc_bank_run', 'mc_food_run'
];
const legacyExports = Object.keys(legacy.ex);
const missingLegacy = requiredExports.filter(k => !(k in legacy.ex));
console.log(`Legacy WASM: ${legacy.bytes.length} bytes, missing exports: [${missingLegacy.join(', ')}]`);

const legacyRes = runSuiteOnWasm(legacy.ex);
let candRes;
let mode;
if (candidateWasmPath) {
  mode = `wasm_vs_wasm (${path.basename(candidateWasmPath)})`;
  const cand = await loadWasm(candidateWasmPath);
  const missingCand = requiredExports.filter(k => !(k in cand.ex));
  console.log(`Candidate WASM: ${cand.bytes.length} bytes, imports=${WebAssembly.Module.imports(cand.mod).length}, missing exports: [${missingCand.join(', ')}]`);
  if (missingCand.length) {
    console.error('Candidate WASM is missing required ABI exports!');
    process.exit(1);
  }
  candRes = runSuiteOnWasm(cand.ex);
} else {
  mode = 'legacy_wasm_vs_native_cpp';
  const raw = execFileSync(nativeBin, { encoding: 'utf8' });
  candRes = JSON.parse(raw);
}

console.log(`\nRunning differential suite: ${mode}\n`);

assertClose('dot_f64 (n=20)', legacyRes.dot.n20, candRes.dot.n20, 1e-12);
assertClose('dot_f64 (n=5)', legacyRes.dot.n5, candRes.dot.n5, 1e-12);
assertClose('dot_f64 (n=0)', legacyRes.dot.n0, candRes.dot.n0, 0);
assertClose('mat_vec_f64 (4x5)', legacyRes.mat_vec, candRes.mat_vec, 1e-12);
assertClose('mat_mul_f64 (4x5 * 5x3)', legacyRes.mat_mul, candRes.mat_mul, 1e-12);
assertClose('maha_dist_batch_f64 (3x4)', legacyRes.maha, candRes.maha, 1e-12);
assertClose('solve_f64 ok flag', legacyRes.solve.ok, candRes.solve.ok, 0);
assertClose('solve_f64 (3x3)', legacyRes.solve.x, candRes.solve.x, 1e-12);
assertClose('solve_f64 singular flag', legacyRes.solve.singular_ok, candRes.solve.singular_ok, 0);
assertClose('lyap_f64 ok flag', legacyRes.lyap.ok, candRes.lyap.ok, 0);
assertClose('lyap_f64 (4x4)', legacyRes.lyap.P, candRes.lyap.P, 1e-11);
assertClose('lyap_f64 divergent flag', legacyRes.lyap.div_ok, candRes.lyap.div_ok, 0);
assertClose('cov_matrix_f64 S1 (3x2)', legacyRes.cov.S1, candRes.cov.S1, 1e-12);
assertClose('cov_matrix_f64 mu1 (3x2)', legacyRes.cov.mu1, candRes.cov.mu1, 1e-12);
assertClose('cov_matrix_f64 S2 (5x3)', legacyRes.cov.S2, candRes.cov.S2, 1e-12);
assertClose('cov_matrix_f64 mu2 (5x3)', legacyRes.cov.mu2, candRes.cov.mu2, 1e-12);
assertClose('mc_bank_run std (5 banks, n=400, seed=12345)', legacyRes.mc_bank.std12345, candRes.mc_bank.std12345, 0);
assertClose('mc_bank_run panic (5 banks, n=400, seed=42)', legacyRes.mc_bank.panic42, candRes.mc_bank.panic42, 0);
assertClose('mc_bank_run stress (3 banks, n=400, seed=42)', legacyRes.mc_bank.stress3, candRes.mc_bank.stress3, 0);
assertClose('mc_bank_run highshock (5 banks, n=1000, seed=2025)', legacyRes.mc_bank.highshock, candRes.mc_bank.highshock, 0);
assertClose('mc_food_run s1 (n=400, seed=12345)', legacyRes.mc_food.s1, candRes.mc_food.s1, 1e-11);
assertClose('mc_food_run s2 (n=400, seed=12345)', legacyRes.mc_food.s2, candRes.mc_food.s2, 1e-11);
assertClose('mc_food_run s3_lowclim (n=600, seed=777)', legacyRes.mc_food.s3_lowclim, candRes.mc_food.s3_lowclim, 1e-11);
assertClose('mc_food_run s4_zeroclim (n=400, seed=99)', legacyRes.mc_food.s4_zeroclim, candRes.mc_food.s4_zeroclim, 1e-11);

const passed = checks.filter(c => c.ok).length;
const failed = checks.length - passed;
console.log(`\nSummary: ${passed}/${checks.length} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);

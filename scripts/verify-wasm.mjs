import fs from 'node:fs';
import crypto from 'node:crypto';
import { performance } from 'node:perf_hooks';

const wasmPath = process.argv[2] || 'build/econ_math.wasm';
const EXPECTED_ABI_VERSION = Number(process.env.EXPECTED_ABI_VERSION || 2);
const MIN_SIMD_BYTES = Number(process.env.MIN_SIMD_BYTES || 80);
const MAX_MATMUL_MS = Number(process.env.MAX_MATMUL_MS || 120);

const REQUIRED_EXPORTS = [
  'memory',
  'econ_abi_version',
  'dot_f64',
  'mat_vec_f64',
  'mat_mul_f64',
  'maha_dist_batch_f64',
  'solve_f64',
  'lyap_f64',
  'cov_matrix_f64',
  'mc_bank_run',
  'mc_food_run',
  'mpc_solve_f64',
  'malloc',
  'free',
];

function assert(cond, msg) {
  if (!cond) {
    console.error(`❌ FAIL: ${msg}`);
    process.exit(1);
  }
}

function approx(a, b, eps = 1e-9) {
  return Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= eps;
}

if (!fs.existsSync(wasmPath)) {
  console.error(`❌ FAIL: WASM file not found at ${wasmPath}`);
  process.exit(1);
}

const bytes = fs.readFileSync(wasmPath);
const sha256 = crypto.createHash('sha256').update(bytes).digest('hex').slice(0, 16);

// 1. SIMD128 byte count gate (0xfd prefix check)
let simdBytes = 0;
for (let i = 0; i < bytes.length; i++) {
  if (bytes[i] === 0xfd) simdBytes++;
}
console.log(`WASM: ${wasmPath} (${bytes.length} B, sha256: ${sha256}, 0xfd bytes: ${simdBytes})`);
assert(
  simdBytes >= MIN_SIMD_BYTES,
  `SIMD128 regression detected: 0xfd count ${simdBytes} < ${MIN_SIMD_BYTES} (check -msimd128 on econ_core)`
);

// 2. Instantiate module
const mod = await WebAssembly.compile(bytes);
const inst = await WebAssembly.instantiate(mod, {
  env: {
    emscripten_notify_memory_growth() {},
  },
});
const ex = inst.exports;
if (typeof ex._initialize === 'function') ex._initialize();

for (const name of REQUIRED_EXPORTS) {
  assert(name in ex, `Missing required export: ${name}`);
}

// 3. ABI version handshake
const abiVer = ex.econ_abi_version();
console.log(`ABI version: ${abiVer} (expected: ${EXPECTED_ABI_VERSION})`);
assert(
  abiVer === EXPECTED_ABI_VERSION,
  `ABI version mismatch: got ${abiVer}, expected ${EXPECTED_ABI_VERSION}`
);

const f64 = () => new Float64Array(ex.memory.buffer);
const i32 = () => new Int32Array(ex.memory.buffer);

function withAlloc(byteLen, fn) {
  const ptr = ex.malloc(byteLen);
  assert(ptr > 0, `malloc(${byteLen}) returned ${ptr}`);
  try {
    return fn(ptr);
  } finally {
    ex.free(ptr);
  }
}

// 4. Functional sanity checks across all 10 kernels
withAlloc(4096 * 8, (ptr) => {
  const base = ptr / 8;

  // dot_f64
  f64().set([1, 2, 3], base);
  f64().set([4, 5, 6], base + 3);
  const dot = ex.dot_f64(ptr, (base + 3) * 8, 3);
  assert(approx(dot, 32), `dot_f64 expected 32, got ${dot}`);

  // mat_vec_f64
  f64().set([1, 2, 3, 4], base);
  f64().set([5, 6], base + 4);
  ex.mat_vec_f64(ptr, (base + 4) * 8, 2, 2, (base + 6) * 8);
  assert(approx(f64()[base + 6], 17) && approx(f64()[base + 7], 39), 'mat_vec_f64 mismatch');

  // mat_mul_f64
  f64().set([1, 2, 3, 4], base);
  f64().set([2, 0, 1, 2], base + 4);
  ex.mat_mul_f64(ptr, (base + 4) * 8, 2, 2, 2, (base + 8) * 8);
  const mm = f64().slice(base + 8, base + 12);
  assert(
    approx(mm[0], 4) && approx(mm[1], 4) && approx(mm[2], 10) && approx(mm[3], 8),
    `mat_mul_f64 mismatch: [${Array.from(mm)}]`
  );

  // solve_f64
  f64().set([2, 1, 1, 3], base);
  f64().set([5, 5], base + 4);
  const okSolve = ex.solve_f64(ptr, (base + 4) * 8, 2, (base + 6) * 8, (base + 8) * 8);
  assert(okSolve === 1 && approx(f64()[base + 6], 2) && approx(f64()[base + 7], 1), 'solve_f64 mismatch');

  // maha_dist_batch_f64
  f64().set([1, 0, 0, 1], base);
  f64().set([3, 4], base + 4);
  ex.maha_dist_batch_f64(ptr, (base + 4) * 8, 1, 2, (base + 6) * 8);
  const maha = f64()[base + 6];
  assert(Number.isFinite(maha) && maha > 0, `maha_dist_batch_f64 invalid: ${maha}`);

  // lyap_f64
  f64().set([0.5, 0, 0, 0.5], base);
  const okLyap = ex.lyap_f64(ptr, 2, 128, 1e-10, 1e6, (base + 4) * 8, (base + 8) * 8);
  assert(okLyap === 1 && approx(f64()[base + 4], 4 / 3, 1e-6), `lyap_f64 mismatch: ${f64()[base + 4]}`);

  // cov_matrix_f64
  f64().set([1, 2, 2, 4, 3, 6], base);
  ex.cov_matrix_f64(ptr, 3, 2, 0.0, 0.0, 1.0, 1, (base + 6) * 8, (base + 10) * 8);
  assert(approx(f64()[base + 6], 1.0, 1e-6) && approx(f64()[base + 9], 4.0, 1e-6), 'cov_matrix_f64 mismatch');

  // mc_food_run
  f64().set([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], base);
  ex.mc_food_run(100, 42, ptr, (base + 8) * 8);
  const f0 = f64()[base + 8];
  const f1 = f64()[base + 9];
  assert(Number.isFinite(f0) && Number.isFinite(f1), `mc_food_run invalid: [${f0}, ${f1}]`);

  // mc_bank_run
  const nb = 4;
  const fO = base;
  const xO = fO + 8 * nb;
  const pO = xO + nb * nb;
  const sO = pO + 8;
  const oO = (sO + 512) * 2;
  f64().fill(0.0, fO, sO + 512);
  for (let i = 0; i < nb; i++) {
    f64()[fO + i] = 100.0;
    f64()[fO + nb + i] = 10.0;
    f64()[fO + 2 * nb + i] = 5.0;
    f64()[fO + 3 * nb + i] = 2.0;
    f64()[fO + 4 * nb + i] = 10.0;
    f64()[fO + 5 * nb + i] = 0.0;
    f64()[fO + 6 * nb + i] = 0.0;
    f64()[fO + 7 * nb + i] = 0.5;
    for (let j = 0; j < nb; j++) {
      f64()[xO + i * nb + j] = i === j ? 0.0 : 5.0;
    }
  }
  f64().set([0.025, 0.7, 0.08, 0.05, 6.0], pO);
  ex.mc_bank_run(nb, 120, 42, 0.5, fO * 8, xO * 8, pO * 8, sO * 8, oO * 4);
  const bankOut = Array.from(i32().subarray(oO, oO + 2 + nb));
  assert(
    bankOut.length === 2 + nb && bankOut.every((v) => Number.isInteger(v) && v >= 0 && v <= 120),
    `mc_bank_run invalid: [${bankOut}]`
  );

  // mpc_solve_f64: H=12, blk=4 (nBlk=3)
  const H = 12;
  const blk = 4;
  const nBlk = 3;
  const mStateO = base;
  const mPhaseO = mStateO + 9;
  const mParamO = mPhaseO + H;
  const mCostO = mParamO + 22;
  const mSeqO = (mCostO + 2) * 2; // Int32Array index
  // [pi, g, u, r, s, t, debt, L, d]
  f64().set([0.025, 0.02, 0.05, 5.0, 80.0, 0.1, 10000.0, 40.0, 0.0], mStateO);
  f64().fill(0.0, mPhaseO, mPhaseO + H);
  // [oil, rev, t0, spread, tr, proc, debt_rule, gdp, disc, uN, uKeep, okun, gKeep, piTarget, gTarget, aS, aR, aT, kR, wPi, wU, wG]
  f64().set([
    70.0, 80.0, 0.1, 1.0, 0.0, 0.0, 0.0, 1000.0, 0.95,
    0.05, 0.85, 0.5, 0.85, 0.025, 0.02,
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
  ], mParamO);
  const okMpc = ex.mpc_solve_f64(
    H, blk,
    mStateO * 8, mPhaseO * 8, mParamO * 8,
    mSeqO * 4, mCostO * 8
  );
  const mpcSeq = Array.from(i32().subarray(mSeqO, mSeqO + nBlk));
  const mpcCost = f64()[mCostO];
  assert(
    okMpc === 1 &&
      mpcSeq.every((v) => Number.isInteger(v) && v >= 0 && v < 27) &&
      Number.isFinite(mpcCost) &&
      mpcCost >= 0,
    `mpc_solve_f64 invalid: ok=${okMpc}, seq=[${mpcSeq}], cost=${mpcCost}`
  );
});

// 5. Performance gate: mat_mul_f64 32x32 x 3000 reps (5-run median)
const N = 32;
const REPS = 3000;
const times = [];
withAlloc(N * N * 3 * 8, (ptr) => {
  const base = ptr / 8;
  const aO = base;
  const bO = base + N * N;
  const cO = base + N * N * 2;
  for (let i = 0; i < N * N; i++) {
    f64()[aO + i] = ((i * 17) % 97) / 97;
    f64()[bO + i] = ((i * 31) % 89) / 89;
  }
  for (let r = 0; r < 100; r++) ex.mat_mul_f64(aO * 8, bO * 8, N, N, N, cO * 8);

  for (let run = 0; run < 5; run++) {
    const t0 = performance.now();
    for (let r = 0; r < REPS; r++) ex.mat_mul_f64(aO * 8, bO * 8, N, N, N, cO * 8);
    times.push(performance.now() - t0);
  }
});
times.sort((a, b) => a - b);
const medianMs = times[2];
console.log(
  `Perf mat_mul_f64 (32x32 x ${REPS}): median ${medianMs.toFixed(1)} ms [${times
    .map((t) => t.toFixed(1))
    .join(', ')}] (limit: ${MAX_MATMUL_MS} ms)`
);
assert(
  medianMs <= MAX_MATMUL_MS,
  `mat_mul_f64 perf regression: ${medianMs.toFixed(1)} ms > ${MAX_MATMUL_MS} ms`
);

console.log('✅ PASS: All WASM ABI, SIMD128, functional, and perf checks passed.');

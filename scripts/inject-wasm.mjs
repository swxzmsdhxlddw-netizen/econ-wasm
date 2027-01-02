import fs from 'node:fs';
import crypto from 'node:crypto';

const wasmPath = process.argv[2] || 'build/econ_math.wasm';
const targetPath = process.argv[3];

if (!targetPath) {
  console.error('Usage: node scripts/inline-wasm.mjs <econ_math.wasm> <target.html|target.js>');
  process.exit(1);
}

if (!fs.existsSync(wasmPath)) {
  console.error(`WASM file not found: ${wasmPath}`);
  process.exit(1);
}

if (!fs.existsSync(targetPath)) {
  console.error(`Target file not found: ${targetPath}`);
  process.exit(1);
}

const wasmBytes = fs.readFileSync(wasmPath);
const b64 = wasmBytes.toString('base64');
const sha256 = crypto.createHash('sha256').update(wasmBytes).digest('hex').slice(0, 16);

let simdBytes = 0;
for (let i = 0; i < wasmBytes.length; i++) {
  if (wasmBytes[i] === 0xfd) simdBytes++;
}

const src = fs.readFileSync(targetPath, 'utf8');
const pattern = /(INLINE_WASM_B64\s*=\s*['"])([^'"]+)(['"])/g;
const matches = [...src.matchAll(pattern)];

if (matches.length !== 1) {
  console.error(`Expected exactly 1 INLINE_WASM_B64 assignment in ${targetPath}, found ${matches.length}`);
  process.exit(1);
}

const updated = src.replace(pattern, `$1${b64}$3`);
fs.writeFileSync(targetPath, updated, 'utf8');

console.log(`Updated: ${targetPath}`);
console.log(`WASM:    ${wasmBytes.length} B | b64: ${b64.length} chars | sha256: ${sha256} | 0xfd: ${simdBytes}`);

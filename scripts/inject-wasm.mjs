import fs from 'node:fs';
import crypto from 'node:crypto';

const [wasmPath, htmlPath, outPath = htmlPath] = process.argv.slice(2);
if (!wasmPath || !htmlPath) {
  console.error('用法: node scripts/inline-wasm.mjs <econ_math.wasm> <input.html> [output.html]');
  process.exit(1);
}

const wasmBytes = fs.readFileSync(wasmPath);
const b64 = wasmBytes.toString('base64');
const sha = crypto.createHash('sha256').update(wasmBytes).digest('hex').slice(0, 16);

const html = fs.readFileSync(htmlPath, 'utf8');
const re = /const INLINE_WASM_B64='([A-Za-z0-9+/=]+)';/;
const hits = html.match(new RegExp(re.source, 'g')) || [];
if (hits.length !== 1) {
  throw new Error(`期望匹配 1 处 INLINE_WASM_B64，实际匹配 ${hits.length} 处`);
}

const updated = html.replace(re, `const INLINE_WASM_B64='${b64}';`);
fs.writeFileSync(outPath, updated, 'utf8');
console.log(`已回填: ${outPath} | ${wasmBytes.length} B | b64=${b64.length} | sha256=${sha}`);

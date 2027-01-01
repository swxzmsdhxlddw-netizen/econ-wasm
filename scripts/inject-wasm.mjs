#!/usr/bin/env node
import fs from 'node:fs';

const [, , b64Path = 'econ_core.wasm.b64', htmlPath = 'index.html', outPath = htmlPath] = process.argv;
const b64 = fs.readFileSync(b64Path, 'utf8').replace(/\s+/g, '');
const html = fs.readFileSync(htmlPath, 'utf8');

const re = /const INLINE_WASM_B64='[^']*';/;
if (!re.test(html)) {
  console.error('ERROR: INLINE_WASM_B64 placeholder not found in', htmlPath);
  process.exit(1);
}

const next = html.replace(re, `const INLINE_WASM_B64='${b64}';`);
fs.writeFileSync(outPath, next, 'utf8');
console.log(`Injected ${b64.length} base64 chars into ${outPath}`);

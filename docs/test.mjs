// node test.mjs [phrase ...]   checks the port against Python values, then times one search per phrase on one thread
import { readFileSync } from "node:fs";
await import("./engine.js");
const K = globalThis.Keys, dir = new URL("./data/", import.meta.url), b = readFileSync(new URL("model.bin", dir));
const d = K.unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), JSON.parse(readFileSync(new URL("meta.json", dir))));
const ok = (name, got, want, tol) => { if (Math.abs(got - want) > tol) throw Error(`${name}: ${got}, expected ${want}`); console.log("ok", name, got); };
ok("robot key, held-out accuracy", 100 * K.accuracy("SI am not a robotZtB5Oyyt8Ydf}sgen[DvGIF0u -zG~qQH_];ouzP", d.V, d.v), 89.34, 0.021);
ok("original key", 100 * K.accuracy("+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P", d.V, d.v), 94.72, 0.021);
let worst = 0; // features computed from the pixels against the packed ones (packed rows have unit length)
for (let i = 0; i < 60; i++) {
  const f = K.features(Float64Array.from(d.img.subarray(i * 784, (i + 1) * 784))), n = Math.hypot(...f);
  for (let k = 0; k < 57; k++) worst = Math.max(worst, Math.abs(f[k] / n - d.V[i * 57 + k]));
}
ok("largest feature difference on 60 images", worst, 0, 2e-4);
if (K.program("x".repeat(57)).length !== 154) throw Error("program length");
const S = new K.Search(d.model, d.X, d.y);
for (const p of process.argv.slice(2)) {
  let t = performance.now();
  const lap = () => { const q = (performance.now() - t) / 1000; t = performance.now(); return q.toFixed(1) + "s"; };
  const r = [];
  for (let s = 0; s + p.length <= 57; s++) r.push([S.anneal(S.fixed(p, s), 200, s).D, s]);
  r.sort((a, b) => a[0] - b[0]);
  const t1 = lap(), fix = S.fixed(p, r[0][1]), a = S.anneal(fix, 2500, 1), t2 = lap(), c = S.refine(fix, a.x, a.a, 8, 150, 1), key = S.text(c.x);
  console.log(`${p}: places ${t1}, anneal ${t2}, refine ${lap()} | ${(100 * K.accuracy(S.text(a.x), d.V, d.v)).toFixed(2)} -> ${(100 * K.accuracy(key, d.V, d.v)).toFixed(2)} |${key}|`);
}

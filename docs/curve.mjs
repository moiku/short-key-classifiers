// Accuracy reached for ordinary English snippets of each length. node curve.mjs PART PARTS  -> lines "length accuracy"
import { readFileSync } from "node:fs";
await import("./engine.js");
const K = globalThis.Keys, dir = new URL("./data/", import.meta.url), b = readFileSync(new URL("model.bin", dir));
const d = K.unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), JSON.parse(readFileSync(new URL("meta.json", dir))));
const S = new K.Search(d.model, d.X, d.y), text = readFileSync(process.env.SNIPPETS, "utf8").trim().split("\n");
const [part, parts] = process.argv.slice(2).map(Number);
text.forEach((p, i) => {
  if (i % parts !== part) return;
  const r = [];
  for (let s = 0; s + p.length <= 57; s++) r.push([S.anneal(S.fixed(p, s), 200, s).D, s]);
  r.sort((a, b) => a[0] - b[0]);
  const c = r.slice(0, 5).map(([, s], j) => { const f = S.fixed(p, s), a = S.anneal(f, 2500, j); return S.refine(f, a.x, a.a, 8, 150, j); }).sort((a, b) => a.ce - b.ce)[0];
  console.log(p.length, (100 * K.accuracy(S.text(c.x), d.V, d.v)).toFixed(2), JSON.stringify(p));
});

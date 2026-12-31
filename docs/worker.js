"use strict";
importScripts("engine.js");
let S = null;
onmessage = ({ data: q }) => {
  if (q.do === "init") { const d = Keys.unpack(q.buf, q.meta); S = new Keys.Search(d.model, d.X, d.y); postMessage({ do: "ready" }); return; }
  const fix = S.fixed(q.phrase, q.start), say = o => postMessage({ run: q.run, start: q.start, ...o });
  if (q.do === "place") { const t = performance.now(), r = S.anneal(fix, q.sweeps, q.seed); say({ do: "placed", ms: performance.now() - t, D: r.D, key: S.text(r.x) }); return; }
  const a = S.anneal(fix, q.sweeps, q.seed);
  say({ do: "step", key: S.text(a.x), ce: null, u: 0.25 });
  const b = S.refine(fix, a.x, a.a, q.rounds, q.steps, q.seed, { ms: q.ms, report: (x, u, ce) => say({ do: "step", key: S.text(x), ce, u: 0.25 + 0.75 * u }) });
  say({ do: "done", key: S.text(b.x), ce: b.ce });
};

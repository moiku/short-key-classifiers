// Search for a 57-character key that contains a given phrase. Plain JavaScript, used by the page's workers and by test.mjs.
// anneal: quadratic model of the loss around the unconstrained classifier. refine: block moves accepted on the true cross-entropy.
"use strict";
(function (root) {
  const D = 57, K = 10, N = D * K;
  const CHARS = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).filter(c => c !== '"' && c !== "\\").join("");
  const M = CHARS.length;

  // The original program: c ** (11..20) in wrapping 64-bit integers, smallest score wins.
  function rawWeights(code) {
    const out = new Float64Array(K);
    for (let j = 0; j < K; j++) out[j] = Number(BigInt.asIntN(64, BigInt(code) ** BigInt(11 + j)));
    return out;
  }
  const RAW = Array.from(CHARS, c => rawWeights(c.charCodeAt(0)));

  // Search table: sign flipped (largest wins), mean over the classes removed, one global scale.
  const C = new Float32Array(M * K);
  {
    let s = 0;
    const t = RAW.map(r => { const m = r.reduce((a, b) => a + b, 0) / K; return Array.from(r, v => m - v); });
    for (const r of t) for (const v of r) s += v * v;
    s = Math.sqrt(s / (M * K));
    t.forEach((r, m) => r.forEach((v, j) => { C[m * K + j] = v / s; }));
  }

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  function predict(key, F, i) { // F: features, i: row
    let best = 0, lo = Infinity;
    for (let j = 0; j < K; j++) {
      let s = 0;
      for (let k = 0; k < D; k++) s += F[i * D + k] * key[k][j];
      if (s < lo) lo = s, best = j;
    }
    return best;
  }
  const keyWeights = s => Array.from(s, c => RAW[CHARS.indexOf(c)]);

  function accuracy(s, F, y) {
    const W = new Float64Array(D * K), w = keyWeights(s), n = y.length;
    for (let k = 0; k < D; k++) for (let j = 0; j < K; j++) W[k * K + j] = w[k][j];
    let ok = 0;
    const z = new Float64Array(K);
    for (let i = 0; i < n; i++) {
      z.fill(0);
      for (let k = 0, o = i * D; k < D; k++) { const f = F[o + k]; for (let j = 0; j < K; j++) z[j] += f * W[k * K + j]; }
      let b = 0;
      for (let j = 1; j < K; j++) if (z[j] < z[b]) b = j;
      if (b === y[i]) ok++;
    }
    return ok / n;
  }

  // Features of one 28x28 image: irfftn(X * gradient(gradient(X))).T[:, :3].flat[:57]
  let BASIS = null;
  function features(X) {
    const S = 28, idx = (i, j) => i * S + j;
    const grad = (A, axis) => {
      const o = new Float64Array(S * S);
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
        const p = axis ? j : i, at = q => axis ? A[idx(i, q)] : A[idx(q, j)];
        o[idx(i, j)] = p === 0 ? at(1) - at(0) : p === S - 1 ? at(S - 1) - at(S - 2) : (at(p + 1) - at(p - 1)) / 2;
      }
      return o;
    };
    const g = [grad(X, 0), grad(X, 1)], diff = g[1].map((v, i) => v - g[0][i]);
    const Y = [[diff, diff], [grad(g[0], 0), grad(g[1], 0)], [grad(g[0], 1), grad(g[1], 1)]];
    if (!BASIS) {
      BASIS = [];
      for (let n = 0; n < D; n++) { // order of .T[:, :3].flat: a (54), b (3), c (2), e (3)
        const e = n % 3, c = Math.floor(n / 3) % 2, b = Math.floor(n / 6) % 3, a = Math.floor(n / 18), B = [];
        for (let u = 0; u < 3; u++) for (let v = 0; v < 2; v++) {
          const t = new Float64Array(S * S);
          for (let i = 0; i < S; i++) for (let j = 0; j < S; j++)
            t[idx(i, j)] = (j === 0 || j === 27 ? 1 : 2) / (54 * 168) * Math.cos(2 * Math.PI * (e * u / 3 + c * v / 2 + b * i / S + a * j / 54));
          B.push(t);
        }
        BASIS.push(B);
      }
    }
    const f = new Float64Array(D);
    for (let n = 0; n < D; n++) for (let u = 0; u < 3; u++) for (let v = 0; v < 2; v++) {
      const t = BASIS[n][u * 2 + v], q = Y[u][v];
      for (let p = 0; p < S * S; p++) if (X[p]) f[n] += X[p] * q[p] * t[p];
    }
    return f;
  }

  class Search {
    // model: G (N*N), R (N*K), Z (K*K), W0 (N); X: features (n*D), y: labels
    constructor(model, X, y) {
      this.X = X; this.y = y; this.n = y.length;
      const G = this.G = model.G, R = this.R = model.R, S = this.S = new Float32Array(N * N), w0 = model.W0;
      const T = new Float64Array(N * K);
      for (let i = 0; i < N; i++) for (let j = 0; j < K; j++) { let s = 0; for (let l = 0; l < K; l++) s += R[i * K + l] * model.Z[l * K + j]; T[i * K + j] = s; }
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { let s = 0; for (let l = 0; l < K; l++) s += T[i * K + l] * R[j * K + l]; S[i * N + j] = s; }
      const self = H => {
        const q = new Float32Array(D * M);
        for (let k = 0; k < D; k++) for (let m = 0; m < M; m++) {
          let s = 0;
          for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) s += C[m * K + i] * C[m * K + j] * H[(k * K + i) * N + k * K + j];
          q[k * M + m] = s / 2;
        }
        return q;
      };
      this.qG = self(G); this.qS = self(S);
      const lin = H => {
        const h = new Float64Array(N), b = new Float32Array(D * M);
        let c = 0;
        for (let i = 0; i < N; i++) { for (let j = 0; j < N; j++) h[i] += H[i * N + j] * w0[j]; c += h[i] * w0[i]; }
        for (let k = 0; k < D; k++) for (let m = 0; m < M; m++) { let s = 0; for (let i = 0; i < K; i++) s += C[m * K + i] * h[k * K + i]; b[k * M + m] = s; }
        return [b, c];
      };
      [this.bG, this.cG] = lin(G);
      [this.bS, this.cS] = lin(S);
    }

    fixed(phrase, start) { // index of the fixed character per position, or -1
      const f = new Int32Array(D).fill(-1);
      for (let i = 0; i < phrase.length; i++) f[start + i] = CHARS.indexOf(phrase[i]);
      return f;
    }
    text(x) { return Array.from(x, m => CHARS[m]).join(""); }

    anneal(fix, sweeps, seed, { T0 = 3e-3, T1 = 2e-4, beta0 = 4e-3, from = null, report = null } = {}) {
      const { G, S, qG, qS, bG, bS, cG, cS } = this, r = rng(seed), free = [];
      const x = new Int32Array(D), gG = new Float64Array(N), gS = new Float64Array(N), v = new Float64Array(K), e = new Float64Array(M), t = new Float64Array(K);
      for (let k = 0; k < D; k++) { x[k] = fix[k] >= 0 ? fix[k] : from ? from[k] : Math.floor(r() * M); if (fix[k] < 0) free.push(k); }
      let BG, BS, QG, QS, bestD = Infinity, bestA = 1, best = x.slice();
      const rebuild = () => {
        gG.fill(0); gS.fill(0); BG = BS = QG = QS = 0;
        for (let l = 0; l < D; l++) {
          BG += bG[l * M + x[l]]; BS += bS[l * M + x[l]];
          for (let j = 0; j < K; j++) { const c = C[x[l] * K + j], o = (l * K + j) * N; for (let i = 0; i < N; i++) { gG[i] += c * G[o + i]; gS[i] += c * S[o + i]; } }
        }
        for (let l = 0; l < D; l++) for (let j = 0; j < K; j++) { const c = C[x[l] * K + j]; QG += c * gG[l * K + j]; QS += c * gS[l * K + j]; }
      };
      const keep = () => {
        const B = Math.max(0, BG + BS), Q = QG + QS, val = 0.5 * (cG + cS - (Q > 0 ? B * B / Q : 0));
        if (val < bestD) { bestD = val; bestA = Q > 0 ? B / Q : 0; best = x.slice(); }
      };
      const qmin = 1e-6 * cG + 1e-20;
      for (let s = 0; s < sweeps; s++) {
        const u = s / Math.max(1, sweeps - 1), T = u > 0.97 ? 0 : cG * T0 * Math.pow(T1 / T0, u / 0.97);
        const beta = beta0 * Math.pow(1 / beta0, Math.min(1, Math.max(0, (u - 0.3) * 2)));
        if (s % 20 === 0 || T === 0) { rebuild(); if (beta >= 0.999) keep(); if (report && s % 100 === 0) report(x, u); }
        for (let i = free.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)), q = free[i]; free[i] = free[j]; free[j] = q; }
        for (const k of free) {
          const o0 = x[k] * K, k0 = k * M, o = k0 + x[k];
          let self = 0;
          for (let i = 0; i < K; i++) {
            const row = (k * K + i) * N + k * K;
            let q = gG[k * K + i] + beta * gS[k * K + i];
            self += C[o0 + i] * q;
            for (let j = 0; j < K; j++) q -= C[o0 + j] * (G[row + j] + beta * S[row + j]);
            v[i] = q;
          }
          const Q0 = QG + beta * QS - 2 * self + 2 * (qG[o] + beta * qS[o]), B0 = BG + beta * BS - bG[o] - beta * bS[o];
          let lo = Infinity, m = 0;
          for (let a = 0; a < M; a++) {
            let q = 0;
            for (let i = 0; i < K; i++) q += v[i] * C[a * K + i];
            const B = Math.max(0, B0 + bG[k0 + a] + beta * bS[k0 + a]), Q = Math.max(qmin, Q0 + 2 * q + 2 * (qG[k0 + a] + beta * qS[k0 + a]));
            e[a] = -0.5 * B * B / Q;
            if (e[a] < lo) lo = e[a], m = a;
          }
          if (T > 0) m = draw(e, lo, T, r, m);
          if (m === x[k]) continue;
          let lG = 0, lS = 0;
          for (let j = 0; j < K; j++) { t[j] = C[m * K + j] - C[o0 + j]; lG += t[j] * gG[k * K + j]; lS += t[j] * gS[k * K + j]; }
          for (let j = 0; j < K; j++) { const c = t[j], row = (k * K + j) * N; for (let i = 0; i < N; i++) { gG[i] += c * G[row + i]; gS[i] += c * S[row + i]; } }
          for (let j = 0; j < K; j++) { lG += t[j] * gG[k * K + j]; lS += t[j] * gS[k * K + j]; }
          QG += lG; QS += lS; BG += bG[k0 + m] - bG[o]; BS += bS[k0 + m] - bS[o];
          x[k] = m;
        }
      }
      rebuild(); keep();
      return { D: bestD, x: best, a: bestA };
    }

    refine(fix, x0, a0, rounds, steps, seed, { batch = 4096, T0 = 5e-3, T1 = 5e-4, ms = Infinity, report = null } = {}) {
      const { G, S, R, X, y, n, qG, qS } = this, r = rng(seed), free = [];
      for (let k = 0; k < D; k++) if (fix[k] < 0) free.push(k);
      batch = Math.min(batch, n);
      let cur = x0.slice(), best = x0.slice(), nx = new Int32Array(D), z = new Float32Array(batch * K), z2 = new Float32Array(batch * K);
      const Xb = new Float32Array(batch * D), yb = new Uint8Array(batch), Z = new Float32Array(batch * K), zf = new Float32Array(n * K), idx = new Int32Array(n).map((_, i) => i);
      const g1 = new Float64Array(N), g2 = new Float64Array(N), gl = new Float64Array(N), bias = new Float64Array(K), v = new Float64Array(K), e = new Float64Array(M), dc = new Float64Array(K), p = new Float64Array(K);
      const logits = (A, cnt, s, out) => {
        out.fill(0);
        for (let i = 0; i < cnt; i++) for (let k = 0; k < D; k++) { const f = A[i * D + k], c = s[k] * K, o = i * K; for (let j = 0; j < K; j++) out[o + j] += f * C[c + j]; }
      };
      const ce = (cnt, zz, yy, a, g) => {
        let L = 0;
        for (let i = 0; i < cnt; i++) {
          const o = i * K;
          let hi = zz[o], s = 0;
          for (let j = 1; j < K; j++) if (zz[o + j] > hi) hi = zz[o + j];
          for (let j = 0; j < K; j++) s += p[j] = Math.exp(a * (zz[o + j] - hi));
          L += Math.log(s) - a * (zz[o + yy[i]] - hi);
          if (g) { for (let j = 0; j < K; j++) g[o + j] = p[j] / s; g[o + yy[i]] -= 1; }
        }
        return L / cnt;
      };
      const full = (s, a) => { // loss on all search images, at the best scale (golden section in log a)
        logits(X, n, s, zf);
        const f = la => ce(n, zf, y, Math.exp(la), null), gr = 0.6180339887498949;
        let lo = Math.log(a) - 0.7, hi = Math.log(a) + 0.7, c = hi - gr * (hi - lo), d = lo + gr * (hi - lo), fc = f(c), fd = f(d);
        while (hi - lo > 1e-2) { if (fc < fd) { hi = d; d = c; fd = fc; c = hi - gr * (hi - lo); fc = f(c); } else { lo = c; c = d; fc = fd; d = lo + gr * (hi - lo); fd = f(d); } }
        return fc < fd ? [fc, Math.exp(c)] : [fd, Math.exp(d)];
      };
      let [bestL, a] = full(cur, a0), ba = a;
      if (report) report(best, 0, bestL);
      T0 *= bestL; T1 *= bestL;
      const t0 = performance.now(); // on slow machines the schedule follows the clock, so it still cools down in time
      for (let rd = 0, u = 0; rd < rounds && u < 1 && free.length; rd++) {
        for (let i = 0; i < batch; i++) {
          const j = i + Math.floor(r() * (n - i)), q = idx[i]; idx[i] = idx[j]; idx[j] = q;
          Xb.set(X.subarray(idx[i] * D, (idx[i] + 1) * D), i * D); yb[i] = y[idx[i]];
        }
        const T = T0 * Math.pow(T1 / T0, Math.min(1, Math.max(u, rounds > 1 ? rd / (rounds - 1) : 1)));
        logits(Xb, batch, cur, z);
        let L = ce(batch, z, yb, a, Z), fresh = true;
        for (let st = 0; st < steps; st++) {
          if (fresh) {
            g1.fill(0); bias.fill(0);
            for (let i = 0; i < batch; i++) {
              const o = i * K;
              for (let k = 0; k < D; k++) { const f = Xb[i * D + k], q = k * K; for (let j = 0; j < K; j++) g1[q + j] += f * Z[o + j]; }
              for (let j = 0; j < K; j++) bias[j] += Z[o + j] / batch;
            }
            for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < K; j++) s += R[i * K + j] * bias[j]; g2[i] = s; g1[i] = g1[i] / batch - s; }
            fresh = false;
          }
          const beta = Math.exp(-5 * r()), lam = 0.7 * Math.pow(6, r()), size = Math.min(free.length, 1 + Math.floor(free.length * r() * r())), sweeps = 2 + Math.floor(r() * 8), Tp = T * Math.pow(10, 1.5 * r() - 0.5);
          for (let i = 0; i < size; i++) { const j = i + Math.floor(r() * (free.length - i)), q = free[i]; free[i] = free[j]; free[j] = q; }
          nx.set(cur);
          for (let i = 0; i < N; i++) gl[i] = g1[i] + beta * g2[i];
          let changed = false;
          for (let s = 0; s < sweeps; s++) for (let q = 0; q < size; q++) {
            const k = free[q], o0 = nx[k] * K;
            for (let i = 0; i < K; i++) {
              const row = (k * K + i) * N + k * K;
              let h = gl[k * K + i];
              for (let j = 0; j < K; j++) h -= lam * a * C[o0 + j] * (G[row + j] + beta * S[row + j]);
              v[i] = h;
            }
            let lo = Infinity, m = 0;
            for (let c = 0; c < M; c++) {
              let h = 0;
              for (let i = 0; i < K; i++) h += v[i] * C[c * K + i];
              e[c] = a * h + lam * a * a * (qG[k * M + c] + beta * qS[k * M + c]);
              if (e[c] < lo) lo = e[c], m = c;
            }
            if (s < sweeps - 1) m = draw(e, lo, Tp, r, m);
            if (m === nx[k]) continue;
            for (let j = 0; j < K; j++) { const c = lam * a * (C[m * K + j] - C[o0 + j]), row = (k * K + j) * N; for (let i = 0; i < N; i++) gl[i] += c * (G[row + i] + beta * S[row + i]); }
            nx[k] = m;
          }
          for (const k of free) if (nx[k] !== cur[k]) { changed = true; break; }
          if (!changed) nx[free[0]] = Math.floor(r() * M);
          z2.set(z);
          for (let k = 0; k < D; k++) {
            if (nx[k] === cur[k]) continue;
            for (let j = 0; j < K; j++) dc[j] = C[nx[k] * K + j] - C[cur[k] * K + j];
            for (let i = 0; i < batch; i++) { const f = Xb[i * D + k], o = i * K; for (let j = 0; j < K; j++) z2[o + j] += f * dc[j]; }
          }
          const L2 = ce(batch, z2, yb, a, null);
          if (L2 < L || r() < Math.exp((L - L2) / T)) { cur.set(nx); [z, z2] = [z2, z]; L = ce(batch, z, yb, a, Z); fresh = true; }
        }
        const [F, fa] = full(cur, a);
        a = fa;
        if (F < bestL) { bestL = F; ba = fa; best = cur.slice(); }
        u = (performance.now() - t0) / ms;
        if (report) report(best, Math.min(1, Math.max(u, (rd + 1) / rounds)), bestL);
      }
      return { ce: bestL, x: best, a: ba };
    }
  }

  function draw(e, lo, T, r, fallback) {
    let s = 0;
    for (let a = 0; a < M; a++) { const q = (lo - e[a]) / T; s += e[a] = q < -40 ? 0 : Math.exp(q); }
    let u = r() * s;
    for (let a = 0; a < M; a++) if ((u -= e[a]) <= 0) return a;
    return fallback;
  }

  // One file: header-free, little endian. See make_data.py for the layout.
  function unpack(buf, meta) {
    const f32 = q => new Float32Array(buf, meta[q].at, meta[q].n), f = q => {
      const i = new Int16Array(buf, meta[q].at, meta[q].n), s = f32("scale"), o = new Float32Array(i.length);
      for (let k = 0; k < i.length; k++) o[k] = i[k] * s[k % D];
      return o;
    };
    const u8 = q => new Uint8Array(buf, meta[q].at, meta[q].n);
    return { model: { G: f32("G"), R: f32("R"), Z: f32("Z"), W0: f32("W0") }, X: f("X"), y: u8("y"), V: f("V"), v: u8("v"), img: u8("img") };
  }

  const program = key => `from numpy import*\nd=gradient\np=argmin([*b"${key}"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])`;
  root.Keys = { D, K, M, CHARS, Search, accuracy, features, predict, keyWeights, unpack, program };
})(typeof self !== "undefined" ? self : globalThis);

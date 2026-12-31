"use strict";
{
const $ = q => document.getElementById(q), { D, CHARS } = Keys;
const T = {
  en: {
    h1: "Your name can read handwritten digits", lead: "Type it in. Your browser builds a tiny classifier around your words. Your words stay as they are. The search picks the other characters, and this string is all the program ever learns.",
    go: "Build it", stop: "Building…", ph: "your name", accnote: "of 10,000 handwritten digits it never saw, read correctly", h2draw: "Now write a digit", draw: "The string above reads it. Your handwriting differs from the training digits, so expect more mistakes than the score suggests.", clear: "Clear",
    h2code: "The whole program is 154 bytes", code: "Put a 28×28 image in X and the answer is in p. It needs only Python and 64-bit NumPy.", post: "Post on X", save: "Save image", copy: "Copy code", link: "Copy link", copied: "Copied", private: "Everything runs in your browser. Your words leave it only if you share the link, the image or the post.",
    h2why: "Longer words leave less room", why: "Each of the 57 characters is raised to ten powers that overflow 64-bit integers, which gives ten weights that look random. The search looks for characters whose weights happen to work together. Every character your words occupy is one it can’t choose.",
    bits: (p, f, b) => `“${p}” leaves ${f} free characters, about ${b} bits of choice.`, paper: "The paper: why classifiers from short keys work", plot: "Dots: 132 random English snippets. Ring: your words.", x: "characters in your words", credit: "",
    bad: c => `“${c}” can’t be used. Please use plain English letters, digits and symbols (no " or \\).`, empty: "Type at least one character.", load: "Loading 3.7 MB…", fail: "The data couldn’t be loaded. Please reload the page.", ready: "", place: "Trying every position for your words…", polish: "Choosing the other characters…", done: s => `Done in ${s} seconds.`, shared: "Someone sent you this one. Try your own name.",
    tweet: (p, a) => `This string says "${p}".\n\nIt also reads handwritten digits: ${a}% correct.\n\nThe string is the whole model. Make one from your name:`, card1: p => `This string says “${p}”.`, card2: "It also reads handwritten digits.", card3: a => `${a}% correct on 10,000 digits it never saw`,
    board: (k) => `The key: ${k}` },
  ja: {
    h1: "あなたの名前が、手書き数字を読みます", lead: "入力した言葉を入れたまま、小さな分類器をブラウザの中で作ります。言葉はそのままで、まわりの文字だけを探します。このプログラムが学習するのは、この文字列だけです。",
    go: "作る", stop: "探しています…", ph: "your name", accnote: "探索に使っていない手書き数字1万枚の正解率", h2draw: "数字を書いてみてください", draw: "上の文字列が読みます。学習に使った数字とは書きぐせが違うので、表示の正解率よりは間違えます。", clear: "消す",
    h2code: "プログラム全体で154バイト", code: "X に 28×28 の画像を入れると、p に答えが入ります。必要なのは Python と64ビットの NumPy だけです。", post: "X に投稿", save: "画像を保存", copy: "コードをコピー", link: "リンクをコピー", copied: "コピーしました", private: "計算はすべてブラウザの中で行います。リンク・画像・投稿を共有しない限り、入力した言葉は外に出ません。",
    h2why: "言葉が長いほど、余地が減ります", why: "57文字のそれぞれを11〜20乗すると、64ビット整数からあふれて、乱数のような重みが10個できます。その中から、うまくかみ合う文字の組を探しています。入力した言葉が占める文字は、選べません。",
    bits: (p, f, b) => `「${p}」のあとに残るのは${f}文字、選べる情報量は約${b}ビットです。`, paper: "論文：短い鍵から作る分類器は、なぜうまくいくのか（英語）", plot: "点：無作為に作った英語の断片132個。輪：入力した言葉。", x: "言葉の文字数", credit: "",
    bad: c => `「${c}」は使えません。半角の英数字と記号で入力してください（" と \\ は除く）。`, empty: "1文字以上入れてください。", load: "データを読み込んでいます（3.7 MB）…", fail: "データを読み込めませんでした。ページを再読み込みしてください。", ready: "", place: "言葉を置く位置を、すべて試しています…", polish: "まわりの文字を選んでいます…", done: s => `${s}秒でできました。`, shared: "共有された文字列です。自分の名前でも作れます。",
    tweet: (p, a) => `この文字列には「${p}」と書いてあります。\n\nそして、手書き数字を読みます。正解率${a}%。\n\nこの文字列がモデルのすべてです。名前を入れると作れます：`, card1: p => `「${p}」と書いてある文字列が、`, card2: "手書き数字を読みます。", card3: a => `使っていない手書き数字1万枚で、正解率${a}%`,
    board: (k) => `鍵：${k}` },
};
const PLACE = 3000, POLISH = 4500; // milliseconds
const TRY = ["I am not a robot", "trust me bro", "hello, world", "Attention is all you need"];
let lang = "en", L = T[lang];
let cur = { key: "SI am not a robotZtB5Oyyt8Ydf}sgen[DvGIF0u -zG~qQH_];ouzP", at: 1, phrase: "I am not a robot", acc: null };
let data = null, curve = [], workers = [], run = 0, busy = false, msg = () => L.load, pending = null, ink = false;

const cells = Array.from({ length: D }, () => $("board").appendChild(document.createElement("i")));
const tiles = Array.from({ length: 20 }, () => { const d = $("wall").appendChild(document.createElement("div")), c = d.appendChild(document.createElement("canvas")); c.width = c.height = 28; return { d, c, t: d.appendChild(document.createElement("div")) }; });

function show(k) { // draw one key everywhere it appears
  cur = k;
  for (let i = 0; i < D; i++) {
    const c = cells[i], ch = k.key[i];
    if (c.textContent !== ch) { c.textContent = ch; c.classList.remove("f"); void c.offsetWidth; c.classList.add("f"); }
    c.classList.toggle("me", i >= k.at && i < k.at + k.phrase.length);
  }
  if (!data) return;
  k.acc = 100 * Keys.accuracy(k.key, data.V, data.v);
  $("acc").textContent = k.acc.toFixed(1) + "%";
  const W = Keys.keyWeights(k.key);
  tiles.forEach((t, i) => { const p = Keys.predict(W, data.V, i); t.t.textContent = p; t.t.className = p === data.v[i] ? "" : "no"; });
}
const mark = (el, k) => { const [a, b] = [k.at, k.at + k.phrase.length], src = Keys.program(k.key), o = src.indexOf('b"') + 2, m = document.createElement("mark"); m.textContent = src.slice(o + a, o + b); el.replaceChildren(src.slice(0, o + a), m, src.slice(o + b)); };

function settle() { // the parts that change only when a key is final
  mark($("code"), cur);
  $("board").setAttribute("aria-label", L.board(cur.key));
  const free = D - cur.phrase.length;
  $("bits").textContent = L.bits(cur.phrase, free, Math.round(free * Math.log2(CHARS.length)));
  plot(); read();
}
function words() {
  L = T[lang]; document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = L[e.dataset.t]; });
  for (const q of ["clear", "post", "save", "copy", "link"]) $(q).textContent = L[q];
  $("go").textContent = busy ? L.stop : L.go; $("phrase").placeholder = L.ph; $("phrase").setAttribute("aria-label", L.ph); $("say").textContent = msg();
  $("en").setAttribute("aria-pressed", lang === "en"); $("ja").setAttribute("aria-pressed", lang === "ja");
  const c = document.querySelector("[data-t=credit]"), a = (h, t) => { const e = document.createElement("a"); e.href = h; e.textContent = t; e.style.color = "#fff"; return e; };
  const orig = a("https://x.com/MilesCranmer/status/2137236204248764563", lang === "ja" ? "Miles Cranmer さんの154バイトの分類器" : "Miles Cranmer’s 154-byte classifier");
  const me = a("https://x.com/jax_gen", "Gendo Kumoi"), code = a("https://github.com/moiku/short-key-classifiers", "GitHub");
  c.replaceChildren(...(lang === "ja" ? ["もとのプログラム：", orig, "。ページと論文：", me, "。コード：", code, "。手書き数字：MNIST（LeCun, Cortes, Burges）。"] : ["The program is ", orig, ". Page and paper by ", me, ". Code on ", code, ". Digits: MNIST (LeCun, Cortes, Burges)."]));
  settle();
}

function plot() {
  const s = $("plot"), W = s.clientWidth || 400, H = 300, x = n => 44 + (W - 60) * n / 34, y = a => 12 + (H - 60) * (100 - a) / 45, N = (t, a, txt) => { const e = document.createElementNS("http://www.w3.org/2000/svg", t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; s.append(e); };
  s.replaceChildren(); s.setAttribute("aria-label", L.plot);
  for (const a of [60, 70, 80, 90, 100]) { N("line", { x1: 44, x2: W - 10, y1: y(a), y2: y(a), stroke: "#d9deef" }); N("text", { x: 0, y: y(a) + 5 }, a + "%"); }
  for (const n of [1, 10, 20, 30]) N("text", { x: x(n), y: H - 24, "text-anchor": "middle" }, n);
  N("text", { x: W / 2 + 15, y: H - 2, "text-anchor": "middle" }, L.x);
  for (const [n, a] of curve) N("circle", { cx: x(n), cy: y(a), r: 3.5, fill: "#1537d1", "fill-opacity": .35 });
  if (cur.acc != null) N("circle", { cx: x(cur.phrase.length), cy: y(Math.max(55, cur.acc)), r: 9, fill: "none", stroke: "#ff5a3c", "stroke-width": 4 });
}

// --- search -------------------------------------------------------------------------------------------------------
function start(phrase) {
  const id = ++run, t0 = performance.now(), places = Array.from({ length: D - phrase.length + 1 }, (_, i) => i), found = [];
  busy = true; $("go").disabled = true; $("go").textContent = L.stop; msg = () => L.place; $("say").textContent = msg();
  const at0 = Math.floor(places.length / 2), r = () => CHARS[Math.floor(Math.random() * CHARS.length)];
  pending = { key: Array.from({ length: at0 }, r).join("") + phrase + Array.from({ length: D - at0 - phrase.length }, r).join(""), at: at0, phrase };
  let bestD = Infinity, best = null, left = 0, asked = 0, pace = 0;
  for (let i = places.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [places[i], places[j]] = [places[j], places[i]]; }
  const total = places.length, bar = v => { $("bar").firstChild.style.width = 100 * v + "%"; };
  bar(0);
  const next = w => { // every position once, but no longer than PLACE ms
    if (performance.now() - t0 > PLACE) places.length = 0;
    const s = places.shift();
    if (s != null) { asked++; w.postMessage({ do: "place", run: id, phrase, start: s, sweeps: 240, seed: 1000 + s }); }
  };
  for (const w of workers) {
    w.u = 0;
    w.onmessage = ({ data: m }) => {
      if (m.run !== id) return;
      flush(); // timers sleep in a background tab, messages do not
      if (m.do === "placed") {
        found.push(m); pace += m.ms; bar(0.35 * Math.max(found.length / total, Math.min(1, (performance.now() - t0) / PLACE)));
        if (m.D < bestD) { bestD = m.D; pending = { key: m.key, at: m.start, phrase }; }
        next(w);
        if (found.length < asked) return;
        msg = () => L.polish; $("say").textContent = msg();
        found.sort((a, b) => a.D - b.D);
        const sweeps = Math.round(Math.min(2500, Math.max(300, 240 * 1500 * found.length / pace))); // about 1.5 s
        left = workers.length;
        workers.forEach((q, i) => q.postMessage({ do: "polish", run: id, phrase, start: found[i % Math.min(5, found.length)].start, sweeps, rounds: 24, steps: 120, ms: POLISH, seed: 1 + i }));
        return;
      }
      if (m.u) w.u = m.u;
      if (m.ce != null && (!best || m.ce < best.ce)) { best = { key: m.key, at: m.start, phrase, ce: m.ce }; pending = best; }
      if (m.do === "done") {
        left--; w.u = 1;
        if (!left) { // the key with the lowest loss on the search images, never chosen by the accuracy shown
          pending = null; show(best); bar(1); busy = false; $("go").disabled = false; $("go").textContent = L.go;
          const s = ((performance.now() - t0) / 1000).toFixed(1); msg = () => L.done(s); $("say").textContent = msg();
          history.replaceState(null, "", "#" + hash()); settle();
          return;
        }
      }
      bar(0.35 + 0.65 * workers.reduce((a, q) => a + (q.u || 0), 0) / workers.length);
    };
    next(w);
  }
}
const hash = () => new URLSearchParams({ k: cur.key, a: cur.at, n: cur.phrase.length }).toString();
function fromHash() {
  const q = new URLSearchParams(location.hash.slice(1)), k = q.get("k"), a = +q.get("a"), n = +q.get("n");
  return k && k.length === D && Array.from(k).every(c => CHARS.includes(c)) && Number.isInteger(a) && Number.isInteger(n) && a >= 0 && n > 0 && a + n <= D ? { key: k, at: a, phrase: k.slice(a, a + n) } : null;
}
let shown = 0;
function flush() { if (pending && performance.now() - shown > 85) { const k = pending; pending = null; shown = performance.now(); show(k); } }
setInterval(flush, 90);

$("form").onsubmit = e => {
  e.preventDefault();
  if (busy || !data) return;
  const p = $("phrase").value.normalize("NFKC").replace(/[‘’]/g, "'").trim(), bad = Array.from(p).find(c => !CHARS.includes(c));
  msg = () => bad ? L.bad(bad) : L.empty;
  if (bad || !p) { $("say").textContent = msg(); return; }
  start(p.slice(0, 32));
};
for (const p of TRY) { const b = document.createElement("button"); b.type = "button"; b.textContent = p; b.onclick = () => { $("phrase").value = p; $("form").requestSubmit(); }; $("try").append(b); }
$("en").onclick = () => { lang = "en"; words(); }; $("ja").onclick = () => { lang = "ja"; words(); };

// --- drawing ------------------------------------------------------------------------------------------------------
const pad = $("pad"), g = pad.getContext("2d", { willReadFrequently: true });
g.lineWidth = 24; g.lineCap = g.lineJoin = "round"; g.strokeStyle = "#0c1026";
const pos = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; };
let last = null;
pad.onpointerdown = e => { pad.setPointerCapture(e.pointerId); last = pos(e); ink = true; g.beginPath(); g.moveTo(...last); g.lineTo(last[0] + .1, last[1]); g.stroke(); };
pad.onpointermove = e => { if (!last) return; const p = pos(e); g.beginPath(); g.moveTo(...last); g.lineTo(...p); g.stroke(); last = p; read(); };
pad.onpointerup = pad.onpointercancel = () => { last = null; read(); };
$("clear").onclick = () => { g.clearRect(0, 0, 280, 280); ink = false; read(); };
function digit(a) { // as MNIST: longer side 20 pixels, centre of mass in the middle of 28x28
  let x0 = 280, x1 = 0, y0 = 280, y1 = 0, s = 0, cx = 0, cy = 0;
  for (let y = 0; y < 280; y++) for (let x = 0; x < 280; x++) { const v = a[(y * 280 + x) * 4 + 3]; if (v) { s += v; cx += v * (x + .5); cy += v * (y + .5); x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); } }
  if (!s) return null;
  const f = Math.max(x1 - x0, y1 - y0) / 20, X = new Float64Array(784), q = 6;
  cx /= s; cy /= s;
  for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) {
    let t = 0;
    for (let u = 0; u < q; u++) for (let v = 0; v < q; v++) { const y = Math.floor((i + (u + .5) / q - 14) * f + cy), x = Math.floor((j + (v + .5) / q - 14) * f + cx); if (x >= 0 && y >= 0 && x < 280 && y < 280) t += a[(y * 280 + x) * 4 + 3]; }
    X[i * 28 + j] = Math.round(t / (q * q));
  }
  return X;
}
function read() {
  const X = ink ? digit(g.getImageData(0, 0, 280, 280).data) : null;
  $("ans").textContent = X ? Keys.predict(Keys.keyWeights(cur.key), Keys.features(X), 0) : "?";
}

// --- sharing ------------------------------------------------------------------------------------------------------
const url = () => location.href.split("#")[0] + "#" + hash();
const flash = async (id, text) => { try { await navigator.clipboard.writeText(text); $(id).textContent = L.copied; setTimeout(() => { $(id).textContent = L[id]; }, 1500); } catch { msg = () => text; $("say").textContent = text; } };
$("copy").onclick = () => flash("copy", Keys.program(cur.key));
$("link").onclick = () => flash("link", url());
$("post").onclick = () => { if (cur.acc != null) window.open("https://twitter.com/intent/tweet?" + new URLSearchParams({ text: L.tweet(cur.phrase, cur.acc.toFixed(1)), url: url() }), "_blank", "noopener"); };
$("save").onclick = () => { if (cur.acc == null) return; card().toBlob(b => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "my-key.png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }); };
function card() {
  const c = document.createElement("canvas"), x = c.getContext("2d"), sans = '"Helvetica Neue",Helvetica,Arial,"Hiragino Sans","Noto Sans JP",sans-serif';
  c.width = 1600; c.height = 900;
  x.fillStyle = "#1537d1"; x.fillRect(0, 0, 1600, 900);
  x.fillStyle = "#fff"; x.textBaseline = "alphabetic";
  let s = 68; const l1 = L.card1(cur.phrase);
  do x.font = `700 ${s}px ${sans}`; while (x.measureText(l1).width > 1440 && --s > 30);
  x.fillText(l1, 80, 130); x.fillText(L.card2, 80, 130 + s * 1.2);
  x.fillStyle = "#0b1a5e"; x.beginPath(); x.roundRect(80, 262, 1440, 322, 18); x.fill();
  x.textAlign = "center"; x.font = '600 46px Menlo,Consolas,monospace';
  for (let i = 0; i < D; i++) {
    const w = 69, h = 92, X = 104 + (i % 19) * 73.6, Y = 280 + Math.floor(i / 19) * 97, me = i >= cur.at && i < cur.at + cur.phrase.length;
    x.fillStyle = me ? "#fff" : "#0c1026"; x.beginPath(); x.roundRect(X, Y, w, h, 7); x.fill();
    x.fillStyle = me ? "#1537d1" : "#fff"; x.fillText(cur.key[i], X + w / 2, Y + 62);
  }
  x.imageSmoothingEnabled = false;
  tiles.slice(0, 15).forEach((t, i) => { const X = 80 + i * 96.9; x.drawImage(t.c, X, 616, 83, 83); x.font = `700 28px ${sans}`; if (t.t.className) { x.fillStyle = "#ff5a3c"; x.fillRect(X + 20, 707, 43, 36); } x.fillStyle = t.t.className ? "#0c1026" : "#fff"; x.fillText(t.t.textContent, X + 41, 735); });
  x.textAlign = "left"; x.fillStyle = "#fff"; x.font = `700 44px ${sans}`; x.fillText(L.card3(cur.acc.toFixed(1)), 80, 822);
  x.font = `400 24px ${sans}`; x.fillText(location.host + location.pathname.replace(/index\.html$/, ""), 80, 864);
  return c;
}
window.keyCard = card; // for checking the image

// --- start --------------------------------------------------------------------------------------------------------
const given = fromHash();
if (given) cur = given;
show(cur); words();
const ro = new ResizeObserver(plot); ro.observe($("plot"));
(async () => {
  try {
    const get = async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r; };
    const [meta, buf, txt] = await Promise.all([get("data/meta.json").then(r => r.json()), get("data/model.bin").then(r => r.arrayBuffer()), get("curve.txt").then(r => r.text())]);
    curve = txt.trim().split("\n").map(l => l.split(" ").slice(0, 2).map(Number));
    data = Keys.unpack(buf, meta);
    tiles.forEach((t, i) => { const q = t.c.getContext("2d"), im = q.createImageData(28, 28); for (let p = 0; p < 784; p++) { const v = 255 - data.img[i * 784 + p]; im.data.set([v, v, v, 255], p * 4); } q.putImageData(im, 0, 0); });
    show(cur); settle();
    workers = Array.from({ length: Math.min(8, Math.max(2, (navigator.hardwareConcurrency || 4) - 1)) }, () => new Worker("worker.js"));
    await Promise.all(workers.map(w => new Promise((ok, no) => { w.onmessage = ok; w.onerror = no; w.postMessage({ do: "init", buf, meta }); })));
    $("go").disabled = false; msg = () => given ? L.shared : L.ready; $("say").textContent = msg();
  } catch (e) { console.error(e); msg = () => L.fail; $("say").textContent = msg(); }
})();
}

// NeuralNet From Scratch: frontend. Vanilla JS, charts drawn by hand on <canvas>.
const $ = (id) => document.getElementById(id);
const COLORS = ["#58a6ff", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#e3b341"];

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab, .panel").forEach((el) => el.classList.remove("active"));
  btn.classList.add("active");
  $(btn.dataset.tab).classList.add("active");
  if (btn.dataset.tab === "grad" && !flowLoaded) loadFlow();
}));

// ---------- canvas helpers ----------
// Scale the backing store for sharp lines on HiDPI screens; draw in CSS-pixel units.
function ctx2d(canvas) {
  if (!canvas.dataset.w) {
    canvas.dataset.w = canvas.width; canvas.dataset.h = canvas.height;
    const dpr = window.devicePixelRatio || 1;
    canvas.width *= dpr; canvas.height *= dpr;
    canvas.getContext("2d").scale(dpr, dpr);
  }
  const ctx = canvas.getContext("2d");
  const w = +canvas.dataset.w, h = +canvas.dataset.h;
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const fmt = (v) => (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0)) ? v.toExponential(0) : +v.toFixed(2);

// series: [{label, color, data: [y or null], dash}]; opts: {logY, yMin, yMax, vline, xLabel}
function lineChart(canvas, series, opts = {}) {
  const { ctx, w, h } = ctx2d(canvas);
  const pad = { l: 52, r: 14, t: 14, b: 40 };
  const tf = opts.logY ? (v) => Math.log10(v) : (v) => v;
  const vals = series.flatMap((s) => s.data).filter((v) => v != null && (!opts.logY || v > 0)).map(tf);
  if (!vals.length) return;
  let yMin = opts.yMin ?? Math.min(...vals), yMax = opts.yMax ?? Math.max(...vals);
  if (yMax - yMin < 1e-9) { yMax += 1; yMin -= 1; }
  const n = Math.max(...series.map((s) => s.data.length));
  const X = (i) => pad.l + (i / Math.max(n - 1, 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (tf(v) - yMin) / (yMax - yMin)) * (h - pad.t - pad.b);
  // grid + y ticks
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#8b949e"; ctx.strokeStyle = "#21262d";
  for (let k = 0; k <= 4; k++) {
    const tv = yMin + (k / 4) * (yMax - yMin), y = pad.t + (1 - k / 4) * (h - pad.t - pad.b);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(fmt(opts.logY ? 10 ** tv : tv), 4, y + 4);
  }
  ctx.fillText(opts.xLabel || "epoch", w / 2 - 20, h - 8);
  ctx.fillText("1", pad.l, h - pad.b + 14); ctx.fillText(String(n), w - pad.r - 18, h - pad.b + 14);
  if (opts.vline != null) {  // e.g. where free-running generation starts
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "#8b949e";
    ctx.beginPath(); ctx.moveTo(X(opts.vline), pad.t); ctx.lineTo(X(opts.vline), h - pad.b); ctx.stroke();
    ctx.setLineDash([]);
  }
  series.forEach((s, si) => {
    ctx.strokeStyle = s.color || COLORS[si % COLORS.length]; ctx.lineWidth = 2;
    ctx.setLineDash(s.dash ? [5, 4] : []);
    ctx.beginPath();
    let pen = false;
    s.data.forEach((v, i) => {
      if (v == null || (opts.logY && v <= 0)) { pen = false; return; }
      pen ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)); pen = true;
    });
    ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
    // legend
    ctx.fillStyle = ctx.strokeStyle; ctx.fillRect(pad.l + 8, pad.t + 6 + si * 16, 10, 3);
    ctx.fillStyle = "#e6edf3"; ctx.fillText(s.label, pad.l + 24, pad.t + 11 + si * 16);
  });
}

// Decision-boundary heatmap: each grid cell coloured by predicted class, alpha by confidence.
function drawBoundary(canvas, g, points) {
  const { ctx, w, h } = ctx2d(canvas);
  const X = (x) => ((x - g.xmin) / (g.xmax - g.xmin)) * w;
  const Y = (y) => h - ((y - g.ymin) / (g.ymax - g.ymin)) * h;
  const cw = w / g.res, ch = h / g.res;
  for (let r = 0; r < g.res; r++) for (let c = 0; c < g.res; c++) {
    const k = r * g.res + c;
    ctx.globalAlpha = 0.12 + 0.45 * g.conf[k] ** 2;
    ctx.fillStyle = COLORS[g.cls[k]];
    ctx.fillRect(c * cw, h - (r + 1) * ch, cw + 0.5, ch + 0.5);  // row 0 = bottom (ymin)
  }
  ctx.globalAlpha = 1;
  for (const [x, y, label] of points) {
    ctx.beginPath(); ctx.arc(X(x), Y(y), 3.2, 0, 2 * Math.PI);
    ctx.fillStyle = COLORS[label]; ctx.fill(); ctx.strokeStyle = "#0d1117"; ctx.stroke();
  }
}

// Open an SSE stream; calls onMsg for each epoch and onDone once. Closes itself.
function trainStream(url, button, { onStart, onMsg, onDone }) {
  button.disabled = true;
  const es = new EventSource(url);
  es.addEventListener("start", (e) => onStart(JSON.parse(e.data)));
  es.addEventListener("message", (e) => onMsg(JSON.parse(e.data)));
  es.addEventListener("done", (e) => { es.close(); button.disabled = false; onDone(JSON.parse(e.data)); });
  // Without close(), EventSource would auto-reconnect and start training again.
  es.onerror = () => { es.close(); button.disabled = false; };
}

const qs = (obj) => new URLSearchParams(obj).toString();

// ---------- FNN Playground ----------
$("f-train").addEventListener("click", () => {
  const params = { dataset: $("f-dataset").value, hidden: $("f-hidden").value, activation: $("f-act").value,
    optimizer: $("f-opt").value, lr: $("f-lr").value, epochs: $("f-epochs").value,
    batch_size: $("f-batch").value, noise: $("f-noise").value };
  const hist = { loss: [], train: [], val: [] };
  let points = [];
  const redraw = () => lineChart($("f-chart"), [
    { label: "loss", data: hist.loss }, { label: "train acc", data: hist.train },
    { label: "val acc", data: hist.val, dash: true }], { yMin: 0, yMax: Math.max(1, ...hist.loss) });
  trainStream(`/api/fnn/train?${qs(params)}`, $("f-train"), {
    onStart: (d) => { points = d.points; $("f-stats").textContent = `Training ${d.params} parameters...`; },
    onMsg: (m) => {
      hist.loss.push(m.loss); hist.train.push(m.train_acc); hist.val.push(m.val_acc);
      redraw();
      if (m.grid) drawBoundary($("f-boundary"), m.grid, points);
      $("f-stats").textContent = `epoch ${m.epoch}  loss ${m.loss.toFixed(4)}  train ${(100 * m.train_acc).toFixed(1)}%  val ${(100 * m.val_acc).toFixed(1)}%`;
    },
    onDone: (m) => {
      $("f-stats").textContent = `Done in ${m.seconds}s. Final loss ${m.loss.toFixed(4)}, train ${(100 * m.train_acc).toFixed(1)}%, val ${(100 * m.val_acc).toFixed(1)}%`;
      fetch("/api/fnn/boundary?resolution=80").then((r) => r.json()).then((g) => drawBoundary($("f-boundary"), g, points));
    },
  });
});

// ---------- Sequence Lab ----------
$("s-task").addEventListener("change", () => {
  const sine = $("s-task").value === "sine";
  $("sine-card").classList.toggle("hidden", !sine);
  $("char-card").classList.toggle("hidden", sine);
  $("s-hidden").value = sine ? 32 : 64;
  $("s-epochs").value = sine ? 20 : 15;
});
$("s-temp").addEventListener("input", () => { $("s-temp-v").textContent = $("s-temp").value; });

$("s-train").addEventListener("click", () => {
  const task = $("s-task").value;
  const params = { task, cell: $("s-cell").value, hidden: $("s-hidden").value, lr: $("s-lr").value,
    epochs: $("s-epochs").value, seq_len: $("s-len").value, clip: $("s-clip").value };
  const losses = [];
  trainStream(`/api/seq/train?${qs(params)}`, $("s-train"), {
    onStart: (d) => { $("s-stats").textContent = `Training ${d.params} parameters...`; },
    onMsg: (m) => {
      losses.push(m.loss);
      lineChart($("s-chart"), [{ label: task === "sine" ? "MSE" : "cross-entropy", data: losses }], { logY: task === "sine" });
      $("s-stats").textContent = `epoch ${m.epoch}  loss ${m.loss.toFixed(5)}` +
        (m.perplexity ? `  perplexity ${m.perplexity.toFixed(2)}` : `  grad norm ${m.grad_norm.toFixed(3)}`);
      if (m.sample) $("s-text").textContent = `[epoch ${m.epoch} sample, T=0.7]\n${m.sample}`;
    },
    onDone: (m) => {
      $("s-stats").textContent = `Done in ${m.seconds}s. Final loss ${m.loss.toFixed(5)}`;
      if (task === "sine") loadSine(); else sampleText();
    },
  });
});

async function loadSine() {
  const d = await (await fetch("/api/seq/sine")).json();
  lineChart($("s-sine"), [
    { label: "actual", data: d.actual, color: "#8b949e" },
    { label: `one-step (MSE ${d.one_step_mse.toExponential(1)})`, data: d.one_step },
    { label: `free-running (MSE ${d.free_run_mse.toExponential(1)})`, data: d.generated, color: "#f0883e" }],
    { vline: d.warmup, xLabel: "time step" });
}

async function sampleText() {
  const q = qs({ temperature: $("s-temp").value, prime: $("s-prime").value, length: 400 });
  const r = await fetch(`/api/seq/sample?${q}`);
  $("s-text").textContent = r.ok ? (await r.json()).text : "Train a char model first.";
}
$("s-sample").addEventListener("click", sampleText);

// ---------- Gradient Check ----------
$("g-run").addEventListener("click", async () => {
  $("g-run").disabled = true;
  const d = await (await fetch("/api/gradcheck")).json();
  $("g-run").disabled = false;
  const rows = d.results.map((r) => {
    const params = Object.entries(r.per_param).map(([k, v]) => `${k}: ${v.toExponential(1)}`).join(", ");
    return `<tr><td>${r.name}</td><td class="num">${r.max_rel_error.toExponential(2)}</td>
      <td class="${r.passed ? "pass" : "fail"}">${r.passed ? "PASS" : "FAIL"}</td><td class="num hint">${params}</td></tr>`;
  }).join("");
  $("g-table").innerHTML = `<table><tr><th>Model</th><th>Max rel. error</th><th></th><th>Per parameter</th></tr>${rows}</table>
    <p class="hint">Ran in ${d.seconds}s.</p>`;
});

let flowLoaded = false;
async function loadFlow() {
  flowLoaded = true;
  const d = await (await fetch("/api/gradient-flow")).json();
  lineChart($("g-flow"), Object.entries(d).map(([label, data], i) => ({ label, data, dash: label.startsWith("LSTM") })),
    { logY: true, xLabel: "time step t (loss at the last step)" });
}

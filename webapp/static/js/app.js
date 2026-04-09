/**
 * Dropzone + prediction + statistics page
 */

function setupDropzone(zoneId, inputId, resultId, kind) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const result = document.getElementById(resultId);
  if (!zone || !input || !result) return;

  const endpoint = zone.dataset.endpoint;

  zone.addEventListener("click", () => input.click());

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) uploadFile(f, endpoint, result, kind);
  });

  input.addEventListener("change", () => {
    const f = input.files && input.files[0];
    if (f) uploadFile(f, endpoint, result, kind);
  });
}

function uploadFile(file, endpoint, resultEl, kind) {
  resultEl.classList.remove("hidden");
  resultEl.innerHTML = "<p class=\"muted\">Running inference…</p>";

  const fd = new FormData();
  fd.append("file", file);

  fetch(endpoint, { method: "POST", body: fd })
    .then((r) => r.json().then((data) => ({ ok: r.ok, status: r.status, data })))
    .then(({ ok, status, data }) => {
      if (!ok) {
        const detail = data.detail;
        const msg =
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
              : detail
                ? JSON.stringify(detail)
                : "Request failed (" + status + ")";
        resultEl.innerHTML = "<p class=\"err\">" + escapeHtml(msg) + "</p>";
        return;
      }
      renderPrediction(resultEl, data, kind);
    })
    .catch((e) => {
      resultEl.innerHTML = "<p class=\"err\">Network error: " + String(e) + "</p>";
    });
}

function renderPrediction(el, d, kind) {
  const isTumor = d.predicted_class === 1;
  const labelClass = isTumor ? "tumor" : "ok";

  el.innerHTML = `
    <div class="result-grid">
      <div>
        <p class="result-label">Prediction (${kind === "hybrid" ? "Hybrid QML" : "Classical CNN"})</p>
        <p class="result-main ${labelClass}">${escapeHtml(d.predicted_label)}</p>
        <p class="muted">Confidence: <strong>${(d.confidence * 100).toFixed(2)}%</strong></p>
        ${d.device ? `<p class="muted">Device: <code>${escapeHtml(d.device)}</code></p>` : ""}
      </div>
      <div>
        <p class="result-label">Class probabilities</p>
        <div class="bar-row">
          <div class="bar-label"><span>No tumor</span><span>${(d.no_tumor_prob * 100).toFixed(1)}%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${d.no_tumor_prob * 100}%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-label"><span>Pituitary tumor</span><span>${(d.tumor_prob * 100).toFixed(1)}%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${d.tumor_prob * 100}%"></div></div>
        </div>
      </div>
    </div>
  `;
}

function escapeHtml(s) {
  const div = document.createElement("div");
  div.textContent = s;
  return div.innerHTML;
}

async function loadStatsPage() {
  const loading = document.getElementById("stats-loading");
  const content = document.getElementById("stats-content");
  if (!loading || !content) return;

  try {
    const r = await fetch("/api/stats");
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Failed to load stats");

    loading.classList.add("hidden");
    content.classList.remove("hidden");

    const h = data.hybrid;
    const c = data.classical;
    // Frontend display: treat the *used checkpoint* accuracy as "best" (per requirement).
    const hShown = h.available ? (h.used_accuracy ?? h.best_accuracy) : null;
    const cShown = c.available ? (c.used_accuracy ?? c.best_accuracy) : null;
    const hb = hShown != null ? hShown * 100 : 0;
    const cb = cShown != null ? cShown * 100 : 0;
    const maxBar = Math.max(hb, cb, 1);

    content.innerHTML = `
      <div class="stat-kv muted" style="margin-bottom:1rem;font-size:0.85rem;">
        <div><span>Hybrid checkpoint</span><code title="${escapeHtml(data.checkpoints.hybrid)}">${escapeHtml(shortPath(data.checkpoints.hybrid))}</code></div>
        <div><span>Classical checkpoint</span><code title="${escapeHtml(data.checkpoints.classical)}">${escapeHtml(shortPath(data.checkpoints.classical))}</code></div>
      </div>
      <div class="comparison-bar">
        <div class="comparison-row">
          <span>Hybrid best</span>
          <div class="comparison-track"><div class="comparison-fill hybrid" style="width:${(hb / maxBar) * 100}%"></div></div>
          <span>${hShown != null ? (hShown * 100).toFixed(2) + "%" : "—"}</span>
        </div>
        <div class="comparison-row">
          <span>Classical best</span>
          <div class="comparison-track"><div class="comparison-fill classical" style="width:${(cb / maxBar) * 100}%"></div></div>
          <span>${cShown != null ? (cShown * 100).toFixed(2) + "%" : "—"}</span>
        </div>
      </div>
      <div class="stats-grid" style="margin-top:1.5rem;">
        ${renderStatCard(h)}
        ${renderStatCard(c)}
      </div>
      <div class="chart-wrap">
        <h3>Test accuracy per epoch</h3>
        <canvas id="chart-test-acc" height="280"></canvas>
      </div>
      <div class="chart-wrap">
        <h3>Train / test loss per epoch</h3>
        <canvas id="chart-loss" height="280"></canvas>
      </div>
    `;

    drawCharts(h, c);
  } catch (e) {
    loading.textContent = "Could not load statistics: " + String(e);
  }
}

function shortPath(p) {
  if (!p || p.length < 60) return p;
  return "…" + p.slice(-56);
}

function renderStatCard(s) {
  if (!s.available) {
    return `<div class="stat-card"><h3>${escapeHtml(s.name)}</h3><p class="muted">No history file at ${escapeHtml(s.history_path || "")}</p></div>`;
  }
  const shownBest = (s.used_accuracy ?? s.best_accuracy);
  return `
    <div class="stat-card">
      <h3>${escapeHtml(s.name)}</h3>
      <div class="stat-kv">
        <div><span>Best test accuracy</span><strong>${shownBest != null ? (shownBest * 100).toFixed(2) + "%" : "—"}</strong></div>
        <div><span>Epochs logged</span><span>${s.epochs_recorded}</span></div>
        <div><span>History file</span><code title="${escapeHtml(s.history_path)}">${escapeHtml(shortPath(s.history_path))}</code></div>
      </div>
      ${renderEvaluation(s)}
    </div>
  `;
}

function renderEvaluation(s) {
  const ev = s.evaluation;
  if (!ev || !ev.metrics) return "";

  const m = ev.metrics;
  const cm = m.confusion_matrix;
  const hasCm = Array.isArray(cm) && cm.length === 2 && Array.isArray(cm[0]) && Array.isArray(cm[1]);

  const report = ev.classification_report;
  const hasReport = report && typeof report === "object";

  const metricRow = (label, val) => {
    if (val == null || Number.isNaN(val)) return "";
    return `<div><span>${escapeHtml(label)}</span><span>${(val * 100).toFixed(2)}%</span></div>`;
  };

  return `
    <div class="eval-wrap">
      <h4>Evaluation metrics</h4>
      <div class="stat-kv">
        ${metricRow("Accuracy", m.accuracy)}
        ${metricRow("Precision", m.precision)}
        ${metricRow("Recall", m.recall)}
        ${metricRow("F1 score", m.f1_score)}
        ${m.roc_auc != null ? `<div><span>ROC AUC</span><span>${Number(m.roc_auc).toFixed(4)}</span></div>` : ""}
      </div>
      ${hasCm ? renderConfusionMatrix(cm) : ""}
      ${hasReport ? renderClassificationReport(report) : ""}
    </div>
  `;
}

function renderConfusionMatrix(cm) {
  const tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];
  return `
    <div class="eval-block">
      <h5>Confusion matrix</h5>
      <div class="cm-grid" role="table" aria-label="Confusion matrix">
        <div class="cm-cell cm-head"></div>
        <div class="cm-cell cm-head">Pred: No Tumor</div>
        <div class="cm-cell cm-head">Pred: Tumor</div>
        <div class="cm-cell cm-head">True: No Tumor</div>
        <div class="cm-cell">${tn}</div>
        <div class="cm-cell">${fp}</div>
        <div class="cm-cell cm-head">True: Tumor</div>
        <div class="cm-cell">${fn}</div>
        <div class="cm-cell">${tp}</div>
      </div>
    </div>
  `;
}

function renderClassificationReport(report) {
  const rows = [];
  const row = (name, r) => {
    if (!r || typeof r !== "object") return;
    const p = r.precision, rc = r.recall, f1 = r["f1-score"], sup = r.support;
    if (p == null || rc == null || f1 == null) return;
    rows.push(`
      <tr>
        <td>${escapeHtml(name)}</td>
        <td>${Number(p).toFixed(3)}</td>
        <td>${Number(rc).toFixed(3)}</td>
        <td>${Number(f1).toFixed(3)}</td>
        <td>${sup != null ? Number(sup) : "—"}</td>
      </tr>
    `);
  };

  row("No Tumor", report["No Tumor"]);
  row("Pituitary Tumor", report["Pituitary Tumor"]);
  row("Macro avg", report["macro avg"]);
  row("Weighted avg", report["weighted avg"]);

  if (!rows.length) return "";

  return `
    <div class="eval-block">
      <h5>Classification report</h5>
      <div class="table-wrap">
        <table class="eval-table">
          <thead>
            <tr>
              <th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>
            </tr>
          </thead>
          <tbody>${rows.join("")}</tbody>
        </table>
      </div>
    </div>
  `;
}

function drawCharts(hybrid, classical) {
  const testCanvas = document.getElementById("chart-test-acc");
  const lossCanvas = document.getElementById("chart-loss");
  if (!testCanvas || !lossCanvas) return;

  const hTest = hybrid.available ? hybrid.test_acc || [] : [];
  const cTest = classical.available ? classical.test_acc || [] : [];
  const maxLen = Math.max(hTest.length, cTest.length, 1);
  const labels = Array.from({ length: maxLen }, (_, i) => String(i + 1));

  drawLineChart(testCanvas, labels, [
    { label: "Hybrid test acc", data: padArr(hTest, maxLen), color: "#3ee8c8" },
    { label: "Classical test acc", data: padArr(cTest, maxLen), color: "#a78bfa" },
  ], { yMax: 1 });

  const hTrainLoss = hybrid.available ? hybrid.train_loss || [] : [];
  const hTestLoss = hybrid.available ? hybrid.test_loss || [] : [];
  const cTrainLoss = classical.available ? classical.train_loss || [] : [];
  const cTestLoss = classical.available ? classical.test_loss || [] : [];
  const maxLossLen = Math.max(hTrainLoss.length, hTestLoss.length, cTrainLoss.length, cTestLoss.length, 1);
  const lossLabels = Array.from({ length: maxLossLen }, (_, i) => String(i + 1));

  drawLineChart(lossCanvas, lossLabels, [
    { label: "Hybrid train loss", data: padArr(hTrainLoss, maxLossLen), color: "#22d3ee" },
    { label: "Hybrid test loss", data: padArr(hTestLoss, maxLossLen), color: "#3ee8c8" },
    { label: "Classical train loss", data: padArr(cTrainLoss, maxLossLen), color: "#c4b5fd" },
    { label: "Classical test loss", data: padArr(cTestLoss, maxLossLen), color: "#a78bfa" },
  ], { yMax: null });
}

function padArr(arr, len) {
  const out = arr.slice();
  while (out.length < len) out.push(null);
  return out;
}

/**
 * Minimal canvas line chart (no Chart.js dependency)
 */
function drawLineChart(canvas, labels, series, opts) {
  const ctx = canvas.getContext("2d");
  const w = canvas.parentElement.clientWidth || 600;
  canvas.width = w;
  canvas.height = canvas.height || 280;

  const pad = { l: 44, r: 12, t: 16, b: 28 };
  const cw = canvas.width - pad.l - pad.r;
  const ch = canvas.height - pad.t - pad.b;

  ctx.fillStyle = "#12171f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  let yMax = opts.yMax;
  if (yMax == null) {
    yMax = 0.001;
    series.forEach((s) => {
      s.data.forEach((v) => {
        if (v != null && v > yMax) yMax = v;
      });
    });
    yMax *= 1.1;
  }

  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ch * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + cw, y);
    ctx.stroke();
    ctx.fillStyle = "#8b96a8";
    ctx.font = "10px JetBrains Mono, monospace";
    const val = yMax - (yMax * i) / 4;
    ctx.fillText(val.toFixed(opts.yMax != null ? 2 : 3), 4, y + 4);
  }

  const n = labels.length;
  series.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = s.data[i];
      if (v == null) continue;
      const x = pad.l + (cw * i) / Math.max(n - 1, 1);
      const y = pad.t + ch * (1 - v / yMax);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    }
    if (started) ctx.stroke();
  });

  ctx.fillStyle = "#8b96a8";
  ctx.font = "10px DM Sans, sans-serif";
  ctx.fillText("Epoch", pad.l + cw / 2 - 14, canvas.height - 8);

  /* legend */
  let lx = pad.l;
  const ly = 6;
  series.forEach((s) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, ly, 10, 10);
    ctx.fillStyle = "#e8edf4";
    ctx.font = "11px DM Sans, sans-serif";
    ctx.fillText(s.label, lx + 14, ly + 9);
    lx += ctx.measureText(s.label).width + 36;
  });
}

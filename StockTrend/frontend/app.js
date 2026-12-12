/* StockTrend Interactive Predictor & Analytics Client */

const state = {
  data: null,
};

const els = {
  tickerSelect: document.getElementById("tickerSelect"),
  customTickerInput: document.getElementById("customTickerInput"),
  thresholdSelect: document.getElementById("thresholdSelect"),
  runPipelineBtn: document.getElementById("runPipelineBtn"),
  exportPowerBiBtn: document.getElementById("exportPowerBiBtn"),
  statusBanner: document.getElementById("statusBanner"),
  uncertaintyText: document.getElementById("uncertaintyText"),
  sourceBadge: document.getElementById("sourceBadge"),
  kpiTicker: document.getElementById("kpiTicker"),
  kpiPrice: document.getElementById("kpiPrice"),
  kpiForecast: document.getElementById("kpiForecast"),
  kpiForecastSub: document.getElementById("kpiForecastSub"),
  kpiPriceBand: document.getElementById("kpiPriceBand"),
  probUpBar: document.getElementById("probUpBar"),
  probSideBar: document.getElementById("probSideBar"),
  probDownBar: document.getElementById("probDownBar"),
  probUpVal: document.getElementById("probUpVal"),
  probSideVal: document.getElementById("probSideVal"),
  probDownVal: document.getElementById("probDownVal"),
  kpiModelScore: document.getElementById("kpiModelScore"),
  kpiModelSub: document.getElementById("kpiModelSub"),
  kpiVolRegime: document.getElementById("kpiVolRegime"),
  kpiVolSub: document.getElementById("kpiVolSub"),
  horizonCards: document.getElementById("horizonCards"),
  signalDriversList: document.getElementById("signalDriversList"),
  scClose: document.getElementById("scClose"),
  scSma20: document.getElementById("scSma20"),
  scEma20: document.getElementById("scEma20"),
  scRsi: document.getElementById("scRsi"),
  scVol: document.getElementById("scVol"),
  scRet: document.getElementById("scRet"),
  scVolRatio: document.getElementById("scVolRatio"),
  scMacd: document.getElementById("scMacd"),
  runScenarioBtn: document.getElementById("runScenarioBtn"),
  scenarioResultBox: document.getElementById("scenarioResultBox"),
  edaStatsGrid: document.getElementById("edaStatsGrid"),
  modelComparisonCards: document.getElementById("modelComparisonCards"),
  confusionMatrices: document.getElementById("confusionMatrices"),
  modelFilterSelect: document.getElementById("modelFilterSelect"),
  predictionsTableBody: document.getElementById("predictionsTableBody"),
  researchQuestionText: document.getElementById("researchQuestionText"),
  researchFindingsList: document.getElementById("researchFindingsList"),
  regimeTableBody: document.getElementById("regimeTableBody"),
  dbSummaryText: document.getElementById("dbSummaryText"),
  powerBiPaths: document.getElementById("powerBiPaths"),
  dbTableSelect: document.getElementById("dbTableSelect"),
  refreshTableBtn: document.getElementById("refreshTableBtn"),
  dbPreviewHead: document.getElementById("dbPreviewHead"),
  dbPreviewBody: document.getElementById("dbPreviewBody"),
  priceTooltip: document.getElementById("priceTooltip"),
  csvLabelInput: document.getElementById("csvLabelInput"),
  csvFileInput: document.getElementById("csvFileInput"),
  csvTextarea: document.getElementById("csvTextarea"),
  predictCsvBtn: document.getElementById("predictCsvBtn"),
};

function getActiveTicker() {
  const custom = (els.customTickerInput.value || "").trim().toUpperCase();
  return custom || els.tickerSelect.value;
}

function showStatus(msg) {
  els.statusBanner.textContent = msg;
  els.statusBanner.classList.remove("hidden");
}

function hideStatus() {
  els.statusBanner.classList.add("hidden");
}

function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function setupCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(300, Math.floor(rect.width));
  const height = Number(canvas.getAttribute("height")) || 210;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

function drawLineSeries(ctx, points, xScale, yScale, color, width = 1.8, dash = []) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  let started = false;
  points.forEach((val, idx) => {
    if (val === null || val === undefined) {
      started = false;
      return;
    }
    const x = xScale(idx);
    const y = yScale(val);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
  ctx.setLineDash([]);
}

function renderForecastTrajectoryChart(series, trajectory) {
  const canvas = document.getElementById("forecastChart");
  if (!series?.length || !trajectory?.length) return;

  const hist = series.slice(-60);
  const futurePts = trajectory.slice(1); // day_offset 1..10
  const totalCount = hist.length + futurePts.length;

  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 20, right: 18, bottom: 28, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = [];
  hist.forEach((d) => vals.push(d.close));
  trajectory.forEach((p) => vals.push(p.low, p.mid, p.high));
  const minV = Math.min(...vals) * 0.97;
  const maxV = Math.max(...vals) * 1.03;

  const xScale = (i) => pad.left + (i / Math.max(1, totalCount - 1)) * plotW;
  const yScale = (v) => pad.top + ((maxV - v) / Math.max(1e-6, maxV - minV)) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px sans-serif";

  // Shaded Future Forecast Zone
  const anchorIdx = hist.length - 1;
  const zoneX = xScale(anchorIdx);
  ctx.fillStyle = "rgba(16, 185, 129, 0.07)";
  ctx.fillRect(zoneX, pad.top, width - pad.right - zoneX, plotH);

  ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(zoneX, pad.top);
  ctx.lineTo(zoneX, pad.top + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#34d399";
  ctx.fillText("FORECAST ZONE (+10d)", Math.min(width - 135, zoneX + 6), pad.top + 12);

  // Grid & Y labels
  ctx.strokeStyle = "rgba(148,163,184,0.16)";
  ctx.fillStyle = "#94a3b8";
  for (let g = 0; g <= 4; g++) {
    const val = minV + ((maxV - minV) * g) / 4;
    const y = yScale(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(`$${val.toFixed(0)}`, 6, y + 4);
  }

  // Shaded 1-sigma uncertainty cone
  ctx.beginPath();
  trajectory.forEach((p, idx) => {
    const x = xScale(anchorIdx + idx);
    const y = yScale(p.high);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  for (let idx = trajectory.length - 1; idx >= 0; idx--) {
    const p = trajectory[idx];
    ctx.lineTo(xScale(anchorIdx + idx), yScale(p.low));
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
  ctx.fill();

  // Historical line
  drawLineSeries(ctx, hist.map((d) => d.close), xScale, yScale, "#38bdf8", 2.2);

  // Forecast mid line
  ctx.beginPath();
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.5;
  ctx.setLineDash([6, 4]);
  trajectory.forEach((p, idx) => {
    const x = xScale(anchorIdx + idx);
    const y = yScale(p.mid);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Endpoint marker
  const lastF = trajectory[trajectory.length - 1];
  const endX = xScale(anchorIdx + trajectory.length - 1);
  const endY = yScale(lastF.mid);
  ctx.fillStyle = "#10b981";
  ctx.beginPath();
  ctx.arc(endX, endY, 4, 0, Math.PI * 2);
  ctx.fill();

  // X date labels
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(hist[0].date, pad.left, height - 8);
  ctx.fillText(hist[anchorIdx].date, Math.max(pad.left + 80, zoneX - 32), height - 8);
  ctx.fillText(lastF.date, Math.min(width - 74, endX - 36), height - 8);
}

function renderPriceChart(series) {
  const canvas = document.getElementById("priceChart");
  const slice = series.slice(-180);
  if (!slice.length) return;

  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 16, right: 16, bottom: 28, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = [];
  slice.forEach((d) => {
    [d.close, d.sma, d.ema, d.sma_50, d.bb_upper, d.bb_lower].forEach((v) => {
      if (v !== null && v !== undefined) vals.push(v);
    });
  });
  const minV = Math.min(...vals) * 0.97;
  const maxV = Math.max(...vals) * 1.03;

  const xScale = (i) => pad.left + (i / Math.max(1, slice.length - 1)) * plotW;
  const yScale = (v) => pad.top + ((maxV - v) / Math.max(1e-6, maxV - minV)) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(148,163,184,0.16)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px sans-serif";

  for (let g = 0; g <= 4; g++) {
    const val = minV + ((maxV - minV) * g) / 4;
    const y = yScale(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(`$${val.toFixed(0)}`, 6, y + 4);
  }

  [0, Math.floor(slice.length / 2), slice.length - 1].forEach((idx) => {
    if (slice[idx]) {
      ctx.fillText(slice[idx].date, Math.min(width - 74, xScale(idx) - 24), height - 8);
    }
  });

  drawLineSeries(ctx, slice.map((d) => d.bb_upper), xScale, yScale, "rgba(148,163,184,0.45)", 1.0, [4, 4]);
  drawLineSeries(ctx, slice.map((d) => d.bb_lower), xScale, yScale, "rgba(148,163,184,0.45)", 1.0, [4, 4]);
  drawLineSeries(ctx, slice.map((d) => d.sma_50), xScale, yScale, "#a78bfa", 1.3);
  drawLineSeries(ctx, slice.map((d) => d.sma), xScale, yScale, "#f59e0b", 1.5);
  drawLineSeries(ctx, slice.map((d) => d.ema), xScale, yScale, "#10b981", 1.5);
  drawLineSeries(ctx, slice.map((d) => d.close), xScale, yScale, "#38bdf8", 2.2);

  canvas.onmousemove = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const ratio = (mx - pad.left) / Math.max(1, plotW);
    const idx = Math.max(0, Math.min(slice.length - 1, Math.round(ratio * (slice.length - 1))));
    const item = slice[idx];
    if (!item) return;
    els.priceTooltip.classList.remove("hidden");
    els.priceTooltip.innerHTML = `
      <div><strong>${item.date}</strong></div>
      <div>Close: $${item.close.toFixed(2)}</div>
      <div>SMA-20: ${item.sma ? "$" + item.sma.toFixed(2) : "—"} | EMA-20: ${item.ema ? "$" + item.ema.toFixed(2) : "—"}</div>
      <div>RSI-14: ${item.rsi ?? "—"} | ADX-14: ${item.adx ?? "—"}</div>
      <div>MACD: ${item.macd ?? "—"}</div>
    `;
  };
  canvas.onmouseleave = () => els.priceTooltip.classList.add("hidden");
}

function renderRsiChart(series) {
  const canvas = document.getElementById("rsiChart");
  const slice = series.slice(-180);
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 14, right: 14, bottom: 24, left: 38 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xScale = (i) => pad.left + (i / Math.max(1, slice.length - 1)) * plotW;
  const yScale = (v) => pad.top + ((100 - v) / 100) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px sans-serif";
  ctx.fillStyle = "#94a3b8";

  [30, 50, 70].forEach((lvl) => {
    const y = yScale(lvl);
    ctx.strokeStyle = lvl === 70 ? "rgba(239,68,68,0.45)" : lvl === 30 ? "rgba(16,185,129,0.45)" : "rgba(148,163,184,0.18)";
    ctx.setLineDash(lvl === 50 ? [4, 4] : []);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(String(lvl), 6, y + 4);
  });
  ctx.setLineDash([]);
  drawLineSeries(ctx, slice.map((d) => d.rsi), xScale, yScale, "#a78bfa", 1.8);
}

function renderMacdChart(series) {
  const canvas = document.getElementById("macdChart");
  const slice = series.slice(-180);
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 14, right: 14, bottom: 24, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = [];
  slice.forEach((d) => {
    [d.macd, d.macd_signal, d.macd_hist].forEach((v) => {
      if (v !== null && v !== undefined) vals.push(v);
    });
  });
  const absMax = Math.max(0.5, ...vals.map((v) => Math.abs(v))) * 1.15;
  const xScale = (i) => pad.left + (i / Math.max(1, slice.length - 1)) * plotW;
  const yScale = (v) => pad.top + ((absMax - v) / (2 * absMax)) * plotH;

  ctx.clearRect(0, 0, width, height);
  const zeroY = yScale(0);
  ctx.strokeStyle = "rgba(148,163,184,0.28)";
  ctx.beginPath();
  ctx.moveTo(pad.left, zeroY);
  ctx.lineTo(width - pad.right, zeroY);
  ctx.stroke();

  const barW = Math.max(1.5, plotW / Math.max(1, slice.length) - 1);
  slice.forEach((d, i) => {
    if (d.macd_hist === null || d.macd_hist === undefined) return;
    const x = xScale(i) - barW / 2;
    const y = yScale(d.macd_hist);
    ctx.fillStyle = d.macd_hist >= 0 ? "rgba(16,185,129,0.55)" : "rgba(239,68,68,0.55)";
    ctx.fillRect(x, Math.min(y, zeroY), barW, Math.abs(y - zeroY));
  });

  drawLineSeries(ctx, slice.map((d) => d.macd), xScale, yScale, "#38bdf8", 1.6);
  drawLineSeries(ctx, slice.map((d) => d.macd_signal), xScale, yScale, "#f59e0b", 1.4);
}

function renderVolatilityChart(series, thresholds) {
  const canvas = document.getElementById("volChart");
  const slice = series.slice(-180);
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 14, right: 14, bottom: 24, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = slice.map((d) => d.volatility).filter((v) => v !== null && v !== undefined);
  const maxV = Math.max(1, ...(vals.length ? vals : [3])) * 1.1;

  const xScale = (i) => pad.left + (i / Math.max(1, slice.length - 1)) * plotW;
  const yScale = (v) => pad.top + ((maxV - v) / maxV) * plotH;

  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px sans-serif";
  ctx.fillStyle = "#94a3b8";

  if (thresholds) {
    [
      { v: thresholds.low_max * 100, color: "rgba(16,185,129,0.45)" },
      { v: thresholds.medium_max * 100, color: "rgba(239,68,68,0.45)" },
    ].forEach((t) => {
      if (t.v <= maxV) {
        const y = yScale(t.v);
        ctx.strokeStyle = t.color;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(width - pad.right, y);
        ctx.stroke();
      }
    });
    ctx.setLineDash([]);
  }

  for (let i = 0; i <= 3; i++) {
    const v = (maxV * i) / 3;
    ctx.fillText(`${v.toFixed(1)}%`, 4, yScale(v) + 4);
  }
  drawLineSeries(ctx, slice.map((d) => d.volatility), xScale, yScale, "#f97316", 1.9);
}

function renderReturnHistogram(hist) {
  const canvas = document.getElementById("returnHistChart");
  if (!hist || !hist.length) return;
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 10, right: 10, bottom: 22, left: 28 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxC = Math.max(1, ...hist.map((b) => b.count));
  const barW = plotW / hist.length;
  ctx.clearRect(0, 0, width, height);

  hist.forEach((b, i) => {
    const h = (b.count / maxC) * plotH;
    const x = pad.left + i * barW + 1;
    const y = pad.top + plotH - h;
    const mid = (b.bin_start + b.bin_end) / 2;
    ctx.fillStyle = mid >= 0 ? "rgba(16, 185, 129, 0.75)" : "rgba(239, 68, 68, 0.75)";
    ctx.fillRect(x, y, Math.max(2, barW - 2), h);
  });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px sans-serif";
  ctx.fillText(`${hist[0].bin_start}%`, pad.left, height - 6);
  ctx.fillText("0%", pad.left + plotW / 2 - 8, height - 6);
  ctx.fillText(`${hist[hist.length - 1].bin_end}%`, width - 38, height - 6);
}

function renderRegimeAccuracyChart(volAnalysis) {
  const canvas = document.getElementById("regimeAccuracyChart");
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 18, right: 16, bottom: 30, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const regimes = ["Low", "Medium", "High"];
  const models = Object.keys(volAnalysis.by_model);
  const palette = {
    "Logistic Regression": "#38bdf8",
    "Random Forest": "#10b981",
    "XGBoost": "#f59e0b",
    "Gradient Boosting": "#f59e0b",
  };

  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px sans-serif";

  for (let p = 0; p <= 100; p += 25) {
    const y = pad.top + ((100 - p) / 100) * plotH;
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${p}%`, 6, y + 4);
  }

  const groupW = plotW / regimes.length;
  const barW = Math.min(34, (groupW * 0.75) / Math.max(1, models.length));

  regimes.forEach((regime, rIdx) => {
    const groupLeft = pad.left + groupW * rIdx + (groupW - barW * models.length) / 2;
    models.forEach((mName, mIdx) => {
      const acc = volAnalysis.by_model[mName]?.[regime]?.accuracy;
      const pct = acc !== null && acc !== undefined ? acc * 100 : 0;
      const barH = (pct / 100) * plotH;
      const x = groupLeft + mIdx * (barW + 3);
      const y = pad.top + plotH - barH;
      ctx.fillStyle = palette[mName] || "#a78bfa";
      ctx.fillRect(x, y, barW, barH);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(`${pct.toFixed(0)}%`, x, Math.max(12, y - 5));
    });
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(`${regime} Vol`, pad.left + groupW * rIdx + groupW / 2 - 22, height - 8);
  });
}

function renderPredictorTab(data) {
  const horizons = data.multi_horizon_forecast || [];
  els.horizonCards.innerHTML = horizons
    .map((h) => {
      const votes = Object.entries(h.by_model)
        .map(
          ([mName, v]) => `
            <div class="vote-line">
              <span>${mName}</span>
              <span class="badge ${v.predicted_trend}">${v.predicted_trend} (${fmtPct(v.confidence, 0)})</span>
            </div>
          `
        )
        .join("");
      const sign = h.expected_return_pct >= 0 ? "+" : "";
      return `
        <div class="horizon-card">
          <div class="horizon-top">
            <span class="horizon-title">${h.label}</span>
            <span class="badge ${h.consensus_trend}">${h.consensus_trend}</span>
          </div>
          <div class="horizon-price">Target $${h.projected_price_band.mid} (${sign}${h.expected_return_pct}%)</div>
          <div class="kpi-sub">1σ Range: $${h.projected_price_band.low} – $${h.projected_price_band.high}</div>
          <div class="kpi-sub">Ensemble Conf.: ${fmtPct(h.consensus_confidence)} · Band ±${h.sideways_band_pct}%</div>
          <div class="horizon-votes">${votes}</div>
        </div>
      `;
    })
    .join("");

  const drivers = data.signal_drivers || [];
  els.signalDriversList.innerHTML = drivers
    .map(
      (d) => `
        <div class="driver-item">
          <div class="driver-head">
            <span>${d.indicator}: ${d.value}</span>
            <span class="badge ${d.stance}">${d.stance}</span>
          </div>
          <div class="driver-meaning">${d.meaning}</div>
        </div>
      `
    )
    .join("");

  const snap = data.latest_feature_snapshot;
  if (snap) {
    els.scClose.value = snap.close;
    els.scSma20.value = snap.sma_20;
    els.scEma20.value = snap.ema_20;
    els.scRsi.value = snap.rsi;
    els.scVol.value = snap.volatility_pct;
    els.scRet.value = snap.daily_return_pct;
    els.scVolRatio.value = snap.volume_ratio;
    els.scMacd.value = snap.macd_norm_pct;
  }

  renderForecastTrajectoryChart(data.series, data.forecast_trajectory);
}

function renderDashboard(data) {
  state.data = data;
  const f = data.next_day_forecast;
  const eda = data.eda;

  els.sourceBadge.textContent = `Source: ${data.data_source}`;
  els.uncertaintyText.textContent = f.uncertainty_notice;

  els.kpiTicker.textContent = `${data.ticker}`;
  els.kpiPrice.textContent = `${data.company_name} · Close $${eda.price_summary.latest_close} (${eda.date_end})`;

  const headlineTrend = f.consensus_trend || f.predicted_trend;
  const headlineConf = f.consensus_confidence || f.confidence;
  const probs = f.ensemble_probabilities || f.probabilities;

  els.kpiForecast.textContent = headlineTrend;
  els.kpiForecast.className = `kpi-value trend-pill-lg ${headlineTrend}`;
  els.kpiForecastSub.textContent = `Ensemble Consensus (${fmtPct(headlineConf)}) · Top Model: ${f.primary_model} (${f.predicted_trend})`;
  if (f.projected_price_band) {
    els.kpiPriceBand.textContent = `Projected 1σ band: $${f.projected_price_band.low} – $${f.projected_price_band.high} (mid $${f.projected_price_band.mid})`;
  }

  const pUp = (probs.UP || 0) * 100;
  const pSide = (probs.SIDEWAYS || 0) * 100;
  const pDown = (probs.DOWN || 0) * 100;
  els.probUpBar.style.width = `${pUp.toFixed(1)}%`;
  els.probSideBar.style.width = `${pSide.toFixed(1)}%`;
  els.probDownBar.style.width = `${pDown.toFixed(1)}%`;
  els.probUpVal.textContent = `${pUp.toFixed(1)}%`;
  els.probSideVal.textContent = `${pSide.toFixed(1)}%`;
  els.probDownVal.textContent = `${pDown.toFixed(1)}%`;

  const bestM = data.model_metrics[f.primary_model];
  els.kpiModelScore.textContent = `${fmtPct(bestM.f1_macro)} F1 / ${fmtPct(bestM.accuracy)} Acc`;
  els.kpiModelSub.textContent = `${f.primary_model} (${data.split_info.test_samples} test days)`;

  els.kpiVolRegime.textContent = f.current_volatility_regime;
  els.kpiVolSub.textContent = `20d Rolling Std: ${f.current_volatility_pct.toFixed(2)}%`;

  // Tab 1: Live Predictor
  renderPredictorTab(data);

  // Tab 2: Historical Indicators
  const items = [
    ["Total Trading Days", eda.total_rows],
    ["Latest RSI (14)", eda.indicator_summary.latest_rsi],
    ["Latest SMA (20)", `$${eda.indicator_summary.latest_sma}`],
    ["Latest EMA (20)", `$${eda.indicator_summary.latest_ema}`],
    ["Annualized Vol", `${eda.indicator_summary.annualized_volatility_pct}%`],
    ["Class Balance (U/S/D)", `${eda.trend_distribution.UP}/${eda.trend_distribution.SIDEWAYS}/${eda.trend_distribution.DOWN}`],
  ];
  els.edaStatsGrid.innerHTML = items
    .map(([l, v]) => `<div class="eda-item"><div class="label">${l}</div><div class="val">${v}</div></div>`)
    .join("");

  renderPriceChart(data.series);
  renderRsiChart(data.series);
  renderMacdChart(data.series);
  renderVolatilityChart(data.series, data.volatility_analysis.thresholds);
  renderReturnHistogram(eda.return_histogram);

  // Tab 3: Model Evaluation
  const modelNames = Object.keys(data.model_metrics);
  els.modelFilterSelect.innerHTML =
    `<option value="ALL">All Models</option>` +
    modelNames.map((m) => `<option value="${m}">${m}</option>`).join("");

  els.modelComparisonCards.innerHTML = Object.entries(data.model_metrics)
    .map(([name, m]) => {
      const topFeats = m.top_features.slice(0, 3).map((x) => `${x.feature} (${x.importance})`).join(", ");
      const nextTag = f.by_model[name]?.predicted_trend || "—";
      return `
        <div class="model-card">
          <h3>${name} <span class="badge ${nextTag}" style="float:right;">Next: ${nextTag}</span></h3>
          <div class="metric-row"><span>Accuracy</span><strong>${fmtPct(m.accuracy)}</strong></div>
          <div class="metric-row"><span>Macro F1-Score</span><strong>${fmtPct(m.f1_macro)}</strong></div>
          <div class="metric-row"><span>Weighted F1-Score</span><strong>${fmtPct(m.f1_weighted)}</strong></div>
          <div class="metric-row"><span>Macro Precision</span><strong>${fmtPct(m.precision_macro)}</strong></div>
          <div class="metric-row"><span>Macro Recall</span><strong>${fmtPct(m.recall_macro)}</strong></div>
          <div class="kpi-sub" style="margin-top:8px;">Top Signals: ${topFeats}</div>
        </div>
      `;
    })
    .join("");

  els.confusionMatrices.innerHTML = Object.entries(data.model_metrics)
    .map(([name, m]) => {
      const labels = m.confusion_matrix.labels;
      const mat = m.confusion_matrix.matrix;
      const rows = mat
        .map((row, rIdx) => `<tr><th>${labels[rIdx]}</th>${row.map((c) => `<td>${c}</td>`).join("")}</tr>`)
        .join("");
      return `
        <div class="cm-box">
          <h3>${name}</h3>
          <table class="cm-table">
            <thead><tr><th>Actual \\ Pred</th>${labels.map((l) => `<th>${l}</th>`).join("")}</tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    })
    .join("");

  renderPredictionsTable();

  // Tab 4: Research
  els.researchQuestionText.textContent = data.volatility_analysis.research_question;
  els.researchFindingsList.innerHTML = data.volatility_analysis.findings
    .map((line) => `<li>${line}</li>`)
    .join("");

  const regimeRows = [];
  Object.entries(data.volatility_analysis.by_model).forEach(([modelName, regimes]) => {
    ["Low", "Medium", "High"].forEach((reg) => {
      const r = regimes[reg];
      regimeRows.push(`
        <tr>
          <td>${modelName}</td>
          <td>${reg}</td>
          <td>${r.samples}</td>
          <td>${fmtPct(r.accuracy)}</td>
          <td>${fmtPct(r.f1_macro)}</td>
          <td>${r.mean_volatility_pct !== null ? r.mean_volatility_pct.toFixed(2) + "%" : "—"}</td>
        </tr>
      `);
    });
  });
  els.regimeTableBody.innerHTML = regimeRows.join("");
  renderRegimeAccuracyChart(data.volatility_analysis);

  // Tab 5: Database & Power BI
  const counts = data.database.counts;
  els.dbSummaryText.textContent = `SQLite DB: ${data.database.path} · Stock_Prices (${counts.Stock_Prices}), Technical_Indicators (${counts.Technical_Indicators}), Prediction_Results (${counts.Prediction_Results})`;
  const pbiFiles = Object.entries(data.exports.powerbi || {})
    .map(([k, p]) => `<div><strong>${k}:</strong> <code>${p}</code></div>`)
    .join("");
  els.powerBiPaths.innerHTML = pbiFiles
    ? `<div><strong>Power BI-Ready CSV Exports:</strong></div>${pbiFiles}`
    : `<div>Click <strong>Export Power BI CSVs</strong> to generate Power BI files for ${data.ticker}.</div>`;
  loadDbPreview();
}

function renderPredictionsTable() {
  if (!state.data) return;
  const filter = els.modelFilterSelect.value;
  const rows = state.data.recent_predictions.filter(
    (r) => filter === "ALL" || r.model === filter
  );
  els.predictionsTableBody.innerHTML = rows
    .slice(0, 90)
    .map((r) => {
      const isMatch = r.predicted_trend === r.actual_trend;
      const retPct = r.actual_return !== null ? `${(r.actual_return * 100).toFixed(2)}%` : "—";
      return `
        <tr>
          <td>${r.Date}</td>
          <td>${r.model}</td>
          <td><span class="badge ${r.predicted_trend}">${r.predicted_trend}</span></td>
          <td><span class="badge ${r.actual_trend}">${r.actual_trend}</span></td>
          <td><span class="badge ${isMatch ? "match" : "miss"}">${isMatch ? "Correct" : "Miss"}</span></td>
          <td>${fmtPct(r.confidence)}</td>
          <td>${retPct}</td>
          <td>${r.volatility_regime}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadDashboard(ticker) {
  showStatus(`Generating multi-horizon trend predictions for ${ticker}...`);
  try {
    const resp = await fetch(`/api/dashboard?ticker=${encodeURIComponent(ticker)}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Failed to load dashboard");
    renderDashboard(data);
    hideStatus();
  } catch (err) {
    showStatus(`Error: ${err.message}`);
  }
}

async function runMlPipeline() {
  const ticker = getActiveTicker();
  const threshold = Number(els.thresholdSelect.value);
  const origLabel = els.runPipelineBtn.textContent;
  els.runPipelineBtn.disabled = true;
  els.runPipelineBtn.textContent = "Predicting...";
  showStatus(`Training Logistic Regression, Random Forest & XGBoost to predict ${ticker} trends...`);
  try {
    const resp = await fetch("/api/run-pipeline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker, sideways_threshold: threshold, prefer_live: true }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Pipeline error");
    renderDashboard(data);
    showStatus(`Forward trend predictions ready for ${ticker} (${data.data_source}).`);
    setTimeout(hideStatus, 3500);
  } catch (err) {
    showStatus(`Error: ${err.message}`);
  } finally {
    els.runPipelineBtn.disabled = false;
    els.runPipelineBtn.textContent = origLabel;
  }
}

async function runScenarioPrediction() {
  const ticker = state.data ? state.data.ticker : getActiveTicker();
  const threshold = Number(els.thresholdSelect.value);
  const scenario = {
    close: Number(els.scClose.value),
    sma_20: Number(els.scSma20.value),
    ema_20: Number(els.scEma20.value),
    rsi: Number(els.scRsi.value),
    volatility_pct: Number(els.scVol.value),
    daily_return_pct: Number(els.scRet.value),
    volume_ratio: Number(els.scVolRatio.value),
    macd_norm_pct: Number(els.scMacd.value),
  };

  els.runScenarioBtn.disabled = true;
  try {
    const resp = await fetch("/api/predict-scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker, scenario, sideways_threshold: threshold }),
    });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || "Scenario prediction failed");

    const h1 = res.horizon_1d;
    const h5 = res.horizon_5d;
    els.scenarioResultBox.classList.remove("hidden");
    els.scenarioResultBox.innerHTML = `
      <div>
        <div class="kpi-label">Scenario Next-Day Prediction</div>
        <div class="kpi-value"><span class="badge ${h1.consensus_trend}">${h1.consensus_trend}</span> (${fmtPct(h1.consensus_confidence)} conf.)</div>
        <div class="kpi-sub">Projected 1d band: $${h1.projected_price_band.low} – $${h1.projected_price_band.high} (mid $${h1.projected_price_band.mid})</div>
      </div>
      <div>
        <div class="kpi-label">Scenario 5-Day Trend Prediction</div>
        <div class="kpi-value"><span class="badge ${h5.consensus_trend}">${h5.consensus_trend}</span> (${fmtPct(h5.consensus_confidence)} conf.)</div>
        <div class="kpi-sub">Projected 5d band: $${h5.projected_price_band.low} – $${h5.projected_price_band.high} (mid $${h5.projected_price_band.mid})</div>
      </div>
      <div>
        <div class="kpi-label">Model Votes (Next Day)</div>
        ${Object.entries(h1.by_model)
          .map(([m, v]) => `<div class="vote-line"><span>${m}</span><span class="badge ${v.predicted_trend}">${v.predicted_trend}</span></div>`)
          .join("")}
      </div>
    `;
  } catch (err) {
    showStatus(`Scenario Error: ${err.message}`);
  } finally {
    els.runScenarioBtn.disabled = false;
  }
}

async function predictFromCsv() {
  const csvText = els.csvTextarea.value.trim();
  const label = (els.csvLabelInput.value || "CUSTOM_CSV").trim();
  const threshold = Number(els.thresholdSelect.value);
  if (!csvText) {
    showStatus("Please select a CSV file or paste CSV rows first.");
    return;
  }
  els.predictCsvBtn.disabled = true;
  showStatus(`Training models and generating multi-horizon predictions on ${label}...`);
  try {
    const resp = await fetch("/api/predict-csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csv_text: csvText, label, sideways_threshold: threshold }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "CSV prediction error");
    renderDashboard(data);
    document.querySelector('.tab-btn[data-tab="predictor"]').click();
    showStatus(`Multi-horizon prediction complete for ${data.ticker}!`);
    setTimeout(hideStatus, 3500);
  } catch (err) {
    showStatus(`CSV Error: ${err.message}`);
  } finally {
    els.predictCsvBtn.disabled = false;
  }
}

async function exportPowerBi() {
  const ticker = state.data ? state.data.ticker : getActiveTicker();
  showStatus(`Exporting Power BI CSV files for ${ticker}...`);
  try {
    const resp = await fetch(`/api/export/powerbi?ticker=${encodeURIComponent(ticker)}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Export failed");
    const files = Object.entries(data.files)
      .map(([k, v]) => `<div><strong>${k}:</strong> <code>${v}</code></div>`)
      .join("");
    els.powerBiPaths.innerHTML = `<div><strong>Power BI-Ready CSV Exports (Refreshed):</strong></div>${files}`;
    showStatus(`Exported ${Object.keys(data.files).length} Power BI CSVs for ${ticker}.`);
    setTimeout(hideStatus, 3500);
  } catch (err) {
    showStatus(`Error: ${err.message}`);
  }
}

async function loadDbPreview() {
  const table = els.dbTableSelect.value;
  const ticker = state.data ? state.data.ticker : getActiveTicker();
  try {
    const resp = await fetch(
      `/api/tables?table=${encodeURIComponent(table)}&ticker=${encodeURIComponent(ticker)}&limit=35`
    );
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Query failed");
    if (!data.rows.length) {
      els.dbPreviewHead.innerHTML = "";
      els.dbPreviewBody.innerHTML = "<tr><td>No rows found.</td></tr>";
      return;
    }
    const cols = Object.keys(data.rows[0]);
    els.dbPreviewHead.innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    els.dbPreviewBody.innerHTML = data.rows
      .map(
        (row) =>
          `<tr>${cols
            .map((c) => {
              const v = row[c];
              return `<td>${typeof v === "number" && !Number.isInteger(v) ? v.toFixed(4) : v ?? "—"}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
  } catch (err) {
    showStatus(`Table load error: ${err.message}`);
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.getAttribute("data-tab");
    document.getElementById(`tab-${target}`).classList.add("active");

    if (state.data) {
      if (target === "predictor") {
        renderForecastTrajectoryChart(state.data.series, state.data.forecast_trajectory);
      } else if (target === "overview") {
        renderPriceChart(state.data.series);
        renderRsiChart(state.data.series);
        renderMacdChart(state.data.series);
        renderVolatilityChart(state.data.series, state.data.volatility_analysis.thresholds);
        renderReturnHistogram(state.data.eda.return_histogram);
      } else if (target === "research") {
        renderRegimeAccuracyChart(state.data.volatility_analysis);
      }
    }
  });
});

els.tickerSelect.addEventListener("change", () => {
  els.customTickerInput.value = "";
  loadDashboard(els.tickerSelect.value);
});
els.customTickerInput.addEventListener("keydown", (evt) => {
  if (evt.key === "Enter") runMlPipeline();
});
els.thresholdSelect.addEventListener("change", runMlPipeline);
els.runPipelineBtn.addEventListener("click", runMlPipeline);
els.runScenarioBtn.addEventListener("click", runScenarioPrediction);
els.exportPowerBiBtn.addEventListener("click", exportPowerBi);
els.modelFilterSelect.addEventListener("change", renderPredictionsTable);
els.refreshTableBtn.addEventListener("click", loadDbPreview);
els.dbTableSelect.addEventListener("change", loadDbPreview);
els.predictCsvBtn.addEventListener("click", predictFromCsv);

els.csvFileInput.addEventListener("change", (evt) => {
  const file = evt.target.files?.[0];
  if (!file) return;
  const stem = file.name.replace(/\.csv$/i, "").toUpperCase();
  if (stem) els.csvLabelInput.value = stem.slice(0, 18);
  const reader = new FileReader();
  reader.onload = () => {
    els.csvTextarea.value = String(reader.result || "");
  };
  reader.readAsText(file);
});

window.addEventListener("resize", () => {
  if (!state.data) return;
  renderForecastTrajectoryChart(state.data.series, state.data.forecast_trajectory);
  renderPriceChart(state.data.series);
  renderRsiChart(state.data.series);
  renderMacdChart(state.data.series);
  renderVolatilityChart(state.data.series, state.data.volatility_analysis.thresholds);
  renderReturnHistogram(state.data.eda.return_histogram);
  renderRegimeAccuracyChart(state.data.volatility_analysis);
});

loadDashboard(els.tickerSelect.value);

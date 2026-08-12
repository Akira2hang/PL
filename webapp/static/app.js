/* PL webapp front-end: upload, analyze, and render interactive plots. */
'use strict';

const state = {
  files: [],      // original File objects
  results: [],    // per-file server results
  errors: [],     // per-file server errors
  activeIndex: 0,
  summaryCsv: '',
};

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const fileListEl = document.getElementById('fileList');
const runBtn = document.getElementById('runBtn');
const downloadCsvBtn = document.getElementById('downloadCsv');
const spinner = document.getElementById('spinner');
const errorsEl = document.getElementById('errors');
const resultTableEl = document.getElementById('resultTable');

/* ------------------------------------------------------------------ */
/* File selection                                                      */
/* ------------------------------------------------------------------ */
dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  addFiles(fileInput.files);
  fileInput.value = '';
});

['dragover', 'dragenter'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add('drag');
  });
});
['dragleave', 'drop'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove('drag');
  });
});
dropzone.addEventListener('drop', (event) => {
  addFiles(event.dataTransfer.files);
});

function addFiles(fileList) {
  for (const file of fileList) {
    if (state.files.every((existing) => existing.name !== file.name)) {
      state.files.push(file);
    }
  }
  renderFileList();
}

function renderFileList() {
  fileListEl.innerHTML = '';
  state.files.forEach((file, index) => {
    const item = document.createElement('div');
    item.className = 'file-item' + (index === state.activeIndex ? ' active' : '');
    const result = state.results[index];
    const error = state.errors[index];

    const nameSpan = document.createElement('span');
    nameSpan.textContent = file.name;
    item.appendChild(nameSpan);

    if (result) {
      const status = document.createElement('span');
      status.className = 'status ok';
      status.textContent = `${result.n_peaks} 峰 · ${result.temperature_K != null
        ? result.temperature_K.toFixed(0) + 'K' : '?'} · ${result.xunit}`;
      item.appendChild(status);
    } else if (error) {
      const status = document.createElement('span');
      status.className = 'status err';
      status.textContent = '解析失败';
      item.appendChild(status);
    }
    item.addEventListener('click', () => {
      state.activeIndex = index;
      renderFileList();
      renderActiveCharts();
    });
    fileListEl.appendChild(item);
  });
}

/* ------------------------------------------------------------------ */
/* Analysis request                                                    */
/* ------------------------------------------------------------------ */
runBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (state.files.length === 0) {
    errorsEl.textContent = '请先添加至少一个文件。';
    return;
  }
  errorsEl.textContent = '';
  spinner.classList.add('show');
  runBtn.disabled = true;
  downloadCsvBtn.disabled = true;

  const formData = new FormData();
  state.files.forEach((file) => formData.append('files[]', file));
  formData.append('model', document.getElementById('model').value);
  formData.append('normalize', document.getElementById('normalize').value);
  formData.append('baseline', document.getElementById('baseline').value);
  formData.append('xunit', document.getElementById('xunit').value);
  formData.append('npeaks', document.getElementById('npeaks').value);
  formData.append('prominence', document.getElementById('prominence').value);

  try {
    const response = await fetch('/api/analyze', { method: 'POST', body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    state.results = data.files;
    state.errors = data.errors;
    state.summaryCsv = data.summary_csv;
    state.activeIndex = Math.min(state.activeIndex, Math.max(0, data.files.length - 1));

    if (state.errors.length) {
      errorsEl.textContent = state.errors
        .map((entry) => `${entry.filename}: ${entry.error}`)
        .join('\n');
    }
    renderFileList();
    renderActiveCharts();
    renderOverlay();
    renderTable();
    downloadCsvBtn.disabled = !state.summaryCsv;
  } catch (error) {
    errorsEl.textContent = String(error);
  } finally {
    spinner.classList.remove('show');
    runBtn.disabled = false;
  }
}

/* ------------------------------------------------------------------ */
/* Plotly helpers                                                      */
/* ------------------------------------------------------------------ */
function unitLabel(result) {
  return `x (${result.xunit})`;
}

function defaultLayout(title, xunit) {
  return {
    title: title,
    margin: { t: 42, r: 16, b: 44, l: 56 },
    xaxis: { title: xunit, showgrid: true, zeroline: false },
    yaxis: { title: 'intensity (a.u.)', showgrid: true, zeroline: false },
    hovermode: 'closest',
    font: { family: 'system-ui, sans-serif', size: 12 },
  };
}

function config() {
  return { displayModeBar: true, responsive: true };
}

/* ------------------------------------------------------------------ */
/* Charts                                                              */
/* ------------------------------------------------------------------ */
function renderActiveCharts() {
  const result = state.results[state.activeIndex];
  if (!result) return;
  renderSpectrum(result);
  renderFit(result);
}

function renderSpectrum(result) {
  const traces = [
    { x: result.x, y: result.y_raw, name: '原始', type: 'scatter', mode: 'lines', line: { width: 1.2 } },
  ];
  if (result.y_baseline) {
    traces.push({
      x: result.x, y: result.y_baseline, name: '基线', type: 'scatter',
      mode: 'lines', line: { width: 1.4, dash: 'dash', color: '#d62728' },
    });
  }
  if (result.y_corrected) {
    traces.push({
      x: result.x, y: result.y_corrected, name: '扣除基线后', type: 'scatter',
      mode: 'lines', line: { width: 1.2, color: '#2ca02c' },
    });
  }
  Plotly.react('plotSpectrum', traces,
    defaultLayout(result.filename, unitLabel(result)), config());
}

function renderFit(result) {
  if (!result.y_fit) {
    Plotly.react('plotFit', [], defaultLayout('无拟合结果', unitLabel(result)), config());
    return;
  }
  const traces = [
    {
      x: result.x, y: result.y_corrected, name: '扣除基线后', type: 'scatter',
      mode: 'lines', line: { width: 1, color: '#b0b0b0' },
    },
    {
      x: result.x, y: result.y_fit, name: '总拟合', type: 'scatter',
      mode: 'lines', line: { width: 2, color: '#000' },
    },
  ];
  result.components.forEach((component, index) => {
    const peak = result.peaks[index];
    traces.push({
      x: result.x, y: component.y, type: 'scatter', mode: 'lines',
      name: `峰${index + 1} (${peak.center.toFixed(2)}, FWHM ${peak.fwhm.toFixed(2)})`,
      line: { width: 1.2, dash: 'dot' },
    });
  });
  Plotly.react('plotFit', traces,
    defaultLayout(`${result.filename} — 多峰拟合 (${result.model}, RMSE ${result.rmse.toExponential(2)})`,
      unitLabel(result)), config());
}

function renderOverlay() {
  const traces = [];
  for (const result of state.results) {
    if (!result.y_corrected) continue;
    const values = result.y_corrected.slice();
    const max = Math.max(...values);
    const normalized = max > 0 ? values.map((v) => v / max) : values;
    const label = result.temperature_K != null
      ? `${result.filename} (${result.temperature_K.toFixed(0)}K)`
      : result.filename;
    traces.push({
      x: result.x, y: normalized, name: label, type: 'scatter', mode: 'lines',
      line: { width: 1.2 },
    });
  }
  Plotly.react('plotOverlay', traces,
    defaultLayout('归一化叠放对比',
      state.results[0] ? unitLabel(state.results[0]) : 'x'), config());
}

/* ------------------------------------------------------------------ */
/* Results table + CSV download                                        */
/* ------------------------------------------------------------------ */
function renderTable() {
  const columns = ['文件', '温度K', '单位', '峰#', '峰位', '±', 'FWHM', '±',
    '峰强', '±', '面积', '±'];
  const rows = [];
  for (const result of state.results) {
    if (result.peaks.length === 0) {
      rows.push([result.filename, result.temperature_K ?? '', result.xunit,
        '', '—', '', '', '', '', '', '', '']);
      continue;
    }
    result.peaks.forEach((peak, index) => {
      rows.push([
        index === 0 ? result.filename : '',
        index === 0 ? (result.temperature_K ?? '') : '',
        index === 0 ? result.xunit : '',
        index + 1,
        peak.center.toFixed(3), peak.center_err ? peak.center_err.toFixed(3) : '',
        peak.fwhm.toFixed(3), peak.fwhm_err ? peak.fwhm_err.toFixed(3) : '',
        peak.amplitude.toFixed(4), peak.amplitude_err ? peak.amplitude_err.toFixed(4) : '',
        peak.area.toFixed(3), peak.area_err ? peak.area_err.toFixed(3) : '',
      ]);
    });
  }

  let html = '<thead><tr>';
  html += columns.map((column) => `<th>${column}</th>`).join('');
  html += '</tr></thead><tbody>';
  for (const row of rows) {
    html += '<tr>' + row.map((cell) => `<td>${cell}</td>`).join('') + '</tr>';
  }
  html += '</tbody>';
  resultTableEl.innerHTML = html;
}

downloadCsvBtn.addEventListener('click', () => {
  if (!state.summaryCsv) return;
  const blob = new Blob([state.summaryCsv], { type: 'text/csv;charset=utf-8' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'pl_summary.csv';
  link.click();
  URL.revokeObjectURL(link.href);
});

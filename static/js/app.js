"use strict";

const TASK_INFO = {
  "MIT-BIH": {
    title: "MIT-BIH",
    description: "Five-class heartbeat classification",
  },
  PTB: {
    title: "PTB",
    description: "Binary Normal / Abnormal classification",
  },
};

const REQUIRED_SAMPLES = 187;
const SAMPLING_RATE_HZ = 125;

const state = {
  lastInput: null,
  lastResponse: null,
  busy: false,
};

const elements = {
  ecgInput: document.getElementById("ecg-input"),
  inputCount: document.getElementById("input-count"),
  inputValidation: document.getElementById("input-validation"),
  clearButton: document.getElementById("clear-button"),
  loadMitbihButton: document.getElementById("load-mitbih-button"),
  loadPtbButton: document.getElementById("load-ptb-button"),
  fileInput: document.getElementById("file-input"),
  browseButton: document.getElementById("browse-button"),
  dropZone: document.getElementById("drop-zone"),
  analyzeButton: document.getElementById("analyze-button"),
  formMessage: document.getElementById("form-message"),
  loadingPanel: document.getElementById("loading-panel"),
  emptyState: document.getElementById("empty-state"),
  resultsSection: document.getElementById("results-section"),
  resultsNote: document.getElementById("results-note"),
  resultCards: document.getElementById("result-cards"),
  waveformSvg: document.getElementById("waveform-svg"),
  waveformNote: document.getElementById("waveform-note"),
  showFullWaveform: document.getElementById("show-full-waveform"),
  effectiveLength: document.getElementById("effective-length"),
  totalTime: document.getElementById("total-time"),
  downloadButton: document.getElementById("download-button"),
  healthIndicator: document.getElementById("health-indicator"),
  healthText: document.getElementById("health-text"),
  main: document.getElementById("main-content"),
};

function fetchJson(url, options) {
  return fetch(url, options).then(async (response) => {
    const contentType = response.headers.get("content-type") || "";
    let data = null;

    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch (error) {
        data = null;
      }
    }

    if (!response.ok) {
      const message =
        data && typeof data.error === "string"
          ? data.error
          : `Request failed (HTTP ${response.status}).`;
      throw new Error(message);
    }

    if (data === null) {
      throw new Error("The server returned an unexpected response.");
    }

    return data;
  });
}

function setHealth(indicatorState, message) {
  elements.healthIndicator.dataset.state = indicatorState;
  elements.healthText.textContent = message;
}

async function checkHealth() {
  setHealth("checking", "Checking model readiness…");

  try {
    const data = await fetchJson("/api/health");
    const models = data.models || {};
    const loaded = Object.keys(models).filter(
      (task) => models[task] === "loaded"
    );
    const failed = Object.keys(models).filter(
      (task) => models[task] !== "loaded"
    );

    if (data.status === "ready" && loaded.length === 2) {
      setHealth("ready", "Models ready: MIT-BIH + PTB");
    } else if (loaded.length > 0) {
      setHealth(
        "degraded",
        `Model issue: ${failed.join(", ")} unavailable; ${loaded.join(", ")} ready`
      );
    } else {
      setHealth("error", "Models could not be loaded");
    }
  } catch (error) {
    setHealth("error", "Backend unavailable");
  }
}

function validateValues(values) {
  if (!Array.isArray(values)) {
    throw new Error("Input must be a JSON array of 187 numbers.");
  }

  if (values.length !== REQUIRED_SAMPLES) {
    throw new Error(
      `Expected ${REQUIRED_SAMPLES} values, received ${values.length}.`
    );
  }

  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];

    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(
        `Value ${index + 1} must be a finite number; NaN, infinity, booleans, strings and nested arrays are not accepted.`
      );
    }

    if (value < 0 || value > 1) {
      throw new Error(
        `Value ${index + 1} is outside the expected [0, 1] range.`
      );
    }
  }

  const minimum = Math.min(...values);
  const maximum = Math.max(...values);

  if (maximum - minimum === 0) {
    throw new Error("The ECG waveform is constant; a flat signal is not valid.");
  }

  return values;
}

function parseEcgInput(text) {
  if (!text.trim()) {
    throw new Error("Paste an ECG array or load an example first.");
  }

  let parsed;

  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error("Input is not valid JSON.");
  }

  return validateValues(parsed);
}

function setValidation(message, stateName) {
  elements.inputValidation.textContent = message;
  elements.inputValidation.classList.toggle(
    "is-valid",
    stateName === "valid"
  );
  elements.inputValidation.classList.toggle(
    "is-invalid",
    stateName === "invalid"
  );
}

function updateInputState() {
  const text = elements.ecgInput.value;

  if (!text.trim()) {
    elements.inputCount.textContent = "0 values";
    setValidation("Waiting for input.", "neutral");
    return;
  }

  let parsed;

  try {
    parsed = JSON.parse(text);
  } catch (error) {
    elements.inputCount.textContent = "—";
    setValidation("Input is not valid JSON.", "invalid");
    return;
  }

  if (!Array.isArray(parsed)) {
    elements.inputCount.textContent = "—";
    setValidation("Input must be a JSON array.", "invalid");
    return;
  }

  elements.inputCount.textContent = `${parsed.length} values`;

  try {
    validateValues(parsed);
    setValidation(
      `Valid: ${parsed.length} values in [0, 1].`,
      "valid"
    );
  } catch (error) {
    setValidation(error.message, "invalid");
  }
}

function showFormMessage(message, tone) {
  elements.formMessage.textContent = message;
  elements.formMessage.classList.toggle("is-error", tone === "error");
  elements.formMessage.classList.toggle("is-success", tone === "success");
}

function clearFormMessage() {
  elements.formMessage.textContent = "";
  elements.formMessage.classList.remove("is-error", "is-success");
}

function effectiveLength(values) {
  for (let index = values.length - 1; index >= 0; index -= 1) {
    if (values[index] !== 0) {
      return index + 1;
    }
  }

  return 0;
}

function clearResults() {
  state.lastResponse = null;
  state.lastInput = null;
  elements.resultCards.replaceChildren();
  elements.resultsSection.hidden = true;
  elements.downloadButton.disabled = true;
  elements.effectiveLength.textContent = "—";
  elements.totalTime.textContent = "—";
  elements.resultsNote.textContent = "";
  elements.waveformSvg.replaceChildren();
}

function invalidateResults() {
  if (state.lastResponse || !elements.resultsSection.hidden) {
    clearResults();
    elements.emptyState.hidden = false;
  }
}

function setLoading(isLoading) {
  state.busy = isLoading;
  elements.loadingPanel.hidden = !isLoading;
  elements.main.setAttribute("aria-busy", String(isLoading));

  const controls = [
    elements.analyzeButton,
    elements.ecgInput,
    elements.clearButton,
    elements.loadMitbihButton,
    elements.loadPtbButton,
    elements.browseButton,
    elements.fileInput,
    elements.showFullWaveform,
    ...document.querySelectorAll('input[name="model"]'),
  ];

  controls.forEach((control) => {
    control.disabled = isLoading;
  });

  if (isLoading) {
    elements.emptyState.hidden = true;
    elements.resultsSection.hidden = true;
    clearFormMessage();
  }
}

async function analyze() {
  if (state.busy) {
    return;
  }

  let values;

  try {
    values = parseEcgInput(elements.ecgInput.value);
  } catch (error) {
    setValidation(error.message, "invalid");
    showFormMessage(error.message, "error");
    elements.ecgInput.focus();
    return;
  }

  const selectionInput = document.querySelector(
    'input[name="model"]:checked'
  );
  const selection = selectionInput ? selectionInput.value : "both";

  clearResults();
  setLoading(true);

  try {
    const response = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ecg_values: values,
        model: selection,
      }),
    });

    if (!response.results || typeof response.results !== "object") {
      throw new Error("The server returned an unexpected prediction response.");
    }

    renderResults(response, values);
    state.lastResponse = response;
    state.lastInput = values;

    if (response.status === "partial") {
      showFormMessage(
        "One classifier could not complete. Successful results are shown below.",
        "error"
      );
    } else {
      showFormMessage("Prediction completed.", "success");
    }
  } catch (error) {
    clearResults();
    elements.emptyState.hidden = false;
    showFormMessage(error.message || "The prediction request failed.", "error");
  } finally {
    setLoading(false);
  }
}

function createElement(tagName, className, text) {
  const node = document.createElement(tagName);

  if (className) {
    node.className = className;
  }

  if (text !== undefined) {
    node.textContent = text;
  }

  return node;
}

function formatPercent(probability) {
  const percent = probability * 100;

  if (percent === 0) {
    return "0%";
  }

  if (percent < 0.01) {
    return "<0.01%";
  }

  if (percent < 1) {
    return `${percent.toFixed(2)}%`;
  }

  if (percent < 99.99) {
    return `${percent.toFixed(1)}%`;
  }

  if (percent < 100) {
    const precise = percent.toFixed(3);

    // Avoid displaying 100.0% for a probability that is merely close to 1.
    return precise === "100.000" ? ">99.999%" : `${precise}%`;
  }

  return "100%";
}

function createResultCard(task, result) {
  const info = TASK_INFO[task] || {
    title: task,
    description: "Heartbeat classification",
  };
  const card = createElement("article", "result-card");

  const top = createElement("div", "card-top");
  const heading = createElement("div");
  heading.append(
    createElement("p", "card-task", info.title),
    createElement("p", "card-task-description", info.description)
  );
  top.append(
    heading,
    createElement("span", "classifier-tag", result.classifier || "Classifier")
  );

  const prediction = createElement("div");
  prediction.append(
    createElement("p", "prediction-kicker", "Predicted class"),
    createElement("p", "predicted-class", result.predicted_class || "—")
  );

  const probability = createElement(
    "p",
    "predicted-probability",
    "Model probability: "
  );
  probability.append(
    document.createTextNode(
      `${formatPercent(Number(result.model_score) || 0)}`
    )
  );

  const probabilityList = createElement("div", "probability-list");
  const probabilities = result.probabilities || {};

  Object.keys(probabilities).forEach((className) => {
    const value = Number(probabilities[className]);
    const isPredicted = className === result.predicted_class;
    const row = createElement(
      "div",
      `probability-row${isPredicted ? " is-predicted" : ""}`
    );
    const track = createElement("div", "probability-track");
    const fill = createElement("span", "probability-fill");
    fill.style.width = `${Math.max(0, Math.min(100, value * 100))}%`;
    track.append(fill);
    row.append(
      createElement("span", "probability-name", className),
      track,
      createElement("span", "probability-value", formatPercent(value))
    );
    probabilityList.append(row);
  });

  const meta = createElement("div", "card-meta");
  const timeLabel = createElement("span");
  timeLabel.append(
    document.createTextNode("Inference time: "),
    createElement(
      "strong",
      "",
      `${Number(result.inference_time_ms || 0).toFixed(2)} ms`
    )
  );
  const inputLabel = createElement("span");
  inputLabel.append(
    document.createTextNode("Combined inputs: "),
    createElement(
      "strong",
      "",
      String(result.total_features || 259)
    )
  );
  meta.append(timeLabel, inputLabel);

  card.append(top, prediction, probability, probabilityList, meta);
  return card;
}

function createErrorCard(task, message) {
  const info = TASK_INFO[task] || {
    title: task,
    description: "Heartbeat classification",
  };
  const card = createElement("article", "result-card is-error");

  const top = createElement("div", "card-top");
  const heading = createElement("div");
  heading.append(
    createElement("p", "card-task", info.title),
    createElement("p", "card-task-description", info.description)
  );
  top.append(heading, createElement("span", "classifier-tag", "Error"));

  card.append(
    top,
    createElement("p", "prediction-kicker", "Classification incomplete"),
    createElement("p", "card-error", message)
  );

  return card;
}

function renderResults(response, values) {
  elements.resultCards.replaceChildren();

  Object.entries(response.results).forEach(([task, result]) => {
    if (result && result.status === "error") {
      elements.resultCards.append(
        createErrorCard(task, result.error || "Classification failed.")
      );
    } else if (result) {
      elements.resultCards.append(createResultCard(task, result));
    }
  });

  if (elements.resultCards.children.length === 0) {
    throw new Error("No predictions were returned.");
  }

  const length = effectiveLength(values);
  const totalTime = Number(response.total_processing_time_ms);

  elements.effectiveLength.textContent = `${length} / ${REQUIRED_SAMPLES}`;
  elements.totalTime.textContent = Number.isFinite(totalTime)
    ? `${totalTime.toFixed(2)} ms`
    : "—";
  elements.resultsNote.textContent =
    response.status === "partial"
      ? "Some classifiers completed successfully."
      : "Each classifier is reported independently.";

  elements.showFullWaveform.checked = false;
  elements.resultsSection.hidden = false;
  renderWaveform(values, false);
  elements.emptyState.hidden = true;
  elements.downloadButton.disabled = false;
}

function svgNode(tagName, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tagName);

  Object.entries(attributes || {}).forEach(([key, value]) => {
    node.setAttribute(key, String(value));
  });

  return node;
}

function renderWaveform(values, showFull) {
  const svg = elements.waveformSvg;
  const frameWidth = elements.waveformSvg.parentElement.clientWidth;
  const fallbackWidth = Math.max(300, window.innerWidth - 60);
  const width = Math.round(
    Math.min(1000, Math.max(300, frameWidth || fallbackWidth))
  );
  const compact = width < 600;
  const height = compact ? 300 : 320;
  const margin = compact
    ? { left: 58, right: 16, top: 18, bottom: 54 }
    : { left: 66, right: 22, top: 18, bottom: 54 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const effective = effectiveLength(values);
  const sampleCount = showFull ? values.length : effective;
  const duration = Math.max(sampleCount, 1) / SAMPLING_RATE_HZ;

  const title = svgNode("title", { id: "waveform-title" });
  title.textContent = "Submitted ECG waveform";
  const description = svgNode("desc", { id: "waveform-desc" });
  description.textContent = showFull
    ? "Line plot of all 187 normalized ECG values, including trailing padding."
    : `Line plot of ${effective} normalized ECG values with trailing padding hidden.`;

  const grid = svgNode("g");
  const axis = svgNode("g");
  const plot = svgNode("g");

  const xPosition = (time) =>
    margin.left + (time / duration) * plotWidth;
  const yPosition = (amplitude) =>
    margin.top + (1 - amplitude) * plotHeight;

  for (let time = 0; time <= duration + 1e-9; time += 0.04) {
    const isMajor = Math.abs(time / 0.2 - Math.round(time / 0.2)) < 1e-6;
    grid.append(
      svgNode("line", {
        x1: xPosition(time),
        y1: margin.top,
        x2: xPosition(time),
        y2: margin.top + plotHeight,
        class: isMajor ? "grid-major" : "grid-minor",
      })
    );
  }

  for (let amplitude = 0; amplitude <= 1 + 1e-9; amplitude += 0.1) {
    const isMajor =
      Math.abs(amplitude / 0.2 - Math.round(amplitude / 0.2)) < 1e-6;
    grid.append(
      svgNode("line", {
        x1: margin.left,
        y1: yPosition(amplitude),
        x2: margin.left + plotWidth,
        y2: yPosition(amplitude),
        class: isMajor ? "grid-major" : "grid-minor",
      })
    );
  }

  axis.append(
    svgNode("line", {
      x1: margin.left,
      y1: margin.top,
      x2: margin.left,
      y2: margin.top + plotHeight,
      class: "axis-line",
    }),
    svgNode("line", {
      x1: margin.left,
      y1: margin.top + plotHeight,
      x2: margin.left + plotWidth,
      y2: margin.top + plotHeight,
      class: "axis-line",
    })
  );

  for (let tick = 0; tick <= duration + 1e-9; tick += 0.2) {
    const label = svgNode("text", {
      x: xPosition(tick),
      y: margin.top + plotHeight + 20,
      class: "axis-label",
      "text-anchor": "middle",
    });
    label.textContent = tick.toFixed(1);
    axis.append(label);
  }

  for (let tick = 0; tick <= 1 + 1e-9; tick += 0.2) {
    const label = svgNode("text", {
      x: margin.left - 10,
      y: yPosition(tick) + 4,
      class: "axis-label",
      "text-anchor": "end",
    });
    label.textContent = tick.toFixed(1);
    axis.append(label);
  }

  const xTitle = svgNode("text", {
    x: margin.left + plotWidth / 2,
    y: height - 10,
    class: "axis-title",
    "text-anchor": "middle",
  });
  xTitle.textContent = "Time (seconds)";

  const yTitle = svgNode("text", {
    x: 16,
    y: margin.top + plotHeight / 2,
    class: "axis-title",
    "text-anchor": "middle",
    transform: `rotate(-90 16 ${margin.top + plotHeight / 2})`,
  });
  yTitle.textContent = "Normalized amplitude";

  axis.append(xTitle, yTitle);

  const points = [];

  for (let index = 0; index < sampleCount; index += 1) {
    const time = index / SAMPLING_RATE_HZ;
    points.push(`${xPosition(time)},${yPosition(values[index])}`);
  }

  plot.append(
    svgNode("polyline", {
      points: points.join(" "),
      class: "wave-line",
    })
  );

  svg.replaceChildren(title, description, grid, plot, axis);

  if (showFull) {
    elements.waveformNote.textContent =
      "Showing all 187 values, including trailing zero padding.";
  } else if (effective < values.length) {
    elements.waveformNote.textContent =
      `Showing ${effective} of 187 values. Trailing zero padding is hidden for visualization only; the classifier input is unchanged.`;
  } else {
    elements.waveformNote.textContent =
      "No trailing zero padding was detected; all 187 values are shown.";
  }
}

function handleFile(file) {
  if (!file) {
    return;
  }

  if (!file.name.toLowerCase().endsWith(".json")) {
    showFormMessage("Please choose a .json file.", "error");
    return;
  }

  file
    .text()
    .then((text) => {
      let parsed;

      try {
        parsed = JSON.parse(text);
      } catch (error) {
        throw new Error("The selected file does not contain valid JSON.");
      }

      if (!Array.isArray(parsed)) {
        throw new Error("The selected JSON file must contain an array.");
      }

      elements.ecgInput.value = JSON.stringify(parsed, null, 2);
      updateInputState();
      invalidateResults();
      clearFormMessage();
      showFormMessage(`Loaded ${file.name}.`, "success");
      elements.ecgInput.focus();
    })
    .catch((error) => {
      showFormMessage(error.message, "error");
    });
}

async function loadExample(task) {
  const endpoint = task === "MIT-BIH" ? "mitbih" : "ptb";
  clearFormMessage();

  try {
    const data = await fetchJson(`/api/examples/${endpoint}`);
    elements.ecgInput.value = JSON.stringify(data.ecg_values, null, 2);
    updateInputState();
    invalidateResults();
    clearFormMessage();
    showFormMessage(`Loaded the ${task} example heartbeat.`, "success");
  } catch (error) {
    showFormMessage(error.message, "error");
  }
}

function downloadResults() {
  if (!state.lastResponse) {
    return;
  }

  const blob = new Blob(
    [JSON.stringify(state.lastResponse, null, 2)],
    { type: "application/json" }
  );
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stamp = new Date()
    .toISOString()
    .replace(/[:.]/g, "-");

  link.href = url;
  link.download = `beat-by-beat-prediction-${stamp}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

elements.ecgInput.addEventListener("input", () => {
  updateInputState();
  invalidateResults();
});

elements.clearButton.addEventListener("click", () => {
  elements.ecgInput.value = "";
  updateInputState();
  clearResults();
  elements.emptyState.hidden = false;
  clearFormMessage();
  elements.ecgInput.focus();
});

elements.loadMitbihButton.addEventListener("click", () => {
  loadExample("MIT-BIH");
});

elements.loadPtbButton.addEventListener("click", () => {
  loadExample("PTB");
});

elements.browseButton.addEventListener("click", () => {
  elements.fileInput.click();
});

elements.fileInput.addEventListener("change", () => {
  const file = elements.fileInput.files && elements.fileInput.files[0];
  handleFile(file);
  elements.fileInput.value = "";
});

["dragenter", "dragover"].forEach((eventName) => {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.add("is-dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.remove("is-dragging");
  });
});

elements.dropZone.addEventListener("drop", (event) => {
  const files = event.dataTransfer && event.dataTransfer.files;
  handleFile(files && files[0]);
});

elements.analyzeButton.addEventListener("click", analyze);

elements.showFullWaveform.addEventListener("change", () => {
  if (state.lastInput) {
    renderWaveform(state.lastInput, elements.showFullWaveform.checked);
  }
});

elements.downloadButton.addEventListener("click", downloadResults);

let resizeTimer = null;

window.addEventListener("resize", () => {
  if (!state.lastInput || elements.resultsSection.hidden) {
    return;
  }

  window.clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    renderWaveform(state.lastInput, elements.showFullWaveform.checked);
  }, 150);
});

checkHealth();
updateInputState();

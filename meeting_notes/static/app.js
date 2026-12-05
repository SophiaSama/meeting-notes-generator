const COLOR_SCHEME_KEY = "meeting-notes-color-scheme";
const EXPORT_THEME_KEY = "meeting-notes-export-theme";

const state = {
  sessionId: null,
  config: null,
  sourceTab: "recording",
  hasRecording: false,
  hasTranscript: false,
  isGenerating: false,
  providerOverride: {
    baseUrl: "",
    apiKey: "",
    model: "",
    reasoningEffort: "none",
  },
  providerConfigured: false,
  providerConnectedModel: "",
  notesMarkdown: "",
  notesVersions: [],
  activeGenerationId: null,
  stagedChatAttachments: [],
  obsidianPrepared: null,
  exportTheme: "default",
  exportMode: "auto",
  previewRequestSeq: 0,
  eventSource: null,
  elapsedTimer: null,
  startedAtMs: 0,
};

const el = {
  colorMeta: document.querySelector('meta[name="color-scheme"]'),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  providerPill: document.getElementById("provider-pill"),
  providerPillText: document.getElementById("provider-pill-text"),
  resetBtn: document.getElementById("reset-btn"),
  sourceTabRecording: document.getElementById("source-tab-recording"),
  sourceTabTranscript: document.getElementById("source-tab-transcript"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  dropzoneTitle: document.getElementById("dropzone-title"),
  dropzoneHint: document.getElementById("dropzone-hint"),
  activeFileCard: document.getElementById("active-file-card"),
  activeFileBadge: document.getElementById("active-file-badge"),
  activeFileName: document.getElementById("active-file-name"),
  activeFileSize: document.getElementById("active-file-size"),
  removeFileBtn: document.getElementById("remove-file-btn"),
  duplicateNotice: document.getElementById("duplicate-notice"),
  notesStyleSelect: document.getElementById("notes-style-select"),
  languageSelect: document.getElementById("language-select"),
  captureDetails: document.getElementById("capture-details"),
  captureSummaryMeta: document.getElementById("capture-summary-meta"),
  intervalSlider: document.getElementById("interval-slider"),
  intervalValue: document.getElementById("interval-value"),
  maxFramesSlider: document.getElementById("max-frames-slider"),
  maxFramesValue: document.getElementById("max-frames-value"),
  captureHint: document.getElementById("capture-hint"),
  unconfiguredHint: document.getElementById("unconfigured-hint"),
  openProviderInlineBtn: document.getElementById("open-provider-inline-btn"),
  generateBtn: document.getElementById("generate-btn"),
  generateBtnLabel: document.getElementById("generate-btn-label"),
  errorBanner: document.getElementById("error-banner"),
  errorCause: document.getElementById("error-cause"),
  errorFix: document.getElementById("error-fix"),
  dismissErrorBtn: document.getElementById("dismiss-error-btn"),
  emptyState: document.getElementById("empty-state"),
  progressState: document.getElementById("progress-state"),
  progressStageTitle: document.getElementById("progress-stage-title"),
  progressElapsed: document.getElementById("progress-elapsed"),
  progressSteps: Array.from(document.querySelectorAll("#progress-steps .progress-step")),
  resultsState: document.getElementById("results-state"),
  tabButtons: Array.from(document.querySelectorAll(".results-tabs .tab-btn")),
  tabPanels: Array.from(document.querySelectorAll(".tab-panel")),
  tabBtnScreenshots: document.getElementById("tab-btn-screenshots"),
  copyMdBtn: document.getElementById("copy-md-btn"),
  exportPreviewBtn: document.getElementById("export-preview-btn"),
  downloadHtmlBtn: document.getElementById("download-html-btn"),
  exportObsidianBtn: document.getElementById("export-obsidian-btn"),
  renderedNotesArticle: document.getElementById("rendered-notes-article"),
  markdownOutput: document.getElementById("markdown-output"),
  screenshotsGrid: document.getElementById("screenshots-grid"),
  chatVersionBar: document.getElementById("chat-version-bar"),
  notesVersionSelect: document.getElementById("notes-version-select"),
  chatBudgetStatus: document.getElementById("chat-budget-status"),
  chatMessages: document.getElementById("chat-messages"),
  chatEmptyHint: document.getElementById("chat-empty-hint"),
  chatStarters: document.getElementById("chat-starters"),
  chatForm: document.getElementById("chat-form"),
  chatAttachmentsList: document.getElementById("chat-attachments-list"),
  chatAttachInput: document.getElementById("chat-attach-input"),
  chatAttachBtn: document.getElementById("chat-attach-btn"),
  chatInput: document.getElementById("chat-input"),
  sendChatBtn: document.getElementById("send-chat-btn"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
  providerDialog: document.getElementById("provider-dialog"),
  providerBaseUrl: document.getElementById("provider-base-url"),
  providerApiKey: document.getElementById("provider-api-key"),
  toggleKeyVisibility: document.getElementById("toggle-key-visibility"),
  providerModel: document.getElementById("provider-model"),
  providerReasoning: document.getElementById("provider-reasoning"),
  testConnectionBtn: document.getElementById("test-connection-btn"),
  testConnectionResult: document.getElementById("test-connection-result"),
  envDefaultsList: document.getElementById("env-defaults-list"),
  exportPreviewDialog: document.getElementById("export-preview-dialog"),
  exportModeBtns: Array.from(document.querySelectorAll("[data-export-mode]")),
  exportThemeGallery: document.getElementById("export-theme-gallery"),
  exportPreviewStatus: document.getElementById("export-preview-status"),
  exportPreviewFrame: document.getElementById("export-preview-frame"),
  modalDownloadHtmlBtn: document.getElementById("modal-download-html-btn"),
  lightboxDialog: document.getElementById("lightbox-dialog"),
  lightboxCaption: document.getElementById("lightbox-caption"),
  lightboxImg: document.getElementById("lightbox-img"),
  obsidianDialog: document.getElementById("obsidian-dialog"),
  obsidianVaultPath: document.getElementById("obsidian-vault-path"),
  obsidianBrowseBtn: document.getElementById("obsidian-browse-btn"),
  obsidianPrefixInput: document.getElementById("obsidian-prefix-input"),
  obsidianStatus: document.getElementById("obsidian-status"),
  obsidianWarning: document.getElementById("obsidian-warning"),
  obsidianFaqGroup: document.getElementById("obsidian-faq-group"),
  obsidianFaqInput: document.getElementById("obsidian-faq-input"),
  obsidianCancelBtn: document.getElementById("obsidian-cancel-btn"),
  obsidianPrepareBtn: document.getElementById("obsidian-prepare-btn"),
  obsidianConfirmBtn: document.getElementById("obsidian-confirm-btn"),
};

// ---------------------------------------------------------------------------
// Modern Top-Layer Dialog Helpers (light-dismiss + Safari/Firefox exit fallback)
// ---------------------------------------------------------------------------
let supportsDisplayTransition;
function canTransitionDisplay() {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return supportsDisplayTransition;
}

function supportsTopLayerExit() {
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

async function closeTopLayer(dialog) {
  if (!dialog.open) return;
  if (!supportsTopLayerExit()) {
    dialog.setAttribute("data-closing", "");
    const animations = dialog.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 400)),
      ]);
    }
    if (!dialog.hasAttribute("data-closing")) return;
    dialog.removeAttribute("data-closing");
  }
  dialog.close();
}

function wireDialog(dialog) {
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    closeTopLayer(dialog);
  });

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) {
        closeTopLayer(dialog);
      }
    });
  }
}

// ---------------------------------------------------------------------------
// Two-state system-aware Light/Dark toggle
// ---------------------------------------------------------------------------
function getSystemScheme() {
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function getRenderedScheme() {
  const content = el.colorMeta.getAttribute("content");
  if (content === "light" || content === "dark") return content;
  return getSystemScheme();
}

function updateThemeToggleA11y() {
  const rendered = getRenderedScheme();
  const next = rendered === "dark" ? "light" : "dark";
  el.themeToggleBtn.setAttribute("aria-label", `Theme: ${rendered} (switch to ${next})`);
}

function applyStoredColorScheme(scheme) {
  if (scheme === "light" || scheme === "dark") {
    el.colorMeta.setAttribute("content", scheme);
  } else {
    el.colorMeta.setAttribute("content", "light dark");
  }
  updateThemeToggleA11y();
  if (el.exportPreviewDialog.open && state.exportMode === "auto") {
    renderThemeGallery();
  }
}

function toggleColorScheme() {
  const rendered = getRenderedScheme();
  const target = rendered === "dark" ? "light" : "dark";
  const systemScheme = getSystemScheme();
  if (target === systemScheme) {
    try {
      localStorage.removeItem(COLOR_SCHEME_KEY);
    } catch (e) {}
    applyStoredColorScheme(null);
  } else {
    try {
      localStorage.setItem(COLOR_SCHEME_KEY, target);
    } catch (e) {}
    applyStoredColorScheme(target);
  }
}

// ---------------------------------------------------------------------------
// Utilities & Safe Formatting
// ---------------------------------------------------------------------------
function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val >= 10 || idx === 0 ? Math.round(val) : val.toFixed(1)} ${units[idx]}`;
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.round(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return mins > 0 ? `${mins}m ${String(secs).padStart(2, "0")}s` : `${secs}s`;
}

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function splitTableRow(line) {
  let raw = line.trim();
  if (raw.startsWith("|")) raw = raw.slice(1);
  if (raw.endsWith("|") && !raw.endsWith("\\|")) raw = raw.slice(0, -1);

  const cells = [];
  let buf = "";
  for (let i = 0; i < raw.length; i += 1) {
    if (raw[i] === "\\" && raw[i + 1] === "|") {
      buf += "|";
      i += 1;
      continue;
    }
    if (raw[i] === "|") {
      cells.push(buf.trim());
      buf = "";
    } else {
      buf += raw[i];
    }
  }
  cells.push(buf.trim());
  return cells;
}

function parseTableAlignments(line) {
  const stripped = line.trim();
  if (!stripped.includes("|")) return null;
  const cells = splitTableRow(stripped);
  if (!cells.length) return null;
  if (cells.length === 1 && !(stripped.startsWith("|") && stripped.endsWith("|"))) return null;
  const alignments = [];
  for (const cell of cells) {
    if (!/^:?-{1,}:?$/.test(cell)) return null;
    if (cell.startsWith(":") && cell.endsWith(":")) alignments.push("center");
    else if (cell.startsWith(":")) alignments.push("left");
    else if (cell.endsWith(":")) alignments.push("right");
    else alignments.push(null);
  }
  return alignments;
}

function renderSafeMarkdown(rawText) {
  const escaped = escapeHtml(rawText);
  const lines = escaped.split(/\r?\n/);
  const blocks = [];
  let inList = false;

  const inline = (line) => {
    const codeSpans = [];
    let out = line.replace(/`([^`]+)`/g, (_, code) => {
      codeSpans.push(`<code>${code}</code>`);
      return `\u0000CODE${codeSpans.length - 1}\u0000`;
    });
    out = out
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
    codeSpans.forEach((snippet, idx) => {
      out = out.replace(`\u0000CODE${idx}\u0000`, snippet);
    });
    return out;
  };

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();

    if (trimmed.includes("|") && !trimmed.startsWith("#") && !trimmed.startsWith("&gt;")) {
      let sepIdx = i + 1;
      if (sepIdx < lines.length && lines[sepIdx].trim() === "") sepIdx += 1;
      const alignments = sepIdx < lines.length ? parseTableAlignments(lines[sepIdx]) : null;
      if (alignments) {
        const headers = splitTableRow(trimmed);
        if (
          headers.length === alignments.length &&
          (headers.length > 1 || (trimmed.startsWith("|") && trimmed.endsWith("|")))
        ) {
          if (inList) {
            blocks.push("</ul>");
            inList = false;
          }
          const rows = [];
          let k = sepIdx + 1;
          while (k < lines.length) {
            const rowTrimmed = lines[k].trim();
            if (rowTrimmed === "") {
              if (
                k + 1 < lines.length &&
                lines[k + 1].includes("|") &&
                !lines[k + 1].trim().startsWith("#") &&
                !lines[k + 1].trim().startsWith("&gt;") &&
                !parseTableAlignments(lines[k + 1])
              ) {
                k += 1;
                continue;
              }
              break;
            }
            if (rowTrimmed.includes("|") && !rowTrimmed.startsWith("#") && !rowTrimmed.startsWith("&gt;")) {
              rows.push(splitTableRow(rowTrimmed));
              k += 1;
            } else {
              break;
            }
          }
          const alignAttr = (idx) => (alignments[idx] ? ` style="text-align:${alignments[idx]}"` : "");
          const ths = headers
            .map((h, idx) => `<th scope="col"${alignAttr(idx)}>${inline(h)}</th>`)
            .join("");
          const trs = rows
            .map((row) => {
              const cells = headers.map((_, idx) => row[idx] ?? "");
              return `<tr>${cells.map((c, idx) => `<td${alignAttr(idx)}>${inline(c)}</td>`).join("")}</tr>`;
            })
            .join("");
          blocks.push(
            `<div tabindex="0" role="region" aria-label="Table" class="table-wrapper"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`,
          );
          i = k - 1;
          continue;
        }
      }
    }

    const listMatch = trimmed.match(/^(?:[-*]|\d+\.)\s+(.*)$/);
    if (listMatch) {
      if (!inList) {
        blocks.push("<ul>");
        inList = true;
      }
      blocks.push(`<li>${inline(listMatch[1])}</li>`);
      continue;
    }
    if (inList) {
      blocks.push("</ul>");
      inList = false;
    }
    if (trimmed === "") continue;
    if (trimmed.startsWith("### ")) {
      blocks.push(`<p><strong>${inline(trimmed.slice(4))}</strong></p>`);
    } else if (trimmed.startsWith("## ")) {
      blocks.push(`<p><strong>${inline(trimmed.slice(3))}</strong></p>`);
    } else {
      blocks.push(`<p>${inline(trimmed)}</p>`);
    }
  }
  if (inList) blocks.push("</ul>");
  return blocks.join("") || "<p></p>";
}

// ---------------------------------------------------------------------------
// Provider UI & Sync
// ---------------------------------------------------------------------------
function getEffectiveProviderPayload() {
  return {
    base_url: state.providerOverride.baseUrl,
    api_key: state.providerOverride.apiKey || null,
    model: state.providerOverride.model,
    reasoning_effort: state.providerOverride.reasoningEffort,
  };
}

function syncProviderUI() {
  const hasKey = state.providerConfigured || Boolean(state.providerOverride.apiKey.trim());
  const modelName = (state.providerConnectedModel || state.providerOverride.model || "").trim();

  el.providerPill.classList.toggle("is-connected", hasKey);
  el.providerPill.classList.toggle("is-unconfigured", !hasKey);
  el.providerPillText.textContent = hasKey
    ? modelName
      ? `Connected · ${modelName}`
      : "Connected"
    : "Not configured — Set up";

  el.unconfiguredHint.hidden = hasKey;
}

async function testConnection() {
  el.testConnectionBtn.disabled = true;
  el.testConnectionResult.textContent = "Testing...";
  try {
    const resp = await fetch("/api/test-connection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getEffectiveProviderPayload()),
    });
    const data = await resp.json();
    el.testConnectionResult.textContent = data.message || "";
    if (data.ok) {
      state.providerConfigured = true;
      state.providerConnectedModel = data.model || state.providerOverride.model;
    } else {
      state.providerConfigured = Boolean(state.providerOverride.apiKey.trim());
      state.providerConnectedModel = "";
    }
    syncProviderUI();
  } catch (err) {
    el.testConnectionResult.textContent = `Connection test failed: ${err.message}`;
  } finally {
    el.testConnectionBtn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Source & Upload Controls
// ---------------------------------------------------------------------------
function updateSourceUI() {
  const isRec = state.sourceTab === "recording";
  el.sourceTabRecording.classList.toggle("is-active", isRec);
  el.sourceTabRecording.setAttribute("aria-selected", String(isRec));
  el.sourceTabTranscript.classList.toggle("is-active", !isRec);
  el.sourceTabTranscript.setAttribute("aria-selected", String(!isRec));

  el.dropzoneTitle.textContent = isRec ? "Drop a Recording here" : "Drop a Transcript here";
  el.dropzoneHint.textContent = isRec
    ? "Video file, or drop a .txt / .md / .rtf Transcript"
    : "Text file (.txt, .md, .rtf), or drop a Recording";
  el.fileInput.accept = isRec ? "video/*,.txt,.md,.rtf" : ".txt,.md,.rtf,video/*";

  const transcriptOnly = state.hasTranscript && !state.hasRecording;
  el.captureDetails.hidden = transcriptOnly;
}

function updateCaptureSummary() {
  const interval = el.intervalSlider.value;
  const maxFrames = el.maxFramesSlider.value;
  el.intervalValue.textContent = `${interval}s`;
  el.maxFramesValue.textContent = String(maxFrames);
  el.captureSummaryMeta.textContent = `Every ${interval}s · max ${maxFrames}`;
}

async function uploadSelectedFile(file) {
  if (!file || !state.sessionId) return;
  hideErrorBanner();
  const form = new FormData();
  form.append("file", file);
  form.append("kind", "auto");

  try {
    const resp = await fetch(`/api/sessions/${state.sessionId}/upload`, {
      method: "POST",
      body: form,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "Upload failed");
    }
    const data = await resp.json();
    state.hasRecording = Boolean(data.has_recording);
    state.hasTranscript = Boolean(data.has_transcript);
    state.sourceTab = data.kind === "transcript" ? "transcript" : "recording";

    el.activeFileBadge.textContent = data.kind === "transcript" ? "Transcript" : "Recording";
    el.activeFileName.textContent = data.filename;
    el.activeFileSize.textContent = formatBytes(data.size_bytes);
    el.activeFileCard.hidden = false;

    if (data.duplicate?.detected) {
      el.duplicateNotice.textContent = data.duplicate.message;
      el.duplicateNotice.hidden = false;
    } else {
      el.duplicateNotice.textContent = "";
      el.duplicateNotice.hidden = true;
    }

    if (data.recommendation) {
      el.intervalSlider.value = String(data.recommendation.interval_seconds);
      el.maxFramesSlider.value = String(data.recommendation.max_frames);
      updateCaptureSummary();
      el.captureHint.innerHTML =
        `<strong>Recommended:</strong> every ${escapeHtml(data.recommendation.interval_seconds)}s, ` +
        `up to ${escapeHtml(data.recommendation.max_frames)} screenshots ` +
        `for a ${escapeHtml(data.recommendation.duration_str)} Recording ` +
        `(~${escapeHtml(data.recommendation.estimated_mb)} MB of ${escapeHtml(data.recommendation.budget_mb)} MB).`;
      el.captureHint.hidden = false;
    } else {
      el.captureHint.hidden = true;
      el.captureHint.innerHTML = "";
    }

    updateSourceUI();
  } catch (err) {
    showErrorBanner("Upload failed.", err.message);
  }
}

async function removeUploadedFile() {
  if (!state.sessionId) return;
  const kind = state.hasRecording ? "recording" : state.hasTranscript ? "transcript" : null;
  if (!kind) return;

  const resp = await fetch(`/api/sessions/${state.sessionId}/upload/${kind}`, {
    method: "DELETE",
  });
  if (resp.ok) {
    const data = await resp.json();
    state.hasRecording = Boolean(data.has_recording);
    state.hasTranscript = Boolean(data.has_transcript);
  } else {
    state.hasRecording = false;
    state.hasTranscript = false;
  }
  el.fileInput.value = "";
  el.activeFileCard.hidden = true;
  el.duplicateNotice.hidden = true;
  el.captureHint.hidden = true;
  updateSourceUI();
}

// ---------------------------------------------------------------------------
// Results Pane State Machine (empty | generating | populated | error)
// ---------------------------------------------------------------------------
function showErrorBanner(cause, fix) {
  el.errorCause.textContent = cause || "An unexpected error occurred.";
  el.errorFix.textContent = fix || "Check Provider Settings and try again.";
  el.errorBanner.hidden = false;
}

function hideErrorBanner() {
  el.errorBanner.hidden = true;
}

function setPanePhase(phase) {
  el.emptyState.hidden = phase !== "empty" && phase !== "error";
  el.progressState.hidden = phase !== "generating";
  el.resultsState.hidden = phase !== "populated";
}

function updateProgressCard(stage, elapsedSeconds, transcriptOnly) {
  const order = ["Extracting Screenshots", "Transcribing", "Summarizing", "Done"];
  const activeIdx = order.indexOf(stage);
  const isDone = stage === "Done";

  el.progressStageTitle.textContent = stage;
  el.progressElapsed.textContent = formatElapsed(elapsedSeconds);

  el.progressSteps.forEach((stepEl, idx) => {
    const badge = stepEl.querySelector(".step-badge");
    const dot = stepEl.querySelector(".step-dot");
    stepEl.classList.remove("is-active", "is-completed", "is-skipped");
    badge.hidden = true;

    if (transcriptOnly && idx < 2) {
      stepEl.classList.add("is-skipped");
      dot.textContent = "–";
      badge.hidden = false;
    } else if (isDone || (activeIdx >= 0 && idx < activeIdx)) {
      stepEl.classList.add("is-completed");
      dot.textContent = "✓";
    } else if (idx === activeIdx) {
      stepEl.classList.add("is-active");
      dot.textContent = String(idx + 1);
    } else {
      dot.textContent = String(idx + 1);
    }
  });
}

function selectResultTab(tabId) {
  el.tabButtons.forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  el.tabPanels.forEach((panel) => {
    const active = panel.id === `panel-${tabId}`;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
}

function stopProgressTimers() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.elapsedTimer) {
    clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }
}

function setGeneratingLock(locked) {
  state.isGenerating = locked;
  el.generateBtn.disabled = locked;
  el.generateBtn.classList.toggle("is-loading", locked);
  el.generateBtnLabel.textContent = locked ? "Generating..." : "Generate Meeting Notes";
}

async function startGeneration() {
  if (state.isGenerating || !state.sessionId) return;

  const hasKey = state.providerConfigured || Boolean(state.providerOverride.apiKey.trim());
  if (!hasKey) {
    el.providerDialog.showModal();
    return;
  }

  hideErrorBanner();
  stopProgressTimers();

  const transcriptOnly = state.hasTranscript && !state.hasRecording;
  const initialStage = transcriptOnly ? "Summarizing" : "Extracting Screenshots";
  state.startedAtMs = performance.now();
  setGeneratingLock(true);
  setPanePhase("generating");
  updateProgressCard(initialStage, 0, transcriptOnly);

  let currentStage = initialStage;
  state.elapsedTimer = setInterval(() => {
    const secs = (performance.now() - state.startedAtMs) / 1000;
    el.progressElapsed.textContent = formatElapsed(secs);
  }, 1000);

  try {
    const payload = {
      ...getEffectiveProviderPayload(),
      interval_seconds: Number(el.intervalSlider.value),
      max_frames: Number(el.maxFramesSlider.value),
      notes_style: el.notesStyleSelect.value,
      output_language: el.languageSelect.value,
    };

    const resp = await fetch(`/api/sessions/${state.sessionId}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "Unable to start generation.");
    }

    const { job_id: jobId } = await resp.json();
    const es = new EventSource(`/api/sessions/${state.sessionId}/jobs/${jobId}/events`);
    state.eventSource = es;

    es.addEventListener("progress", (ev) => {
      const data = JSON.parse(ev.data);
      currentStage = data.stage || currentStage;
      const elapsed =
        typeof data.elapsed_seconds === "number"
          ? data.elapsed_seconds
          : (performance.now() - state.startedAtMs) / 1000;
      updateProgressCard(currentStage, elapsed, Boolean(data.transcript_only));
    });

    es.addEventListener("complete", (ev) => {
      const data = JSON.parse(ev.data);
      stopProgressTimers();
      setGeneratingLock(false);
      renderPopulatedResults(data);
    });

    es.addEventListener("error", (ev) => {
      if (ev.data) {
        const data = JSON.parse(ev.data);
        stopProgressTimers();
        setGeneratingLock(false);
        if (data.preserve_results) {
          setPanePhase("populated");
          updateNotesVersionBar(data.versions || state.notesVersions, data.active_generation_id || state.activeGenerationId, data.budget_status || "");
          renderChatHistory(data.chat_history || []);
        } else {
          state.notesVersions = [];
          state.activeGenerationId = null;
          updateNotesVersionBar([], null, "");
          resetObsidianPendingUI();
          setPanePhase("error");
        }
        showErrorBanner(data.cause, data.fix);
      } else if (es.readyState === EventSource.CLOSED) {
        stopProgressTimers();
        setGeneratingLock(false);
      }
    });
  } catch (err) {
    stopProgressTimers();
    setGeneratingLock(false);
    setPanePhase("error");
    showErrorBanner(err.message, "Check Provider Settings and uploaded file, then try again.");
  }
}

function updateNotesVersionBar(versions, activeId, budgetStatus) {
  state.notesVersions = Array.isArray(versions) ? versions : [];
  state.activeGenerationId = activeId || null;

  el.notesVersionSelect.innerHTML = "";
  state.notesVersions.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v.generation_id;
    opt.textContent = v.version_label || v.generation_id;
    if (v.generation_id === state.activeGenerationId) opt.selected = true;
    el.notesVersionSelect.appendChild(opt);
  });

  const hasVersions = state.notesVersions.length > 0;
  el.chatVersionBar.hidden = !hasVersions && !budgetStatus;
  el.notesVersionSelect.hidden = !hasVersions;
  if (budgetStatus) {
    el.chatBudgetStatus.textContent = budgetStatus;
    el.chatBudgetStatus.hidden = false;
  } else {
    el.chatBudgetStatus.textContent = "";
    el.chatBudgetStatus.hidden = true;
  }
}

function renderPopulatedResults(data) {
  state.notesMarkdown = data.notes_markdown || "";
  el.renderedNotesArticle.innerHTML = data.preview_html || "";
  el.markdownOutput.textContent = state.notesMarkdown;

  const shots = Array.isArray(data.screenshots) ? data.screenshots : [];
  el.screenshotsGrid.innerHTML = "";
  if (shots.length > 0) {
    el.tabBtnScreenshots.hidden = false;
    shots.forEach((shot) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "shot-card";
      btn.innerHTML = `<img src="${escapeHtml(shot.url)}" alt="${escapeHtml(shot.caption)}"><div class="shot-caption">${escapeHtml(shot.caption)}</div>`;
      btn.addEventListener("click", () => {
        el.lightboxImg.src = shot.url;
        el.lightboxImg.alt = shot.caption;
        el.lightboxCaption.textContent = shot.caption;
        el.lightboxDialog.showModal();
      });
      el.screenshotsGrid.appendChild(btn);
    });
  } else {
    el.tabBtnScreenshots.hidden = true;
  }

  state.stagedChatAttachments = [];
  renderStagedAttachments();
  updateNotesVersionBar(data.versions || [], data.active_generation_id || null, data.budget_status || "");
  renderChatHistory(data.chat_history || []);
  el.chatInput.value = "";
  el.chatStarters.hidden = false;
  resetObsidianPendingUI();
  selectResultTab("rendered");
  setPanePhase("populated");
}

// ---------------------------------------------------------------------------
// Meeting Chat (Versioned + Multimodal Chat Attachments)
// ---------------------------------------------------------------------------
function renderStagedAttachments() {
  el.chatAttachmentsList.innerHTML = "";
  if (!state.stagedChatAttachments.length) {
    el.chatAttachmentsList.hidden = true;
    return;
  }
  el.chatAttachmentsList.hidden = false;
  state.stagedChatAttachments.forEach((att, idx) => {
    const chip = document.createElement("div");
    chip.className = "chat-att-chip";
    chip.innerHTML = `<img class="chat-att-thumb" src="${escapeHtml(att.url)}" alt="${escapeHtml(att.filename)}"><span>${escapeHtml(att.filename)}</span><button type="button" class="chat-att-remove" aria-label="Remove attachment ${escapeHtml(att.filename)}">&times;</button>`;
    chip.querySelector(".chat-att-remove").addEventListener("click", () => {
      state.stagedChatAttachments.splice(idx, 1);
      renderStagedAttachments();
    });
    el.chatAttachmentsList.appendChild(chip);
  });
}

async function uploadChatAttachmentFiles(files) {
  if (!state.sessionId || !files || !files.length) return;
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch(`/api/sessions/${state.sessionId}/chat/attachments`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        showErrorBanner("Could not attach image.", err.detail || "Unsupported Chat Attachment.");
        continue;
      }
      const data = await resp.json();
      state.stagedChatAttachments.push(data);
    } catch (err) {
      showErrorBanner("Could not attach image.", err.message);
    }
  }
  el.chatAttachInput.value = "";
  renderStagedAttachments();
}

function renderChatHistory(history) {
  el.chatMessages.innerHTML = "";
  if (!history || history.length === 0) {
    el.chatMessages.appendChild(el.chatEmptyHint);
    return;
  }

  history.forEach((msg) => {
    const bubble = document.createElement("div");
    bubble.className = `chat-msg ${msg.role === "user" ? "chat-msg-user" : "chat-msg-assistant"}`;

    const atts = Array.isArray(msg.attachments) ? msg.attachments : [];
    if (atts.length > 0) {
      const attWrap = document.createElement("div");
      attWrap.className = "chat-msg-attachments";
      atts.forEach((att) => {
        if (att.url) {
          const img = document.createElement("img");
          img.className = "chat-msg-att-img";
          img.src = att.url;
          img.alt = att.filename || "Chat Attachment";
          attWrap.appendChild(img);
        } else if (att.filename) {
          const badge = document.createElement("span");
          badge.className = "chat-att-chip";
          badge.textContent = att.filename;
          attWrap.appendChild(badge);
        }
      });
      bubble.appendChild(attWrap);
    }

    if (msg.role === "user") {
      if (msg.content) {
        const textNode = document.createElement("div");
        textNode.textContent = msg.content;
        bubble.appendChild(textNode);
      }
    } else {
      const mdWrap = document.createElement("div");
      mdWrap.innerHTML = renderSafeMarkdown(msg.content || "");
      bubble.appendChild(mdWrap);
    }
    el.chatMessages.appendChild(bubble);
  });
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

async function selectNotesVersion(generationId) {
  if (!state.sessionId || !generationId) return;
  try {
    const resp = await fetch(`/api/sessions/${state.sessionId}/chat/version`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ generation_id: generationId }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    updateNotesVersionBar(data.versions || state.notesVersions, data.active_generation_id, data.budget_status || "");
    renderChatHistory(data.history || []);
    el.chatStarters.hidden = !data.starter_visible;
  } catch (err) {}
}

async function submitChatQuestion(ev) {
  if (ev) ev.preventDefault();
  const question = el.chatInput.value.trim();
  const attachmentIds = state.stagedChatAttachments.map((a) => a.id);
  if ((!question && attachmentIds.length === 0) || !state.sessionId) return;

  el.sendChatBtn.disabled = true;
  try {
    const resp = await fetch(`/api/sessions/${state.sessionId}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...getEffectiveProviderPayload(),
        question,
        output_language: el.languageSelect.value,
        generation_id: state.activeGenerationId,
        attachment_ids: attachmentIds,
      }),
    });
    const data = await resp.json();
    renderChatHistory(data.history || []);
    if (data.budget_status !== undefined) {
      updateNotesVersionBar(state.notesVersions, data.active_generation_id || state.activeGenerationId, data.budget_status);
    }
    el.chatStarters.hidden = data.starter_visible === false || (data.history || []).length > 0;
    el.chatInput.value = "";
    state.stagedChatAttachments = [];
    renderStagedAttachments();
  } finally {
    el.sendChatBtn.disabled = false;
  }
}

async function clearChat() {
  if (!state.sessionId) return;
  const resp = await fetch(`/api/sessions/${state.sessionId}/chat`, { method: "DELETE" });
  if (resp.ok) {
    const data = await resp.json();
    renderChatHistory([]);
    updateNotesVersionBar(state.notesVersions, data.active_generation_id || state.activeGenerationId, data.budget_status || "");
    el.chatStarters.hidden = data.starter_visible === false;
    el.chatInput.value = "";
    state.stagedChatAttachments = [];
    renderStagedAttachments();
  }
}

// ---------------------------------------------------------------------------
// Obsidian Vault Export Modal
// ---------------------------------------------------------------------------
function resetObsidianPendingUI() {
  state.obsidianPrepared = null;
  el.obsidianStatus.innerHTML = "";
  el.obsidianStatus.hidden = true;
  el.obsidianWarning.innerHTML = "";
  el.obsidianWarning.hidden = true;
  el.obsidianFaqInput.value = "";
  el.obsidianFaqGroup.hidden = true;
  el.obsidianConfirmBtn.hidden = true;
  el.obsidianCancelBtn.hidden = true;
}

function openObsidianDialog() {
  if (!state.sessionId) return;
  if (!state.obsidianPrepared) {
    resetObsidianPendingUI();
  }
  el.obsidianDialog.showModal();
}

async function browseObsidianFolder() {
  el.obsidianBrowseBtn.disabled = true;
  try {
    const resp = await fetch("/api/obsidian/browse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vault_path: el.obsidianVaultPath.value.trim() }),
    });
    const data = await resp.json();
    if (data.status === "selected" && data.path) {
      el.obsidianVaultPath.value = data.path;
    }
    if (data.message) {
      el.obsidianStatus.innerHTML = renderSafeMarkdown(data.message);
      el.obsidianStatus.hidden = false;
    }
  } catch (err) {
    el.obsidianStatus.textContent = "Native folder picker unavailable. Enter or paste the Obsidian Vault Path manually.";
    el.obsidianStatus.hidden = false;
  } finally {
    el.obsidianBrowseBtn.disabled = false;
  }
}

async function prepareObsidianExport() {
  if (!state.sessionId) return;
  el.obsidianPrepareBtn.disabled = true;
  el.obsidianWarning.hidden = true;
  try {
    const resp = await fetch(`/api/sessions/${state.sessionId}/obsidian/prepare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...getEffectiveProviderPayload(),
        vault_path: el.obsidianVaultPath.value.trim(),
        attachment_prefix: el.obsidianPrefixInput.value.trim() || "screenshot",
        output_language: el.languageSelect.value,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      resetObsidianPendingUI();
      el.obsidianStatus.textContent = data.detail || "Could not prepare Obsidian export.";
      el.obsidianStatus.hidden = false;
      return;
    }

    state.obsidianPrepared = data;
    el.obsidianStatus.innerHTML = renderSafeMarkdown(data.status_markdown || "");
    el.obsidianStatus.hidden = false;

    if (data.exists && data.overwrite_warning_markdown) {
      el.obsidianWarning.innerHTML = renderSafeMarkdown(data.overwrite_warning_markdown);
      el.obsidianWarning.hidden = false;
    } else {
      el.obsidianWarning.innerHTML = "";
      el.obsidianWarning.hidden = true;
    }

    if (data.faq_markdown && data.faq_markdown.trim()) {
      el.obsidianFaqInput.value = data.faq_markdown;
      el.obsidianFaqGroup.hidden = false;
    } else {
      el.obsidianFaqInput.value = "";
      el.obsidianFaqGroup.hidden = true;
    }

    el.obsidianConfirmBtn.hidden = false;
    el.obsidianCancelBtn.hidden = false;
  } catch (err) {
    resetObsidianPendingUI();
    el.obsidianStatus.textContent = err.message || "Could not prepare Obsidian export.";
    el.obsidianStatus.hidden = false;
  } finally {
    el.obsidianPrepareBtn.disabled = false;
  }
}

async function confirmObsidianExport() {
  if (!state.sessionId || !state.obsidianPrepared) return;
  el.obsidianConfirmBtn.disabled = true;
  try {
    const resp = await fetch(`/api/sessions/${state.sessionId}/obsidian/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        attachment_prefix: el.obsidianPrefixInput.value.trim() || "screenshot",
        faq_markdown: el.obsidianFaqInput.value,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      el.obsidianStatus.textContent = data.detail || "Obsidian export failed.";
      el.obsidianStatus.hidden = false;
      return;
    }

    if (data.status === "conflict") {
      state.obsidianPrepared = { ...state.obsidianPrepared, exists: true };
      el.obsidianStatus.textContent = data.message;
      el.obsidianStatus.hidden = false;
      if (data.overwrite_warning_markdown) {
        el.obsidianWarning.innerHTML = renderSafeMarkdown(data.overwrite_warning_markdown);
        el.obsidianWarning.hidden = false;
      }
      el.obsidianConfirmBtn.hidden = false;
      el.obsidianCancelBtn.hidden = false;
      return;
    }

    state.obsidianPrepared = null;
    el.obsidianStatus.innerHTML = renderSafeMarkdown(data.message || "Exported Meeting Notes.");
    el.obsidianStatus.hidden = false;
    el.obsidianWarning.innerHTML = "";
    el.obsidianWarning.hidden = true;
    el.obsidianFaqInput.value = "";
    el.obsidianFaqGroup.hidden = true;
    el.obsidianConfirmBtn.hidden = true;
    el.obsidianCancelBtn.hidden = true;
  } catch (err) {
    el.obsidianStatus.textContent = err.message || "Obsidian export failed.";
    el.obsidianStatus.hidden = false;
  } finally {
    el.obsidianConfirmBtn.disabled = false;
  }
}

async function cancelObsidianExport() {
  if (!state.sessionId) return;
  await fetch(`/api/sessions/${state.sessionId}/obsidian/pending`, { method: "DELETE" }).catch(() => {});
  resetObsidianPendingUI();
  el.obsidianStatus.textContent = "Obsidian export canceled. No files were written or modified.";
  el.obsidianStatus.hidden = false;
}

// ---------------------------------------------------------------------------
// Export Preview Modal (Export Themes live strictly here!)
// ---------------------------------------------------------------------------
function getExportUrl(download = false) {
  const params = new URLSearchParams({
    theme: state.exportTheme,
    mode: state.exportMode,
    download: download ? "true" : "false",
  });
  return `/api/sessions/${state.sessionId}/export?${params.toString()}`;
}

function getActiveSwatchMode() {
  if (state.exportMode === "light" || state.exportMode === "dark") {
    return state.exportMode;
  }
  return getRenderedScheme();
}

function renderThemeGallery() {
  const themes = state.config?.themes || [];
  const swatchMode = getActiveSwatchMode();
  el.exportThemeGallery.innerHTML = "";

  themes.forEach((theme) => {
    const p = theme[swatchMode] || theme.light;
    const card = document.createElement("button");
    card.type = "button";
    card.className = `theme-card${theme.id === state.exportTheme ? " is-selected" : ""}`;
    card.dataset.themeId = theme.id;
    card.innerHTML = `
      <div class="theme-swatch-preview" style="background:${escapeHtml(p.bg)};border-color:${escapeHtml(p.border)};">
        <div class="theme-swatch-lines">
          <div class="theme-swatch-line-lg" style="background:${escapeHtml(p.heading || p.fg)};"></div>
          <div class="theme-swatch-line-sm" style="background:${escapeHtml(p.fg)};"></div>
        </div>
        <span class="theme-swatch-chip" style="background:${escapeHtml(p.accent)};"></span>
      </div>
      <div class="theme-card-title">${escapeHtml(theme.label)}</div>
      <div class="theme-card-desc">${escapeHtml(theme.description)}</div>
    `;
    card.addEventListener("click", () => {
      state.exportTheme = theme.id;
      try {
        localStorage.setItem(EXPORT_THEME_KEY, theme.id);
      } catch (e) {}
      renderThemeGallery();
      refreshExportPreviewFrame();
    });
    el.exportThemeGallery.appendChild(card);
  });
}

async function refreshExportPreviewFrame() {
  if (!state.sessionId) return;
  const reqId = ++state.previewRequestSeq;
  el.exportPreviewStatus.classList.remove("is-error");
  el.exportPreviewStatus.hidden = true;

  try {
    const resp = await fetch(getExportUrl(false), { cache: "no-store" });
    if (reqId !== state.previewRequestSeq) return;
    if (!resp.ok) {
      let detail = `Unable to load Export Preview (HTTP ${resp.status}).`;
      try {
        const payload = await resp.json();
        if (payload?.detail) detail = payload.detail;
      } catch (e) {}
      if (resp.status === 404) {
        detail = `${detail} Please re-generate Meeting Notes if the server restarted.`;
      }
      throw new Error(detail);
    }
    const html = await resp.text();
    if (reqId !== state.previewRequestSeq) return;
    el.exportPreviewFrame.removeAttribute("src");
    el.exportPreviewFrame.hidden = false;
    el.exportPreviewFrame.srcdoc = html;
  } catch (err) {
    if (reqId !== state.previewRequestSeq) return;
    el.exportPreviewFrame.hidden = true;
    el.exportPreviewFrame.removeAttribute("srcdoc");
    el.exportPreviewStatus.textContent = err.message || "Unable to render Export Preview.";
    el.exportPreviewStatus.classList.add("is-error");
    el.exportPreviewStatus.hidden = false;
  }
}

function openExportPreview() {
  if (!state.sessionId) return;
  renderThemeGallery();
  el.exportPreviewDialog.showModal();
  refreshExportPreviewFrame();
}

function triggerExportDownload() {
  if (!state.sessionId) return;
  const link = document.createElement("a");
  link.href = getExportUrl(true);
  link.download = "";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

// ---------------------------------------------------------------------------
// Reset Workspace
// ---------------------------------------------------------------------------
async function resetWorkspace() {
  stopProgressTimers();
  setGeneratingLock(false);
  if (state.sessionId) {
    await fetch(`/api/sessions/${state.sessionId}/reset`, { method: "POST" });
  }
  state.hasRecording = false;
  state.hasTranscript = false;
  state.notesMarkdown = "";
  state.notesVersions = [];
  state.activeGenerationId = null;
  state.stagedChatAttachments = [];
  el.fileInput.value = "";
  el.activeFileCard.hidden = true;
  el.duplicateNotice.hidden = true;
  el.captureHint.hidden = true;
  el.intervalSlider.value = "30";
  el.maxFramesSlider.value = "8";
  updateCaptureSummary();
  el.renderedNotesArticle.innerHTML = "";
  el.markdownOutput.textContent = "";
  el.screenshotsGrid.innerHTML = "";
  el.tabBtnScreenshots.hidden = true;
  el.chatStarters.hidden = true;
  updateNotesVersionBar([], null, "");
  renderStagedAttachments();
  renderChatHistory([]);
  el.chatInput.value = "";
  el.obsidianVaultPath.value = "";
  el.obsidianPrefixInput.value = "screenshot";
  resetObsidianPendingUI();
  hideErrorBanner();
  setPanePhase("empty");
  updateSourceUI();
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
async function init() {
  updateThemeToggleA11y();
  try {
    const savedExportTheme = localStorage.getItem(EXPORT_THEME_KEY);
    if (savedExportTheme) state.exportTheme = savedExportTheme;
  } catch (e) {}

  [el.providerDialog, el.exportPreviewDialog, el.lightboxDialog, el.obsidianDialog].forEach(wireDialog);

  const [cfgResp, sessResp] = await Promise.all([
    fetch("/api/config"),
    fetch("/api/sessions", { method: "POST" }),
  ]);
  const config = await cfgResp.json();
  const sess = await sessResp.json();
  state.config = config;
  state.sessionId = sess.session_id;

  const p = config.provider;
  state.providerConfigured = Boolean(p.api_key_configured);
  state.providerConnectedModel = p.api_key_configured ? p.model : "";
  state.providerOverride.baseUrl = p.base_url || "";
  state.providerOverride.model = p.model || "";
  state.providerOverride.reasoningEffort = p.reasoning_effort || "none";

  el.providerBaseUrl.value = state.providerOverride.baseUrl;
  el.providerModel.value = state.providerOverride.model;
  (config.reasoning_effort_choices || p.reasoning_effort_choices || []).forEach((choice) => {
    const opt = document.createElement("option");
    opt.value = choice;
    opt.textContent = choice;
    if (choice === state.providerOverride.reasoningEffort) opt.selected = true;
    el.providerReasoning.appendChild(opt);
  });
  if (p.api_key_configured) {
    el.providerApiKey.placeholder = `Configured (${p.api_key_masked}) — leave blank to keep`;
  }
  el.envDefaultsList.innerHTML = "";
  (p.status_lines || []).forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    el.envDefaultsList.appendChild(li);
  });

  config.notes_styles.forEach((style) => {
    const opt = document.createElement("option");
    opt.value = style;
    opt.textContent = style;
    el.notesStyleSelect.appendChild(opt);
  });
  config.languages.forEach((lang) => {
    const opt = document.createElement("option");
    opt.value = lang;
    opt.textContent = lang;
    el.languageSelect.appendChild(opt);
  });

  el.chatStarters.innerHTML = "";
  (config.starter_questions || []).forEach((question) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "starter-chip";
    btn.textContent = question;
    btn.addEventListener("click", () => {
      el.chatInput.value = question;
      el.chatInput.focus();
    });
    el.chatStarters.appendChild(btn);
  });

  if (!config.themes?.some((t) => t.id === state.exportTheme)) {
    state.exportTheme = config.default_theme || "default";
  }

  syncProviderUI();
  updateCaptureSummary();
  updateSourceUI();
  bindEvents();
}

function bindEvents() {
  el.themeToggleBtn.addEventListener("click", toggleColorScheme);
  window.addEventListener("storage", (ev) => {
    if (ev.key === COLOR_SCHEME_KEY) {
      applyStoredColorScheme(ev.newValue);
    }
  });

  el.providerPill.addEventListener("click", () => el.providerDialog.showModal());
  el.openProviderInlineBtn.addEventListener("click", () => el.providerDialog.showModal());
  el.resetBtn.addEventListener("click", resetWorkspace);

  document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.closeDialog);
      if (target) closeTopLayer(target);
    });
  });

  el.providerBaseUrl.addEventListener("input", (e) => {
    state.providerOverride.baseUrl = e.target.value;
  });
  el.providerApiKey.addEventListener("input", (e) => {
    state.providerOverride.apiKey = e.target.value;
    syncProviderUI();
  });
  el.providerModel.addEventListener("input", (e) => {
    state.providerOverride.model = e.target.value;
    if (state.providerConfigured) state.providerConnectedModel = e.target.value;
    syncProviderUI();
  });
  el.providerReasoning.addEventListener("change", (e) => {
    state.providerOverride.reasoningEffort = e.target.value;
  });
  el.toggleKeyVisibility.addEventListener("click", () => {
    const isSecret = el.providerApiKey.type === "password";
    el.providerApiKey.type = isSecret ? "text" : "password";
    el.toggleKeyVisibility.textContent = isSecret ? "Hide" : "Show";
    el.toggleKeyVisibility.setAttribute("aria-pressed", String(isSecret));
  });
  el.testConnectionBtn.addEventListener("click", testConnection);

  el.sourceTabRecording.addEventListener("click", () => {
    state.sourceTab = "recording";
    updateSourceUI();
  });
  el.sourceTabTranscript.addEventListener("click", () => {
    state.sourceTab = "transcript";
    updateSourceUI();
  });

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropzone.classList.add("is-dragover");
  });
  el.dropzone.addEventListener("dragleave", () => {
    el.dropzone.classList.remove("is-dragover");
  });
  el.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadSelectedFile(file);
  });
  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadSelectedFile(file);
  });
  el.removeFileBtn.addEventListener("click", removeUploadedFile);

  el.intervalSlider.addEventListener("input", updateCaptureSummary);
  el.maxFramesSlider.addEventListener("input", updateCaptureSummary);

  el.generateBtn.addEventListener("click", startGeneration);
  el.dismissErrorBtn.addEventListener("click", hideErrorBanner);

  el.tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => selectResultTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      const visible = el.tabButtons.filter((b) => !b.hidden);
      const pos = visible.indexOf(btn);
      if (pos < 0) return;
      if (e.key === "ArrowRight") {
        const next = visible[(pos + 1) % visible.length];
        next.focus();
        selectResultTab(next.dataset.tab);
      } else if (e.key === "ArrowLeft") {
        const prev = visible[(pos - 1 + visible.length) % visible.length];
        prev.focus();
        selectResultTab(prev.dataset.tab);
      }
    });
  });

  el.copyMdBtn.addEventListener("click", async () => {
    if (!state.notesMarkdown) return;
    try {
      await navigator.clipboard.writeText(state.notesMarkdown);
      el.copyMdBtn.textContent = "Copied!";
      setTimeout(() => {
        el.copyMdBtn.textContent = "Copy Markdown";
      }, 1800);
    } catch (e) {}
  });

  el.exportPreviewBtn.addEventListener("click", openExportPreview);
  el.downloadHtmlBtn.addEventListener("click", triggerExportDownload);
  el.modalDownloadHtmlBtn.addEventListener("click", triggerExportDownload);
  el.exportObsidianBtn.addEventListener("click", openObsidianDialog);

  el.obsidianBrowseBtn.addEventListener("click", browseObsidianFolder);
  el.obsidianPrepareBtn.addEventListener("click", prepareObsidianExport);
  el.obsidianConfirmBtn.addEventListener("click", confirmObsidianExport);
  el.obsidianCancelBtn.addEventListener("click", cancelObsidianExport);

  el.exportModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.exportMode = btn.dataset.exportMode;
      el.exportModeBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      renderThemeGallery();
      refreshExportPreviewFrame();
    });
  });

  el.notesVersionSelect.addEventListener("change", (e) => {
    selectNotesVersion(e.target.value);
  });
  el.chatAttachBtn.addEventListener("click", () => el.chatAttachInput.click());
  el.chatAttachInput.addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) uploadChatAttachmentFiles(files);
  });
  el.chatForm.addEventListener("submit", submitChatQuestion);
  el.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitChatQuestion();
    }
  });
  el.clearChatBtn.addEventListener("click", clearChat);
}

init();

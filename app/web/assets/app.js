(() => {
  "use strict";

  const state = {
    source: null,
    result: null,
    selectedMethod: null,
    pollTimer: null,
    busy: false,
    uploadPreview: null,
    traceStage: "tokenize",
    challenge: null,
    challengeFrameIndex: 0,
    challengeGeneration: 0,
    resultGeneration: 0,
    preparedStages: new Set(),
    imagePromises: new Map(),
    chartFrame: 0,
    sliderFrame: 0,
    dirtyCharts: new Set(),
    requestGeneration: 0,
    howChapter: 0,
    furthestStage: 0,
  };

  const labels = {
    rollout: "Attention Rollout",
    gradcam: "Grad-CAM",
    ig: "Integrated Gradients",
    lrp: "Transformer LRP",
    lime: "LIME",
    shap: "KernelSHAP",
  };

  const defaultMethods = new Set(["rollout", "gradcam", "lrp"]);

  const colors = {
    rollout: "#b5e3c1",
    gradcam: "#edc27c",
    ig: "#8dbcea",
    lrp: "#ed9b89",
    lime: "#7ad1ca",
    shap: "#c2a5ed",
  };

  const traceStages = [
    {
      key: "tokenize",
      label: "Understanding visual tokens",
      copy: "First, see the 196 visual patches the transformer uses to reason about this scene. Every later finding refers back to this same grid.",
    },
    {
      key: "reveal",
      label: "Fixing the prediction",
      copy: "Now establish the exact prediction being examined. This gives every evidence map and faithfulness test one clear question to answer.",
    },
    {
      key: "attribute",
      label: "Comparing evidence lenses",
      copy: "Different methods trace evidence in different ways. Compare their patterns before trusting any single visual explanation.",
    },
    {
      key: "challenge",
      label: "Stress-testing the evidence",
      copy: "A convincing map should affect the prediction when its highest-ranked patches are removed. Test that claim directly.",
    },
    {
      key: "evaluate",
      label: "Reaching an evidence verdict",
      copy: "Bring the visual maps and perturbation results together to judge which evidence ordering held up under the same test.",
    },
  ];

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  let entryObserver;
  let entryTimer;
  let entrySection;
  let evaluationObserver;
  let evaluationScrollWait;
  let progressStart = 0;
  let progressValue = 0;
  let progressAnimation = 0;
  let displayedProgress = 0;
  let recentRequest = 0;
  let pendingDelete = null;

  function clearEntry() {
    entryObserver?.disconnect();
    clearTimeout(entryTimer);
    if (entrySection) delete entrySection.dataset.entry;
    entrySection = null;
  }

  function prepareEntry(section) {
    clearEntry();
    if (!section.matches("#configuration, #explore, #how-it-works, [data-trace-stage]")) return;
    if (motionPreference.matches || !section.querySelector("[data-reveal]")) return;
    entrySection = section;
    section.dataset.entry = "pending";
    const play = () => {
      if (entrySection !== section) return;
      entryObserver?.disconnect();
      clearTimeout(entryTimer);
      section.dataset.entry = "playing";
      entryTimer = setTimeout(clearEntry, 1500);
    };
    // Start the reveal when the question reaches view, after the scroll begins.
    if ("IntersectionObserver" in window) {
      entryObserver = new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting) play();
      }, { rootMargin: "-80px 0px -25% 0px", threshold: 0 });
      entryObserver.observe(section.querySelector("h1, h2, h3") || section);
    }
    // Interrupted scrolling must never leave a destination dimmed indefinitely.
    entryTimer = setTimeout(play, 1400);
  }

  motionPreference.addEventListener("change", clearEntry);
  motionPreference.addEventListener("change", ({ matches }) => {
    if (matches) {
      stopEvaluationReveal();
      $("#trace-evaluate").removeAttribute("data-reveal-metrics");
    }
  });

  function record(value) {
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
  }

  function traceIndex(stage) {
    return Math.max(0, traceStages.findIndex((entry) => entry.key === stage));
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = safeText(text);
    return node;
  }

  function setImage(image, src, alt) {
    image.decoding = "async";
    const source = typeof src === "string" ? src : "";
    image.alt = safeText(alt);
    if (image.getAttribute("src") === source) return;
    image.style.opacity = "0";
    image.onload = image.onerror = () => {
      if (image.getAttribute("src") === source) image.style.opacity = "";
    };
    if (source) image.src = source;
    else {
      image.removeAttribute("src");
      image.style.opacity = "";
    }
  }

  function setWorkspace(mode) {
    const enteringExplore = mode === "explore" && document.body.dataset.workspace !== mode;
    clearEntry();
    stopEvaluationReveal();
    closeInfoPopovers();
    document.body.dataset.workspace = mode;
    if (mode !== "analysis") window.Cinema.updateNavigation(0, 0);
    document.dispatchEvent(new Event("workspacechange"));
    if (enteringExplore) void loadRecent();
  }

  function selectedMethods() {
    return $$("#method-picker input:checked").map((input) => input.value);
  }

  function resetMethods(source) {
    const available = source?.kind === "recent" && Array.isArray(source.availableMethods)
      ? new Set(source.availableMethods)
      : null;
    const defaultAvailable = available && [...available].some((method) => defaultMethods.has(method));
    const availability = $("#method-availability");
    $$("#method-picker input").forEach((input) => {
      const choice = input.closest(".method-choice");
      const isAvailable = !available || available.has(input.value);
      input.disabled = !isAvailable;
      input.checked = isAvailable && (
        defaultMethods.has(input.value) || (!defaultAvailable && available?.values().next().value === input.value)
      );
      choice?.classList.toggle("method-choice-unavailable", !isAvailable);
    });
    if (available) {
      const names = [...available].map((method) => labels[method] || method).join(", ");
      availability.textContent = `This previous analysis includes: ${names}.`;
      availability.hidden = false;
    } else {
      availability.textContent = "";
      availability.hidden = true;
    }
  }

  function percent(value) {
    return `${(Number(value || 0) * 100).toFixed(1)}%`;
  }

  function formatAuc(value, result, precision = 3) {
    return (result.curves?.sampled ? "≈" : "") + Number(value).toFixed(precision);
  }

  function safeText(value) {
    return String(value ?? "");
  }

  function showProgress(title, copy, progress = 8) {
    const overlay = $("#progress-overlay");
    if (overlay.hidden) {
      progressStart = performance.now();
      progressValue = 0;
      displayedProgress = 0;
      $("#progress-percent").textContent = "0%";
      $("#progress-bar").style.width = "0%";
      overlay.hidden = false;
      document.body.dataset.processing = "true";
      $("main").inert = true;
      $("#chapter-navigation").inert = true;
    }
    const heading = $("#progress-title");
    const description = $("#progress-copy");
    if (heading.textContent !== title) heading.textContent = title;
    if (description.textContent !== copy) description.textContent = copy;
    const next = Math.max(progressValue, Math.min(100, progress));
    if (next === progressValue) return;
    progressValue = next;
    $("#progress-meter").setAttribute("aria-valuenow", String(next));
    $("#progress-bar").style.width = `${next}%`;
    cancelAnimationFrame(progressAnimation);
    const output = $("#progress-percent");
    const from = displayedProgress;
    const start = performance.now();
    function update(time) {
      const fraction = motionPreference.matches ? 1 : Math.min(1, (time - start) / 330);
      displayedProgress = Math.round(from + (next - from) * (1 - (1 - fraction) ** 2));
      output.textContent = `${displayedProgress}%`;
      if (fraction < 1) progressAnimation = requestAnimationFrame(update);
    }
    progressAnimation = requestAnimationFrame(update);
  }

  function hideProgress() {
    const overlay = $("#progress-overlay");
    cancelAnimationFrame(progressAnimation);
    overlay.hidden = true;
    delete overlay.dataset.complete;
    delete document.body.dataset.processing;
    $("main").inert = false;
    $("#chapter-navigation").inert = false;
  }

  async function presentResult(result, generation, jobId = null) {
    const overlay = $("#progress-overlay");
    if (jobId === null && !motionPreference.matches) {
      const remaining = 980 - (performance.now() - progressStart);
      if (remaining > 0) await new Promise((resolve) => setTimeout(resolve, remaining));
      if (generation !== state.requestGeneration) return;
      showProgress("Evidence ready", "Opening your investigation…", 100);
      overlay.dataset.complete = "true";
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
    if (generation !== state.requestGeneration) return;
    hideProgress();
    renderResult(result);
    setBusy(false);
    if (jobId !== null) {
      // Let the first result paint before asking the server to save it.
      requestAnimationFrame(() => requestAnimationFrame(() => void savePresentedJob(jobId)));
    }
  }

  async function savePresentedJob(jobId) {
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/presented`, {
        method: "POST",
      });
      if (!response.ok) return;
      const saved = await response.json();
      if (saved.history_warning) setRecentStatus(saved.history_warning);
      if (document.body.dataset.workspace === "explore") void loadRecent();
    } catch {
      // The server saves completed jobs even when the browser closes.
    }
  }

  function showError(message) {
    let target = $("#form-error");
    if (document.body.dataset.workspace === "explore") {
      target = $("#upload-error");
      if (!target) {
        target = element("p", "form-error");
        target.id = "upload-error";
        target.setAttribute("role", "alert");
        $(".upload-entry").after(target);
      }
    }
    target.textContent = message;
    target.hidden = false;
  }

  function clearError() {
    $$("#form-error, #upload-error").forEach((target) => {
      target.textContent = "";
      target.hidden = true;
    });
  }

  function setBusy(value) {
    state.busy = value;
    const runButton = $("#run-analysis");
    runButton.disabled = value;
    runButton.setAttribute("aria-busy", String(value));
  }

  function scrollToSection(section, focusHeading = true) {
    if (!section) return;
    prepareEntry(section);
    const heading = section.querySelector("h1, h2, h3");
    if (focusHeading && heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
    // The document controls animation and respects the user's motion preference.
    section.scrollIntoView({ block: "start" });
  }

  function setTraceStage(stage) {
    if (!traceStages.some((entry) => entry.key === stage)) return;
    const stageIndex = traceIndex(stage);
    const stageSection = $("#trace-" + stage);
    stopEvaluationReveal();
    state.traceStage = stage;
    state.furthestStage = Math.max(stageIndex, state.furthestStage);
    const active = traceStages[stageIndex];
    prepareStage(stageIndex);

    if (stage === "evaluate") {
      stageSection.toggleAttribute("data-reveal-metrics", !motionPreference.matches);
      $$("[data-metric-visible]", stageSection).forEach((metric) => metric.removeAttribute("data-metric-visible"));
    }
    $$("[data-trace-stage]").forEach((section) => {
      const sectionStage = section.dataset.traceStage;
      section.hidden = sectionStage !== stage;
    });

    $$("[data-trace-progress]").forEach((marker) => {
      const markerIndex = traceIndex(marker.dataset.traceProgress);
      const isCurrent = markerIndex === stageIndex;
      marker.classList.toggle("is-current", isCurrent);
      marker.classList.toggle("is-complete", markerIndex < state.furthestStage && !isCurrent);
      if (isCurrent) marker.setAttribute("aria-current", "step");
      else marker.removeAttribute("aria-current");
    });

    const stageNumber = stageIndex + 1;
    $("#trace-stage-copy").textContent = active.copy;
    $("#trace-progress-count").textContent = String(stageNumber).padStart(2, "0") + " / " + String(traceStages.length).padStart(2, "0");
    $("#trace-current-label").textContent = active.label;
    $("#trace-progress-fill").style.width = String((stageNumber / traceStages.length) * 100) + "%";
    $("#trace-progress-bar").setAttribute("aria-valuenow", String(stageNumber));
    $("#analysis-state").textContent = "Stage " + stageNumber + " of " + traceStages.length + " · " + active.label;

    scheduleCharts();
    window.Cinema.updateNavigation(stageIndex, traceStages.length);

    const heading = stageSection.querySelector("h2");
    window.scrollTo({ top: 0, behavior: "instant" });
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });

    if (stageIndex + 1 < traceStages.length && typeof window.requestIdleCallback === "function") {
      const generation = state.resultGeneration;
      window.requestIdleCallback(() => {
        if (generation === state.resultGeneration && state.traceStage === stage) {
          prepareStage(stageIndex + 1);
        }
      });
    }
  }

  function prepareStage(index) {
    const result = state.result;
    if (!result) return;
    if (index >= traceIndex("attribute") && !state.preparedStages.has("attribute")) {
      state.preparedStages.add("attribute");
      renderTabs(result.methods || []);
      renderConsensus(result);
      selectMethod(state.selectedMethod);
    }
    if (index >= traceIndex("challenge") && !state.preparedStages.has("challenge")) {
      state.preparedStages.add("challenge");
      renderChallenge(result, state.selectedMethod);
    }
    if (index >= traceIndex("evaluate") && !state.preparedStages.has("evaluate")) {
      state.preparedStages.add("evaluate");
      renderInsights(result.insights || []);
      renderComparison(result.methods || []);
      renderVerdict(result);
    }
  }

  function advanceTrace(stage) {
    const next = traceStages[traceIndex(state.traceStage) + 1];
    if (next?.key === stage) moveChapter(1);
  }

  const howChapters = $$(".how-chapter");

  function showHowChapter(index, focus = true) {
    state.howChapter = index;
    window.Cinema.showGuideScene(index);
    howChapters.forEach((chapter, i) => { chapter.hidden = i !== index; });
    window.scrollTo({ top: 0, behavior: "instant" });
    if (focus) howChapters[index].focus({ preventScroll: true });
  }

  function canMoveChapter(direction) {
    if (state.busy) return false;
    const mode = document.body.dataset.workspace;
    const next = mode === "analysis" ? traceIndex(state.traceStage) + direction : state.howChapter + direction;
    const count = mode === "analysis" ? traceStages.length : mode === "how" ? howChapters.length : 0;
    return next >= 0 && next < count;
  }

  function moveChapter(direction) {
    if (!canMoveChapter(direction)) return;
    if (document.body.dataset.workspace === "analysis") {
      const next = traceStages[traceIndex(state.traceStage) + direction];
      let enteredEvaluation = false;
      window.Cinema.move("tunnel", direction, () => {
        setTraceStage(next.key);
        enteredEvaluation = next.key === "evaluate";
      }).then(() => {
        if (enteredEvaluation) revealEvaluation();
      });
    } else {
      window.Cinema.move("ripple", direction, () => showHowChapter(state.howChapter + direction));
    }
  }

  function sourceTitle(source) {
    return source?.title || "this image";
  }

  function setSamples(value) {
    const input = $("#samples");
    const samples = Number(value);
    if (Number.isInteger(samples) && samples >= Number(input.min) && samples <= Number(input.max)) {
      input.value = String(samples);
    }
    $("#samples-value").textContent = input.value;
    // Scale the measured 200-sample CPU medians as a rough guide.
    $$("[data-perturbation-seconds]").forEach((estimate) => {
      const seconds = Number(estimate.dataset.perturbationSeconds) * Number(input.value) / 200;
      const roundedSeconds = Math.round(seconds / 5) * 5;
      estimate.textContent = roundedSeconds < 60
        ? `≈${roundedSeconds} s`
        : `≈${Number((roundedSeconds / 60).toFixed(1))} min`;
    });
  }

  function releaseUploadPreview() {
    if (state.uploadPreview) URL.revokeObjectURL(state.uploadPreview);
    state.uploadPreview = null;
  }

  function chooseSource(source) {
    if (source.kind !== "upload") releaseUploadPreview();
    state.source = source;
    $$("[data-recent-id]").forEach((card) => {
      card.classList.toggle("is-selected", source.kind === "recent" && card.dataset.recentId === source.id);
    });
    resetMethods(source);
    setSamples(source.recommendedSamples ?? 200);
    setImage($("#selected-preview"), source.preview, `${sourceTitle(source)} preview`);
    $("#selected-title").textContent = sourceTitle(source);
    $("#configuration").hidden = false;
    setWorkspace("setup");
    clearError();
    scrollToSection($("#configuration"));
  }

  function renderRecent(items) {
    const grid = $("#recent-grid");
    grid.replaceChildren();
    $("#recent-empty").hidden = items.length > 0;
    $("#recent-empty").textContent = "No recent images are available yet. Upload an image to begin.";

    items.forEach((item) => {
      const card = element("article", "recent-card");
      const button = element("button", "image-card");
      button.type = "button";
      button.dataset.recentId = item.id || "";
      const image = document.createElement("img");
      image.loading = "lazy";
      image.width = 640;
      image.height = 420;
      setImage(image, item.thumbnail_url, item.title || "Recent image");
      const copy = element("span", "image-card-copy");
      const availableCount = Array.isArray(item.available_methods) ? item.available_methods.length : 0;
      const title = element("h3", "", item.title || "Recent image");
      const lens = element("small", "image-card-lens",
        `(${availableCount} ${availableCount === 1 ? "lens" : "lenses"})`);
      title.append(document.createTextNode(" "), lens);
      copy.append(title);
      button.append(image, copy);
      button.addEventListener("click", () => chooseSource({
        kind: "recent",
        id: item.id,
        title: item.title,
        preview: item.thumbnail_url,
        recommendedSamples: item.recommended_samples,
        availableMethods: item.available_methods,
      }));
      card.append(button);
      if (item.can_delete) {
        const remove = element("button", "recent-delete");
        remove.type = "button";
        remove.setAttribute("aria-label", `Delete ${item.title || "saved analysis"}`);
        remove.setAttribute("aria-haspopup", "dialog");
        remove.append($("#recent-delete-icon").content.cloneNode(true));
        remove.addEventListener("click", () => openDeleteDialog(item));
        card.append(remove);
      }
      grid.append(card);
    });

  }

  async function loadRecent() {
    const request = ++recentRequest;
    try {
      const response = await fetch("/api/recent", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("Recent images are unavailable.");
      const payload = await response.json();
      if (request !== recentRequest) return;
      renderRecent(Array.isArray(payload.items) ? payload.items : []);
    } catch (error) {
      if (request !== recentRequest) return;
      renderRecent([]);
      $("#recent-empty").hidden = false;
      $("#recent-empty").textContent = "Recent images could not be loaded. You can still upload an image.";
    }
  }

  function setRecentStatus(message) {
    const status = $("#recent-status");
    status.textContent = message;
    status.hidden = !message;
  }

  function openDeleteDialog(item) {
    pendingDelete = item;
    $("#delete-recent-name").textContent = item.title || "this image";
    $("#delete-recent-error").hidden = true;
    $("#delete-recent-dialog").showModal();
  }

  async function deleteRecent(event) {
    event.preventDefault();
    const confirm = $("#delete-recent-confirm");
    if (!pendingDelete || confirm.disabled) return;
    const item = pendingDelete;
    const cancel = $("#delete-recent-cancel");
    const errorBox = $("#delete-recent-error");
    errorBox.hidden = true;
    confirm.disabled = cancel.disabled = true;
    try {
      const response = await fetch(`/api/recent/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      if (!response.ok && response.status !== 404) throw new Error(await errorMessage(response));
      $("#delete-recent-dialog").close();
      setRecentStatus(`Deleted ${item.title || "the saved analysis"}.`);
      await loadRecent();
      $("#recent-title").focus({ preventScroll: true });
    } catch (error) {
      errorBox.textContent = error.message || "The analysis could not be deleted.";
      errorBox.hidden = false;
    } finally {
      confirm.disabled = cancel.disabled = false;
    }
  }

  function onUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    clearError();
    if (!/^image\/(jpeg|png)$/.test(file.type)) {
      showError("Choose a JPG or PNG image.");
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      showError("Choose an image smaller than 12 MB.");
      return;
    }
    releaseUploadPreview();
    const preview = URL.createObjectURL(file);
    state.uploadPreview = preview;
    chooseSource({ kind: "upload", file, title: file.name.replace(/\.[^.]+$/, ""), preview });
  }

  async function runAnalysis() {
    clearError();
    if (state.busy) return;
    if (!state.source) {
      showError("Choose an image before starting an analysis.");
      return;
    }
    const methods = selectedMethods();
    if (!methods.length) {
      showError("Select at least one explanation method.");
      return;
    }
    const samples = Number($("#samples").value);
    const generation = ++state.requestGeneration;
    const source = state.source;
    setBusy(true);
    try {
      if (source.kind === "recent") {
        showProgress("Preparing the explanation workspace", "Gathering the selected perspectives…", 8);
        const query = new URLSearchParams({ methods: methods.join(","), samples: String(samples) });
        const response = await fetch(`/api/recent/${encodeURIComponent(source.id)}/analysis?${query}`);
        if (generation !== state.requestGeneration) return;
        if (response.ok) {
          const result = await response.json();
          if (generation !== state.requestGeneration) return;
          await presentResult(result, generation);
          return;
        }
        if (response.status !== 409) throw new Error(await errorMessage(response));
        await startRecentJob(source.id, methods, samples, generation);
      } else {
        showProgress("Starting your analysis", "Loading the selected image and explanation methods…", 8);
        const form = new FormData();
        form.append("image", source.file);
        form.append("methods", JSON.stringify(methods));
        form.append("samples", String(samples));
        const response = await fetch("/api/analyze", { method: "POST", body: form });
        if (generation !== state.requestGeneration) return;
        if (!response.ok) throw new Error(await errorMessage(response));
        const job = await response.json();
        if (generation !== state.requestGeneration) return;
        if (!job.job_id) throw new Error("The analysis could not be started.");
        await pollJob(job.job_id, generation);
      }
    } catch (error) {
      if (generation !== state.requestGeneration) return;
      hideProgress();
      setBusy(false);
      showError(error.message || "The analysis could not be started.");
    }
  }

  async function startRecentJob(identifier, methods, samples, generation) {
    showProgress("Preparing the explanation workspace", "Setting up the selected perspectives…", 10);
    const form = new FormData();
    form.append("methods", JSON.stringify(methods));
    form.append("samples", String(samples));
    const response = await fetch(`/api/recent/${encodeURIComponent(identifier)}/analyze`, {
      method: "POST",
      body: form,
    });
    if (generation !== state.requestGeneration) return;
    if (!response.ok) throw new Error(await errorMessage(response));
    const job = await response.json();
    if (generation !== state.requestGeneration) return;
    if (!job.job_id) throw new Error("The analysis could not be started.");
    await pollJob(job.job_id, generation);
  }

  async function errorMessage(response) {
    try {
      const body = await response.json();
      return body.detail || body.message || "The request could not be completed.";
    } catch (_) {
      return "The request could not be completed.";
    }
  }

  function jobProgress(job) {
    const completed = Math.max(0, Number(job.completed) || 0);
    const total = Math.max(0, Number(job.total) || 0);
    const active = labels[job.active_method] || job.active_method;
    if (job.status === "queued") {
      return {
        title: "Your analysis is queued",
        copy: "Getting the explanation workspace ready…",
        percent: 8,
      };
    }
    if (job.phase === "finishing") {
      return { title: "Finishing your workspace", copy: "Preparing the explanation results…", percent: 96 };
    }
    if (active && total && ["explaining", "validating"].includes(job.phase)) {
      const validating = job.phase === "validating";
      return {
        title: validating ? `Testing the ${active} evidence` : `Running ${active}`,
        copy: validating
          ? "Checking how removing and restoring patches changes the prediction…"
          : `Building explanation ${completed + 1} of ${total}…`,
        percent: Math.min(94, 18 + Math.round((completed + (validating ? .65 : 0)) * 76 / total)),
      };
    }
    const percentComplete = total ? Math.round((completed / total) * 88) + 8 : 18;
    return {
      title: active ? `Completed ${active}` : "Analyzing your image",
      copy: completed && total
        ? `Completed ${Math.min(completed, total)} of ${total} selected perspectives.`
        : "Preparing the model’s prediction and first set of evidence…",
      percent: Math.min(96, Math.max(12, percentComplete)),
    };
  }

  async function pollJob(jobId, generation) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    const check = async () => {
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (generation !== state.requestGeneration) return;
        if (!response.ok) throw new Error(await errorMessage(response));
        const job = await response.json();
        if (generation !== state.requestGeneration) return;
        if (job.status === "error") throw new Error(job.error || "The analysis could not be completed.");
        if (job.status === "complete") {
          if (job.history_warning) setRecentStatus(job.history_warning);
          showProgress("Finishing your workspace", "Preparing the explanation results…", 96);
          const resultResponse = await fetch(job.result_url || `/api/jobs/${encodeURIComponent(jobId)}/result`);
          if (generation !== state.requestGeneration) return;
          if (!resultResponse.ok) throw new Error(await errorMessage(resultResponse));
          const result = await resultResponse.json();
          if (generation !== state.requestGeneration) return;
          state.pollTimer = null;
          await presentResult(result, generation, jobId);
          return;
        }
        const progress = jobProgress(job);
        showProgress(progress.title, progress.copy, progress.percent);
        state.pollTimer = window.setTimeout(check, 650);
      } catch (error) {
        if (generation !== state.requestGeneration) return;
        clearTimeout(state.pollTimer);
        state.pollTimer = null;
        hideProgress();
        setBusy(false);
        showError(error.message || "The analysis could not be completed.");
      }
    };
    await check();
  }

  function renderResult(result) {
    if (state.source?.kind === "upload") releaseUploadPreview();
    state.result = result;
    state.selectedMethod = result.methods?.[0]?.name || null;
    state.traceStage = "tokenize";
    state.furthestStage = 0;
    state.resultGeneration += 1;
    state.challengeGeneration += 1;
    state.challenge = null;
    state.preparedStages.clear();
    state.imagePromises.clear();
    $("#analysis-title").textContent = `Understanding ${result.title || "this prediction"}`;
    setImage($("#analysis-original"), result.original_url, "Original selected image");
    setImage($("#analysis-normalized"), result.normalized_preview, "Image after model preprocessing");
    setImage($("#tokenized-image"), result.normalized_preview || result.original_url, `${result.title || "Selected"} model input divided into Vision Transformer patches`);
    const grid = record(result.trace?.token_grid);
    $("#tokenized-image").parentElement?.style.setProperty("--trace-columns", String(Number(grid.columns) || 14));
    $("#tokenized-image").parentElement?.style.setProperty("--trace-rows", String(Number(grid.rows) || 14));
    const predictionTitle = $("#prediction-title");
    const predictionLabel = result.prediction?.label || "Prediction unavailable";
    const indexedLabel = /^(\d+:)\s+(.+)$/.exec(predictionLabel);
    if (indexedLabel) {
      const [, classId, label] = indexedLabel;
      predictionTitle.replaceChildren(element("span", "prediction-class-id", classId), " ", label);
    } else {
      predictionTitle.textContent = predictionLabel;
    }
    $("#prediction-confidence").textContent = `${percent(result.prediction?.probability)} confidence`;
    $("#download-results").href = result.download_url || "#";
    $("#download-results").toggleAttribute("hidden", !result.download_url);
    const report = $("#download-evidence-report");
    report.href = result.report_url || "#";
    report.hidden = !result.report_url;
    renderTopFive(result.prediction?.top5 || []);
    $("#faithfulness-protocol").textContent = result.curves?.sampled
      ? `Each method is tested at ${result.curves.x.length} checkpoints across the 196-patch grid. AUC values are estimates from those measured points.`
      : "These curves compare each selected method under one shared 196-patch protocol.";
    $("#analysis").hidden = false;
    setWorkspace("analysis");
    setTraceStage("tokenize");
  }

  function renderTopFive(entries) {
    const holder = $("#top-five");
    holder.replaceChildren();
    const top = Math.max(0.0001, ...entries.map((entry) => Number(entry.probability || 0)));
    entries.slice(0, 5).forEach((entry, index) => {
      const row = element("div", "top-five-row");
      const rank = element("span", "rank", index + 1);
      const bar = element("span", "bar");
      const fill = document.createElement("i");
      fill.style.width = `${Math.max(0, Math.min(100, (Number(entry.probability || 0) / top) * 100))}%`;
      bar.append(fill);
      row.append(rank, bar, element("span", "", `${safeText(entry.label)} · ${percent(entry.probability)}`));
      holder.append(row);
    });
  }

  function renderInsights(insights) {
    const holder = $("#insight-grid");
    holder.replaceChildren();
    insights.slice(0, 3).forEach((insight, index) => {
      const card = element("article", "insight-card");
      card.append(
        element("span", "insight-number", `Observation ${String(index + 1).padStart(2, "0")}`),
        element("h3", "", insight.title),
        element("p", "", insight.body),
      );
      holder.append(card);
    });
  }

  function renderConsensus(result) {
    const trace = record(result.trace);
    const consensus = record(trace.consensus || result.consensus);
    const section = $("#consensus-section");
    const counts = Array.isArray(consensus.agreement_counts) ? consensus.agreement_counts.map(Number) : [];
    const tokenGrid = record(trace.token_grid);
    const rows = Math.max(1, Number(tokenGrid.rows) || 14);
    const columns = Math.max(1, Number(tokenGrid.columns) || 14);
    const patchCount = Math.max(1, Number(tokenGrid.patch_count) || rows * columns);
    const eligible = Array.isArray(consensus.eligible_methods) ? consensus.eligible_methods : [];
    const maximum = Number(consensus.max_agreement || Math.max(...counts, 0));
    // A single class-agnostic lens cannot form cross-method agreement.  Keep
    // the audit focused rather than rendering an empty agreement panel.
    const hasConsensus = counts.length === patchCount && eligible.length >= 2 && maximum > 0;
    section.dataset.traceAvailable = String(hasConsensus);
    section.hidden = !hasConsensus;
    if (!hasConsensus) {
      return;
    }
    const methodCount = eligible.length || Number(consensus.method_count || consensus.compatible_methods || 0);
    const topFraction = fraction(consensus.top_fraction, .2);
    $("#consensus-description").textContent = consensus.description
      || `Brighter patches were ranked in the top ${Math.round(topFraction * 100)}% by more compatible evidence lenses.`;
    $("#consensus-method-count").textContent = methodCount ? `${methodCount} lenses` : "Compatible lenses";
    $("#consensus-top-region").textContent = `${Number(consensus.top_patch_count || Math.round(topFraction * patchCount))} top patches`;
    $("#tokenized-image").parentElement?.style.setProperty("--trace-columns", String(columns));
    $("#tokenized-image").parentElement?.style.setProperty("--trace-rows", String(rows));
    drawConsensusOverlay(result.normalized_preview || result.original_url, counts, maximum, rows, columns);
  }

  function loadBrowserImage(source) {
    if (state.imagePromises.has(source)) return state.imagePromises.get(source);
    const pending = new Promise((resolve, reject) => {
      if (typeof source !== "string" || !source) {
        reject(new Error("Missing image source"));
        return;
      }
      const image = new Image();
      image.decoding = "async";
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("Unable to prepare image"));
      image.src = source;
    });
    state.imagePromises.set(source, pending);
    pending.catch(() => {
      if (state.imagePromises.get(source) === pending) state.imagePromises.delete(source);
    });
    return pending;
  }

  async function drawConsensusOverlay(source, counts, maximum, rows = 14, columns = 14) {
    const canvas = $("#consensus-overlay");
    if (!canvas) return;
    const generation = state.resultGeneration;
    try {
      const image = await loadBrowserImage(source);
      if (generation !== state.resultGeneration) return;
      const size = 448;
      const context = canvas.getContext("2d");
      canvas.width = size;
      canvas.height = size;
      context.clearRect(0, 0, size, size);
      context.drawImage(image, 0, 0, size, size);
      const cellWidth = size / columns;
      const cellHeight = size / rows;
      counts.forEach((count, index) => {
        if (!Number.isFinite(count) || count <= 0) return;
        const row = Math.floor(index / columns);
        const column = index % columns;
        const strength = Math.max(.12, Math.min(.72, (count / Math.max(maximum, 1)) * .72));
        context.fillStyle = `rgba(246, 171, 45, ${strength})`;
        context.fillRect(column * cellWidth, row * cellHeight, cellWidth, cellHeight);
      });
      context.strokeStyle = "rgba(244,255,246,.46)";
      context.lineWidth = 1;
      for (let index = 0; index <= columns; index += 1) {
        const position = index * cellWidth;
        context.beginPath(); context.moveTo(position, 0); context.lineTo(position, size); context.stroke();
      }
      for (let index = 0; index <= rows; index += 1) {
        const position = index * cellHeight;
        context.beginPath(); context.moveTo(0, position); context.lineTo(size, position); context.stroke();
      }
    } catch (_) {
      // The comparison remains available as text if the browser cannot paint the source image.
    }
  }

  function fraction(value, fallback) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return fallback;
    return numeric > 1 ? numeric / 100 : Math.max(0, Math.min(1, numeric));
  }

  function normaliseFrames(frames) {
    if (!Array.isArray(frames)) return [];
    return frames.map((frame, index) => {
      const item = record(frame);
      return {
        fraction: fraction(item.fraction ?? item.removed_fraction ?? item.removed ?? item.percent, frames.length > 1 ? index / (frames.length - 1) : 0),
        probability: Number(item.probability ?? item.class_probability ?? item.value),
        image: item.image || item.image_url || item.preview || item.masked_image || item.frame_url || "",
        label: item.label || item.description || "",
      };
    });
  }

  function curveFrames(result, methodName) {
    const values = result.curves?.deletion?.[methodName];
    if (!Array.isArray(values) || values.length < 2) return [];
    return [0, .25, .5, .75, 1].map((portion) => {
      const index = Math.round((values.length - 1) * portion);
      return { fraction: portion, probability: Number(values[index]), image: "", label: "Recorded probability" };
    });
  }

  function challengeFor(result, methodName) {
    const trace = record(result.trace);
    const root = record(trace.challenge || result.challenge || result.counterfactual);
    const tokenGrid = record(trace.token_grid);
    const rows = Math.max(1, Number(tokenGrid.rows) || 14);
    const columns = Math.max(1, Number(tokenGrid.columns) || 14);
    const totalPatches = Math.max(1, Number(tokenGrid.patch_count) || rows * columns);
    const alternatives = record(root.methods);
    const available = Object.keys(alternatives);
    const chosen = record(alternatives[methodName] || alternatives[root.default_method] || alternatives[available[0]]);
    const payload = available.length ? chosen : root;
    const milestones = Array.isArray(root.milestones) ? root.milestones : [];
    const patchOrder = Array.isArray(payload.patch_order)
      ? payload.patch_order.map(Number).filter((index) => Number.isInteger(index) && index >= 0 && index < totalPatches)
      : [];
    const deletionProbabilities = Array.isArray(payload.deletion_probabilities)
      ? payload.deletion_probabilities.map(Number)
      : [];
    const traceFrames = milestones.map((milestone, index) => {
      const item = record(milestone);
      const patchCount = Math.max(0, Math.min(totalPatches, Math.round(Number(item.patch_count))));
      return {
        fraction: fraction(item.fraction, patchCount / totalPatches),
        patchCount,
        probability: Number(deletionProbabilities[index]),
        image: index === 0 ? (result.normalized_preview || result.original_url || "") : "",
        label: `${patchCount} of ${totalPatches} ranked patches removed`,
      };
    });
    const frames = normaliseFrames(payload.frames || payload.milestones || payload.steps);
    const fallbackFrames = traceFrames.length ? traceFrames : (frames.length ? frames : curveFrames(result, methodName));
    return {
      method: payload.method || payload.method_name || methodName,
      label: payload.label || labels[payload.method || payload.method_name || methodName] || "Evidence stress test",
      description: payload.description || "Move through the recorded sequence to see how the explained-class probability responds when this lens’s highest-ranked patches are replaced with a neutral baseline.",
      frames: fallbackFrames,
      curve: deletionProbabilities.length ? deletionProbabilities : (Array.isArray(payload.curve) ? payload.curve.map(Number) : result.curves?.deletion?.[methodName] || fallbackFrames.map((frame) => frame.probability)),
      curveFractions: deletionProbabilities.length
        ? traceFrames.map((frame) => frame.fraction)
        : (Array.isArray(payload.curve) ? [] : result.curves?.x || []),
      hasVisualFrames: fallbackFrames.some((frame) => typeof frame.image === "string" && frame.image.length > 0),
      patchOrder,
      baselineRgb: Array.isArray(root.baseline_rgb) ? root.baseline_rgb.map(Number) : [128, 128, 128],
      source: result.normalized_preview || result.original_url || "",
      rows,
      columns,
      totalPatches,
    };
  }

  function renderChallenge(result, methodName) {
    state.challenge = challengeFor(result, methodName || state.selectedMethod);
    state.challengeFrameIndex = 0;
    const slider = $("#challenge-slider");
    const frames = state.challenge.frames;
    slider.min = "0";
    slider.max = String(Math.max(0, frames.length - 1));
    slider.value = "0";
    slider.disabled = frames.length < 2;
    $("#challenge-method").textContent = state.challenge.label;
    $("#challenge-copy").textContent = state.challenge.description;
    $("#challenge-fallback").hidden = state.challenge.hasVisualFrames;
    updateChallengeFrame(0);
    prepareChallengeSource(state.challenge);
  }

  async function prepareChallengeSource(challenge) {
    if (!challenge?.source || !challenge.patchOrder?.length || !challenge.frames?.length) return;
    const generation = ++state.challengeGeneration;
    try {
      const image = await loadBrowserImage(challenge.source);
      if (generation !== state.challengeGeneration || challenge !== state.challenge) return;
      challenge.sourceImage = image;
      challenge.hasVisualFrames = true;
      $("#challenge-fallback").hidden = true;
      updateChallengeFrame(state.challengeFrameIndex);
    } catch (_) {
      // The recorded curve is still truthful and remains usable without visual frames.
    }
  }

  function drawChallengeImage(challenge, frame) {
    const canvas = $("#challenge-canvas");
    if (!canvas) return false;
    const visible = Boolean(challenge.sourceImage && challenge.patchOrder.length);
    canvas.hidden = !visible;
    if (!visible) return false;
    const context = canvas.getContext("2d");
    const size = 224;
    context.clearRect(0, 0, size, size);
    context.drawImage(challenge.sourceImage, 0, 0, size, size);
    const baseline = challenge.baselineRgb.length >= 3 ? challenge.baselineRgb : [128, 128, 128];
    context.fillStyle = `rgb(${baseline[0]}, ${baseline[1]}, ${baseline[2]})`;
    const count = Number.isFinite(frame.patchCount) ? frame.patchCount : Math.round(frame.fraction * challenge.totalPatches);
    for (const patch of challenge.patchOrder.slice(0, count)) {
      const row = Math.floor(patch / challenge.columns);
      const column = patch % challenge.columns;
      context.fillRect(column * size / challenge.columns, row * size / challenge.rows, size / challenge.columns, size / challenge.rows);
    }
    canvas.setAttribute("aria-label", `${challenge.label}. ${count} of ${challenge.totalPatches} ranked image patches removed.`);
    return true;
  }

  function updateChallengeFrame(index) {
    const challenge = state.challenge;
    if (!challenge || !challenge.frames.length) return;
    const safeIndex = Math.max(0, Math.min(challenge.frames.length - 1, Number(index) || 0));
    state.challengeFrameIndex = safeIndex;
    const frame = challenge.frames[safeIndex];
    const start = Number(challenge.frames[0]?.probability);
    const probability = Number(frame.probability);
    const drawn = drawChallengeImage(challenge, frame);
    const hasImage = drawn || (typeof frame.image === "string" && frame.image.length > 0);
    $("#challenge-image").hidden = drawn || !hasImage;
    if (hasImage && !drawn) setImage($("#challenge-image"), frame.image, `${challenge.label} stress-test frame`);
    $("#challenge-frame-caption").textContent = hasImage
      ? (frame.label || `${Math.round(frame.fraction * 100)}% of ranked evidence removed`)
      : "Recorded probability from the shared patch-removal path.";
    $("#challenge-percent").textContent = `${Math.round(frame.fraction * 100)}%`;
    $("#challenge-status").textContent = `${Math.round(frame.fraction * 100)}% of ranked evidence removed`;
    $("#challenge-probability").textContent = Number.isFinite(probability) ? percent(probability) : "—";
    const change = Number.isFinite(probability) && Number.isFinite(start) ? probability - start : NaN;
    $("#challenge-change").textContent = Number.isFinite(change) ? `${change >= 0 ? "+" : ""}${(change * 100).toFixed(1)} pts` : "—";
    scheduleCharts("challenge");
  }

  function renderVerdict(result) {
    const methods = Array.isArray(result.methods) ? result.methods : [];
    const trace = record(result.trace);
    const verdict = record(trace.verdict || result.verdict);
    const strongestDeletion = methods.reduce((best, method) => !best || Number(method.deletion_auc) < Number(best.deletion_auc) ? method : best, null);
    const strongestInsertion = methods.reduce((best, method) => !best || Number(method.insertion_auc) > Number(best.insertion_auc) ? method : best, null);
    const predicted = result.prediction?.label || "the selected class";
    $("#verdict-summary").textContent = verdict.summary
      || `${predicted} is the explained prediction. The verdict compares complementary evidence lenses with the same patch-removal test rather than relying on one visual map.`;
    $("#verdict-class").textContent = predicted;
    $("#verdict-deletion").textContent = strongestDeletion
      ? `${strongestDeletion.label || labels[strongestDeletion.name] || strongestDeletion.name} · ${formatAuc(strongestDeletion.deletion_auc, result)}`
      : "—";
    $("#verdict-insertion").textContent = strongestInsertion
      ? `${strongestInsertion.label || labels[strongestInsertion.name] || strongestInsertion.name} · ${formatAuc(strongestInsertion.insertion_auc, result)}`
      : "—";
  }

  function renderTabs(methods) {
    const holder = $("#method-tabs");
    holder.replaceChildren();
    methods.forEach((method) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "method-tab";
      button.role = "tab";
      button.id = `method-tab-${method.name}`;
      button.dataset.method = method.name;
      button.setAttribute("aria-controls", "method-detail-panel");
      button.setAttribute("aria-selected", "false");
      button.tabIndex = -1;
      button.textContent = method.label || labels[method.name] || method.name;
      button.addEventListener("click", () => selectMethod(method.name));
      button.addEventListener("keydown", (event) => {
        const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
        if (!keys.includes(event.key)) return;
        const index = methods.findIndex((candidate) => candidate.name === method.name);
        const nextIndex = event.key === "Home"
          ? 0
          : event.key === "End"
            ? methods.length - 1
            : (index + (event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 1) + methods.length) % methods.length;
        const next = methods[nextIndex];
        event.preventDefault();
        selectMethod(next.name);
        $("#method-tab-" + next.name)?.focus();
      });
      holder.append(button);
    });
  }

  function selectMethod(name) {
    const method = state.result?.methods?.find((item) => item.name === name);
    if (!method) return;
    const changed = state.selectedMethod !== name;
    state.selectedMethod = name;
    $$(".method-tab").forEach((button) => {
      const selected = button.dataset.method === name;
      button.setAttribute("aria-selected", String(selected));
      button.tabIndex = selected ? 0 : -1;
    });
    $("#method-detail-panel").setAttribute("aria-labelledby", `method-tab-${name}`);
    setImage($("#method-overlay"), method.overlay, `${method.label || name} attribution overlay`);
    $("#method-family").textContent = safeText(method.family);
    $("#method-name").textContent = method.label || labels[name] || name;
    $("#method-description").textContent = method.description || "This method provides one view of model evidence.";
    $("#method-reading-guide").textContent = name === "rollout"
      ? "Brighter regions receive more attention through the transformer layers. This view is class-agnostic; compare it with a class-specific lens to inspect evidence for the prediction."
      : method.signed
        ? "Warm areas raise support for the selected class; cool areas reduce it. Strong colour measures influence under this method, not visual importance in general."
        : "Brighter regions are locations this method ranked as more supportive of the selected class. Compare this pattern with another lens before treating it as a conclusion.";
    $("#method-deletion").textContent = formatAuc(method.deletion_auc, state.result, 4);
    $("#method-insertion").textContent = formatAuc(method.insertion_auc, state.result, 4);
    $("#method-runtime").textContent = `${Number(method.runtime_s).toFixed(1)} s`;
    if (changed && !motionPreference.matches) {
      const panel = $("#method-detail-panel");
      panel.getAnimations().forEach((animation) => animation.cancel());
      panel.animate([
        { opacity: .25, transform: "translateY(14px)" },
        { opacity: 1, transform: "translateY(0)" },
      ], { duration: 650, easing: "cubic-bezier(.2,.7,.2,1)" });
    }
    if (state.preparedStages.has("challenge")) renderChallenge(state.result, name);
    if (state.preparedStages.has("evaluate")) renderComparison(state.result.methods || []);
    scheduleCharts();
  }

  function renderComparison(methods) {
    const holder = $("#comparison-list");
    holder.replaceChildren();
    const maxDeletion = Math.max(...methods.map((method) => Number(method.deletion_auc || 0)), .0001);
    const maxInsertion = Math.max(...methods.map((method) => Number(method.insertion_auc || 0)), .0001);
    methods.forEach((method) => {
      const row = element("div", "comparison-row");
      const isSelected = method.name === state.selectedMethod;
      row.classList.toggle("is-selected", isSelected);
      const bars = element("span", "comparison-bars");
      const metrics = [
        { key: "deletion", label: "Deletion AUC", value: method.deletion_auc, maximum: maxDeletion },
        { key: "insertion", label: "Insertion AUC", value: method.insertion_auc, maximum: maxInsertion },
      ];
      for (const { key, label, value, maximum } of metrics) {
        const metric = element("span", `comparison-metric comparison-metric--${key}`);
        const track = element("span", "comparison-track");
        track.setAttribute("aria-hidden", "true");
        const fill = document.createElement("i");
        const width = Math.max(4, (Number(value || 0) / maximum) * 100);
        fill.style.width = `${Math.min(100, width)}%`;
        track.append(fill);
        metric.append(
          element("span", "comparison-metric-label", label),
          track,
          element("span", "comparison-value", formatAuc(value, state.result)),
        );
        bars.append(metric);
      }
      const methodLabel = element("span", "comparison-method");
      methodLabel.append(
        element("b", "", method.label || labels[method.name] || method.name),
        element("small", "", isSelected ? "Active lens" : "Comparison lens"),
      );
      row.append(methodLabel, bars);
      holder.append(row);
    });
  }

  function stopEvaluationReveal() {
    evaluationObserver?.disconnect();
    evaluationObserver = undefined;
    evaluationScrollWait?.abort();
    evaluationScrollWait = undefined;
  }

  function revealEvaluation() {
    const stage = $("#trace-evaluate");
    if (state.traceStage !== "evaluate" || document.body.dataset.workspace !== "analysis" ||
      !stage.hasAttribute("data-reveal-metrics")) return;

    if ("IntersectionObserver" in window) {
      const visibleFraction = .2;
      evaluationObserver = new IntersectionObserver((entries, observer) => {
        if (observer !== evaluationObserver) return;
        for (const entry of entries) {
          if (entry.intersectionRatio < visibleFraction) continue;
          entry.target.setAttribute("data-metric-visible", "");
          observer.unobserve(entry.target);
        }
      }, { threshold: visibleFraction, rootMargin: "0px 0px -24px" });
    }
    const observe = (metric) => {
      if (evaluationObserver) evaluationObserver.observe(metric);
      else metric.setAttribute("data-metric-visible", "");
    };
    $$(".comparison-bars", stage).forEach(observe);

    const plots = $$(".curve-plot", stage);
    const page = document.scrollingElement;
    const entryScroll = page.scrollTop;
    const scrollThreshold = 8;
    const scrollWait = new AbortController();
    evaluationScrollWait = scrollWait;
    const observePlotsAfterScroll = () => {
      const canScroll = page.scrollHeight - page.clientHeight - entryScroll >= scrollThreshold;
      if (canScroll && page.scrollTop - entryScroll < scrollThreshold) return;
      scrollWait.abort();
      evaluationScrollWait = undefined;
      plots.forEach(observe);
    };
    window.addEventListener("scroll", observePlotsAfterScroll, { passive: true, signal: scrollWait.signal });
    window.addEventListener("resize", observePlotsAfterScroll, { signal: scrollWait.signal });
    observePlotsAfterScroll();
  }

  function drawCharts(result) {
    drawCurveChart($("#deletion-chart"), result, "deletion");
    drawCurveChart($("#insertion-chart"), result, "insertion");
  }

  function scheduleCharts(kind = "all") {
    if (kind === "all" || kind === "challenge") state.dirtyCharts.add("challenge");
    if (kind === "all" || kind === "evaluate") state.dirtyCharts.add("evaluate");
    if (state.chartFrame) return;
    state.chartFrame = requestAnimationFrame(() => {
      state.chartFrame = 0;
      if (document.body.dataset.workspace !== "analysis" || !state.result) return;
      if (state.dirtyCharts.has("challenge") && state.preparedStages.has("challenge") && $("#challenge-chart").clientWidth) {
        drawChallengeChart();
        state.dirtyCharts.delete("challenge");
      }
      if (state.dirtyCharts.has("evaluate") && state.preparedStages.has("evaluate") && $("#deletion-chart").clientWidth) {
        drawCharts(state.result);
        state.dirtyCharts.delete("evaluate");
      }
    });
  }

  function drawChallengeChart() {
    const canvas = $("#challenge-chart");
    const challenge = state.challenge;
    if (!canvas || !challenge || !Array.isArray(challenge.curve) || challenge.curve.length < 2) return;
    const context = canvas.getContext("2d");
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || 520;
    const height = 190;
    canvas.width = Math.floor(width * ratio);
    canvas.height = Math.floor(height * ratio);
    canvas.style.height = `${height}px`;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const margin = { top: 20, right: 18, bottom: 28, left: 36 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    context.strokeStyle = "#2d4037";
    context.lineWidth = 1;
    context.font = "11px system-ui";
    context.fillStyle = "#b5c7bd";
    for (let tick = 0; tick <= 4; tick += 1) {
      const y = margin.top + (chartHeight * tick) / 4;
      context.beginPath(); context.moveTo(margin.left, y); context.lineTo(width - margin.right, y); context.stroke();
      context.fillText((1 - tick / 4).toFixed(1), 5, y + 3);
    }
    context.beginPath();
    challenge.curve.forEach((value, index) => {
      const fraction = challenge.curveFractions[index] ?? index / (challenge.curve.length - 1);
      const x = margin.left + fraction * chartWidth;
      const y = margin.top + (1 - Math.max(0, Math.min(1, Number(value)))) * chartHeight;
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.strokeStyle = colors[state.selectedMethod] || "#b5e3c1";
    context.lineWidth = 3;
    context.stroke();
    const frame = challenge.frames[state.challengeFrameIndex];
    if (frame) {
      const x = margin.left + Math.max(0, Math.min(1, frame.fraction)) * chartWidth;
      const y = margin.top + (1 - Math.max(0, Math.min(1, Number(frame.probability)))) * chartHeight;
      context.fillStyle = "#edc27c";
      context.beginPath(); context.arc(x, y, 5, 0, Math.PI * 2); context.fill();
    }
    context.fillStyle = "#b5c7bd";
    context.fillText("Ranked evidence removed", margin.left, height - 7);
  }

  function drawCurveChart(canvas, result, direction) {
    const context = canvas.getContext("2d");
    const lines = $(".curve-lines", canvas.parentElement);
    const lineContext = lines.getContext("2d");
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || 640;
    const series = result.methods || [];
    const margin = { top: 28, right: 18, bottom: 34, left: 38 };
    context.font = "11px system-ui";
    let legendX = margin.left;
    let legendRow = 0;
    const legend = series.map((method) => {
      const label = method.label || labels[method.name] || method.name;
      const size = context.measureText(label).width + 30;
      if (legendX > margin.left && legendX + size > width - margin.right) {
        legendX = margin.left;
        legendRow += 1;
      }
      const entry = { label, name: method.name, x: legendX, row: legendRow };
      legendX += size;
      return entry;
    });
    const legendHeight = (legendRow + 1) * 21;
    const plotBottom = 245;
    const height = plotBottom + 42 + legendHeight;
    canvas.width = Math.floor(width * ratio);
    canvas.height = Math.floor(height * ratio);
    canvas.style.height = `${height}px`;
    lines.width = canvas.width;
    lines.height = canvas.height;
    lines.style.setProperty("--plot-offset", `${margin.left - 2}px`);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    lineContext.setTransform(ratio, 0, 0, ratio, 0, 0);
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = plotBottom - margin.top;
    context.strokeStyle = "#2d4037";
    context.lineWidth = 1;
    context.font = "11px system-ui";
    context.fillStyle = "#b5c7bd";
    for (let tick = 0; tick <= 4; tick += 1) {
      const y = margin.top + (chartHeight * tick) / 4;
      context.beginPath(); context.moveTo(margin.left, y); context.lineTo(width - margin.right, y); context.stroke();
      context.fillText((1 - tick / 4).toFixed(1), 6, y + 3);
    }
    context.fillText("0%", margin.left - 2, plotBottom + 19);
    context.textAlign = "right";
    context.fillText("100%", width - margin.right, plotBottom + 19);
    context.textAlign = "left";
    const values = result.curves?.[direction] || {};
    series.forEach((method) => {
      const curve = values[method.name];
      if (!Array.isArray(curve) || curve.length < 2) return;
      lineContext.beginPath();
      curve.forEach((value, index) => {
        const fraction = result.curves?.x?.[index] ?? index / (curve.length - 1);
        const x = margin.left + fraction * chartWidth;
        const y = margin.top + (1 - Math.max(0, Math.min(1, Number(value)))) * chartHeight;
        if (index === 0) lineContext.moveTo(x, y); else lineContext.lineTo(x, y);
      });
      lineContext.strokeStyle = colors[method.name] || "#b5e3c1";
      lineContext.lineWidth = method.name === state.selectedMethod ? 3 : 1.45;
      lineContext.globalAlpha = method.name === state.selectedMethod ? 1 : .72;
      lineContext.stroke();
    });
    context.fillStyle = "#b5c7bd";
    context.font = "11px system-ui";
    context.fillText("Target probability", margin.left, 13);
    legend.forEach((entry) => {
      const y = plotBottom + 42 + entry.row * 21;
      context.fillStyle = colors[entry.name] || "#b5e3c1";
      context.fillRect(entry.x, y - 5, 12, 3);
      context.fillStyle = "#c2d0c8";
      context.fillText(entry.label, entry.x + 16, y);
    });
  }

  function resetToExplore(target = $("#explore")) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    setBusy(false);
    hideProgress();
    clearError();
    $("#analysis").hidden = true;
    $("#configuration").hidden = true;
    state.result = null;
    state.requestGeneration += 1;
    state.resultGeneration += 1;
    state.challengeGeneration += 1;
    state.challenge = null;
    state.selectedMethod = null;
    state.preparedStages.clear();
    state.imagePromises.clear();
    state.dirtyCharts.clear();
    cancelAnimationFrame(state.chartFrame);
    cancelAnimationFrame(state.sliderFrame);
    state.chartFrame = 0;
    state.sliderFrame = 0;
    releaseUploadPreview();
    state.source = null;
    $("#image-upload").value = "";
    $$("[data-recent-id]").forEach((card) => card.classList.remove("is-selected"));
    setWorkspace("explore");
    if (target instanceof Element) {
      history.replaceState(null, "", "#explore");
      window.scrollTo({ top: 0, behavior: "instant" });
      scrollToSection(target);
    }
  }

  function openRoute(hash, focus = true) {
    const mode = hash === "#how-it-works" ? "how" : hash === "#explore" ? "explore" : "home";
    if (state.source || state.busy || state.result) resetToExplore(null);
    setWorkspace(mode);
    window.scrollTo({ top: 0, behavior: "instant" });
    if (mode === "how") showHowChapter(0, focus);
    else if (focus) scrollToSection(mode === "home" ? $("#top") : $("#explore"));
  }

  function closeInfoPopovers(except) {
    $$(".info-button[aria-expanded='true']").forEach((button) => {
      if (button === except) return;
      const popover = $("#" + button.getAttribute("aria-controls"));
      button.setAttribute("aria-expanded", "false");
      button.removeAttribute("aria-describedby");
      if (popover) popover.hidden = true;
    });
  }

  function positionInfoPopover(button, popover) {
    const rect = button.getBoundingClientRect();
    const bounds = popover.getBoundingClientRect();
    const left = Math.max(16, Math.min(window.innerWidth - bounds.width - 16, rect.left + rect.width / 2 - bounds.width / 2));
    const above = rect.top - bounds.height - 10;
    const top = above >= 16 ? above : Math.min(window.innerHeight - bounds.height - 16, rect.bottom + 10);
    popover.style.left = `${left}px`;
    popover.style.top = `${Math.max(16, top)}px`;
  }

  function installInfoButtons() {
    $$("[data-info]").forEach((button, index) => {
      if (!button.classList.contains("info-button") || button.dataset.infoReady === "true") return;
      const wrapper = button.closest(".info-wrap");
      if (!wrapper) return;
      const popover = document.createElement("span");
      const identifier = "info-detail-" + String(index + 1);
      popover.className = "info-popover";
      popover.id = identifier;
      popover.setAttribute("role", "tooltip");
      popover.textContent = button.dataset.info || "";
      popover.hidden = true;
      document.body.append(popover);
      button.setAttribute("aria-controls", identifier);
      button.setAttribute("aria-expanded", "false");
      button.dataset.infoReady = "true";
      button.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        const shouldOpen = button.getAttribute("aria-expanded") !== "true";
        closeInfoPopovers(button);
        button.setAttribute("aria-expanded", String(shouldOpen));
        popover.hidden = !shouldOpen;
        if (shouldOpen) {
          button.setAttribute("aria-describedby", identifier);
          positionInfoPopover(button, popover);
        } else {
          button.removeAttribute("aria-describedby");
        }
      });
    });
    document.addEventListener("click", (event) => {
      if (!event.target.closest(".info-wrap, .info-popover")) closeInfoPopovers();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeInfoPopovers();
    });
    window.addEventListener("scroll", () => closeInfoPopovers(), { passive: true });
  }

  function installListeners() {
    $("#samples").addEventListener("input", (event) => { setSamples(event.target.value); });
    $("#image-upload").addEventListener("change", onUpload);
    $("#run-analysis").addEventListener("click", runAnalysis);
    $("#change-image").addEventListener("click", () => resetToExplore());
    $("#complete-explore").addEventListener("click", () => resetToExplore());
    const deleteDialog = $("#delete-recent-dialog");
    $("#delete-recent-form").addEventListener("submit", deleteRecent);
    $("#delete-recent-cancel").addEventListener("click", () => deleteDialog.close());
    deleteDialog.addEventListener("cancel", (event) => {
      if ($("#delete-recent-confirm").disabled) event.preventDefault();
    });
    deleteDialog.addEventListener("close", () => { pendingDelete = null; });
    $$("a[href='#top'], a[href='#explore'], a[href='#how-it-works']").forEach((link) => {
      link.addEventListener("click", (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const hash = link.getAttribute("href");
        if (location.hash !== hash) history.pushState(null, "", hash);
        openRoute(hash);
      });
    });
    $$("[data-trace-advance]").forEach((button) => {
      button.addEventListener("click", () => advanceTrace(button.dataset.traceAdvance));
    });
    $("#challenge-slider").addEventListener("input", (event) => {
      state.challengeFrameIndex = Number(event.target.value) || 0;
      if (state.sliderFrame) return;
      state.sliderFrame = requestAnimationFrame(() => {
        state.sliderFrame = 0;
        updateChallengeFrame(state.challengeFrameIndex);
      });
    });
    installInfoButtons();
    window.Cinema.installNavigation(canMoveChapter, moveChapter);
    window.addEventListener("hashchange", () => openRoute(location.hash));
    window.addEventListener("resize", () => {
      closeInfoPopovers();
      scheduleCharts();
    });
  }

  installListeners();
  openRoute(location.hash, false);
})();

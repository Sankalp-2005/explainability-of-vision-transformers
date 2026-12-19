(() => {
  "use strict";

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const headerSound = document.querySelector("#sound-toggle");
  const navigation = document.querySelector("#chapter-navigation");
  const previousButton = navigation.querySelector('[data-chapter-direction="-1"]');
  const nextButton = navigation.querySelector('[data-chapter-direction="1"]');
  const position = document.querySelector("#chapter-position");
  const guideScenes = [...document.querySelectorAll(".guide-scene")];
  const guideFront = document.querySelector("#guide-ripple-front");
  const guideLens = document.querySelector("#guide-ripple-lens");
  const guideBand = document.querySelector("#guide-ripple-band-path");
  const guideCrest = document.querySelector("#guide-ripple-crest");
  const guideEcho = document.querySelector("#guide-ripple-echo");
  const lensHeight = .30;
  const traceSettleDuration = 170;
  guideLens.style.height = `${lensHeight * 100}%`;
  let transitionId = 0;
  let transitionActive = false;
  let traceTransition;
  let clearTraceLayers;
  let traceSettledAt = -Infinity;
  let traceScrollTimer;
  let guideIndex = 0;
  let guideFrame = 0;
  let guideTextMotion;

  function drawPattern(className, count) {
    const namespace = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(namespace, "svg");
    svg.setAttribute("viewBox", "-320 -320 640 640");
    svg.setAttribute("class", className);
    for (let ring = 0; ring < count; ring += 1) {
      const path = document.createElementNS(namespace, "path");
      const radius = 12 + 288 * (ring / (count - 1)) ** 1.37;
      const points = Array.from({ length: 97 }, (_, i) => {
        const angle = i / 96 * Math.PI * 2;
        const wave = .091;
        const r = radius * (1 + wave * Math.sin(angle * 5 + ring * .28) + wave * .42 * Math.cos(angle * 9));
        return `${(r * Math.cos(angle)).toFixed(1)},${(r * Math.sin(angle)).toFixed(1)}`;
      });
      path.setAttribute("d", `M${points.join("L")}Z`);
      path.setAttribute("opacity", String(.28 + .62 * (ring / count)));
      svg.append(path);
    }
    return svg;
  }

  document.querySelector(".progress-pattern").append(drawPattern("loader-lines", 34));

  function showGuideScene(index) {
    guideIndex = index;
    if (guideFrame) return;
    guideScenes.forEach((scene, i) => {
      scene.classList.toggle("is-current", i === index);
      scene.classList.remove("is-rippling");
    });
  }

  function stopPassage(holdTraceScroll = false) {
    transitionId += 1;
    transitionActive = false;
    traceTransition?.skipTransition();
    traceTransition = undefined;
    clearTraceLayers?.();
    clearTraceLayers = undefined;
    const root = document.documentElement;
    clearTimeout(traceScrollTimer);
    if (holdTraceScroll) {
      root.dataset.traceSettling = "";
      traceScrollTimer = setTimeout(() => { delete root.dataset.traceSettling; }, traceSettleDuration);
    } else {
      delete root.dataset.traceSettling;
    }
    delete root.dataset.traceMotion;
    cancelAnimationFrame(guideFrame);
    guideFrame = 0;
    guideLens.hidden = true;
    guideTextMotion?.cancel();
    showGuideScene(guideIndex);
  }

  function moveGuide(direction, showNext) {
    const incoming = guideScenes[guideIndex + direction];
    const outgoingText = document.querySelector(".how-chapter:not([hidden])");
    const duration = 1100;
    const textHandoff = .32;
    const start = performance.now();
    let changedChapter = false;

    function shapeFront(progress) {
      const travel = progress * progress * (3 - 2 * progress);
      const center = direction > 0 ? 1.16 - 1.32 * travel : -.16 + 1.32 * travel;
      const strength = Math.sin(progress * Math.PI);
      const phase = progress * Math.PI * 1.7;
      const points = Array.from({ length: 33 }, (_, index) => {
        const x = -.05 + 1.1 * index / 32;
        const slope = .19 * (.5 - x);
        const ripples = .045 * Math.sin(x * 6.28 - phase) + .018 * Math.sin(x * 14 + phase);
        return { x: x.toFixed(4), y: direction * strength * (slope + ripples) };
      });
      const path = (offset, scale) => `M${points.map(({ x, y }) => `${x},${(offset + y * scale).toFixed(4)}`).join("L")}`;
      const edge = direction > 0 ? 1.28 : -.28;

      // The mask and both echoes share a wave. Refraction is only drawn around its edge.
      guideFront.setAttribute("d", `${path(center, 1)} L1.05,${edge} H-.05 Z`);
      const band = path(.5, 1 / lensHeight);
      guideBand.setAttribute("d", band);
      guideCrest.setAttribute("d", band);
      guideEcho.setAttribute("d", path(.5 + .135 * direction, .84 / lensHeight));
      guideLens.style.transform = `translateY(${(center / lensHeight - .5) * 100}%)`;
      guideLens.style.setProperty("--guide-ripple-strength", String(strength ** 1.35));
    }

    shapeFront(0);
    guideLens.hidden = false;
    incoming.classList.add("is-rippling");
    guideTextMotion = outgoingText.animate([
      { opacity: 1, transform: "translateY(0)" },
      { opacity: 0, transform: `translateY(${-6 * direction}px)`, filter: "blur(2px)" },
    ], { duration: duration * textHandoff, easing: "ease-in-out", fill: "forwards" });

    function advance(time) {
      const progress = reducedMotion.matches ? 1 : Math.max(0, Math.min(1, (time - start) / duration));
      shapeFront(progress);
      if (!changedChapter && progress >= textHandoff) {
        changedChapter = true;
        showNext();
        guideTextMotion.cancel();
        if (!reducedMotion.matches) {
          const text = document.querySelector(".how-chapter:not([hidden])");
          guideTextMotion = text.animate([
            { opacity: 0, transform: `translateY(${8 * direction}px)`, filter: "blur(3px)" },
            { opacity: 1, transform: "translateY(0)", filter: "blur(0)" },
          ], { duration: duration * .64, easing: "cubic-bezier(.24,.56,.26,1)", fill: "both" });
        }
      }
      if (progress < 1) guideFrame = requestAnimationFrame(advance);
      else stopPassage();
    }

    guideFrame = requestAnimationFrame(advance);
  }

  function crossfadeTraceStages(showNext) {
    const outgoing = document.querySelector("[data-trace-stage]:not([hidden])");
    if (!outgoing) {
      showNext();
      return;
    }

    // Keep the previous stage at its visible position while the live page moves to the next one.
    const { top, left, width } = outgoing.getBoundingClientRect();
    const departingStyle = {
      "--trace-exit-inset": `${top}px auto auto ${left}px`,
      "--trace-exit-width": `${width}px`,
      "--trace-exit-display": getComputedStyle(outgoing).display,
    };
    for (const [property, value] of Object.entries(departingStyle)) {
      outgoing.style.setProperty(property, value);
    }
    const wasInert = outgoing.inert;
    outgoing.inert = true;
    outgoing.classList.add("trace-departing");
    let incoming;
    let animations = [];
    clearTraceLayers = () => {
      animations.forEach((animation) => animation.cancel());
      outgoing.classList.remove("trace-departing");
      outgoing.inert = wasInert;
      for (const property of Object.keys(departingStyle)) outgoing.style.removeProperty(property);
      incoming?.classList.remove("trace-arriving");
    };

    showNext();
    incoming = document.querySelector("[data-trace-stage]:not([hidden])");
    incoming?.classList.add("trace-arriving");
    animations = [...outgoing.getAnimations(), ...(incoming?.getAnimations() || [])]
      .filter(({ animationName }) => animationName === "trace-stage-out" || animationName === "trace-stage-in");
    return Promise.all(animations.map((animation) => animation.finished));
  }

  async function moveTrace(direction, showNext, id) {
    document.documentElement.dataset.traceMotion = direction > 0 ? "forward" : "backward";
    if (typeof document.startViewTransition === "function") {
      // Move the two rendered views on the compositor while the live DOM switches chapters.
      traceTransition = document.startViewTransition(() => {
        if (id === transitionId) showNext();
      });
      traceTransition.ready.catch(() => {});
      await traceTransition.finished;
      return;
    }

    await crossfadeTraceStages(showNext);
  }

  reducedMotion.addEventListener("change", ({ matches }) => {
    if (!matches) return;
    traceTransition?.skipTransition();
    clearTraceLayers?.();
  });

  async function move(kind, direction, showNext) {
    if (transitionActive) return;
    if (reducedMotion.matches) {
      showNext();
      return;
    }
    transitionActive = true;
    if (kind === "ripple") {
      moveGuide(direction, showNext);
      return;
    }
    const id = ++transitionId;
    try {
      await moveTrace(direction, showNext, id);
    } catch (error) {
      if (error.name !== "AbortError") throw error;
    } finally {
      if (id === transitionId) {
        traceSettledAt = performance.now();
        stopPassage(true);
      }
    }
  }

  function updateNavigation(index, total) {
    navigation.hidden = total < 2;
    position.textContent = `${index + 1} / ${total}`;
    previousButton.disabled = index <= 0;
    nextButton.disabled = index >= total - 1;
  }

  function installNavigation(canMove, go) {
    let wheelTime = 0;
    let wheelDistance = 0;
    let wheelConsumed = false;
    let touch;
    let chapterKey;
    const analysisActive = () => document.body.dataset.workspace === "analysis";
    const traceSettling = (time) => analysisActive() && time - traceSettledAt < traceSettleDuration;
    const isAtEdge = (direction) => {
      const page = document.scrollingElement;
      return direction < 0 ? page.scrollTop <= 3 : page.scrollHeight - page.scrollTop - page.clientHeight <= 3;
    };
    const navigate = (direction) => {
      if (transitionActive || !canMove(direction)) return false;
      go(direction);
      return true;
    };

    navigation.addEventListener("click", (event) => {
      const button = event.target.closest("[data-chapter-direction]");
      if (button) navigate(Number(button.dataset.chapterDirection));
    });

    window.addEventListener("wheel", (event) => {
      if (event.ctrlKey || Math.abs(event.deltaX) > Math.abs(event.deltaY) || !event.deltaY) return;
      const direction = Math.sign(event.deltaY);
      const now = performance.now();
      const analysis = analysisActive();
      // Trackpad inertia belongs to the gesture that started the chapter change.
      if (now - wheelTime > (analysis ? 250 : 170)) {
        wheelDistance = 0;
        wheelConsumed = false;
      }
      wheelTime = now;
      if (transitionActive || traceSettling(now) || wheelConsumed) {
        if (analysis) wheelConsumed = true;
        if (event.cancelable) event.preventDefault();
        return;
      }
      if (!canMove(direction) || !isAtEdge(direction)) {
        wheelDistance = 0;
        return;
      }
      if (event.cancelable) event.preventDefault();
      const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 120 : 1;
      if (Math.sign(wheelDistance) !== direction) wheelDistance = 0;
      wheelDistance += event.deltaY * units;
      const threshold = analysis ? 30 : 24;
      if (Math.abs(wheelDistance) >= threshold) wheelConsumed = navigate(direction);
    }, { passive: false });

    window.addEventListener("keydown", (event) => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey ||
        event.target.closest?.("input, button, a, select, textarea, summary, [contenteditable]")) return;
      const keys = { ArrowDown: 1, PageDown: 1, ArrowUp: -1, PageUp: -1, " ": event.shiftKey ? -1 : 1 };
      const direction = keys[event.key];
      if (!direction) return;
      if (analysisActive() && (transitionActive || traceSettling(performance.now()) ||
        (event.repeat && event.code === chapterKey))) {
        event.preventDefault();
        return;
      }
      if (!event.repeat && isAtEdge(direction) && navigate(direction)) {
        chapterKey = event.code;
        event.preventDefault();
      }
    });
    window.addEventListener("keyup", (event) => {
      if (event.code === chapterKey) chapterKey = undefined;
    });

    window.addEventListener("touchstart", (event) => {
      touch = null;
      if (transitionActive || traceSettling(performance.now()) || event.touches.length !== 1 ||
        event.target.closest?.("input, button, a")) return;
      const point = event.touches[0];
      touch = { x: point.clientX, y: point.clientY, top: isAtEdge(-1), bottom: isAtEdge(1) };
    }, { passive: true });
    window.addEventListener("touchend", (event) => {
      if (!touch) return;
      const point = event.changedTouches[0];
      const delta = touch.y - point.clientY;
      const threshold = analysisActive() ? 44 : 36;
      if (Math.abs(delta) >= threshold && Math.abs(delta) > Math.abs(touch.x - point.clientX) * 1.4 &&
        (delta > 0 ? touch.bottom : touch.top) && navigate(Math.sign(delta)) &&
        event.cancelable && analysisActive()) event.preventDefault();
      touch = null;
    }, { passive: false });
    window.addEventListener("touchcancel", () => { touch = null; }, { passive: true });
    document.addEventListener("workspacechange", () => {
      stopPassage();
      wheelConsumed = false;
      wheelDistance = 0;
      traceSettledAt = -Infinity;
      chapterKey = undefined;
      touch = null;
    });
  }

  const sound = document.querySelector("#background-music");
  sound.volume = .29;
  let soundAllowed = false;
  let muted = false;
  try { muted = localStorage.getItem("vit-sound-muted") === "true"; } catch (_) { /* Optional preference. */ }

  function reflectSound() {
    const label = soundAllowed && !muted ? "Pause background music" : "Play background music";
    headerSound.setAttribute("aria-label", label);
    headerSound.title = label;
  }

  function setSoundMotion(playing) {
    headerSound.dataset.playing = String(playing && soundAllowed && !muted && !document.hidden);
  }

  function syncSound() {
    reflectSound();
    if (muted || !soundAllowed || document.hidden) {
      setSoundMotion(false);
      sound.pause();
      return;
    }
    if (!sound.paused) return;
    sound.play().catch((error) => {
      if (error.name === "AbortError") return;
      soundAllowed = false;
      setSoundMotion(false);
      reflectSound();
    });
  }

  sound.addEventListener("playing", () => setSoundMotion(!sound.paused));
  for (const event of ["pause", "waiting", "ended", "error"]) {
    sound.addEventListener(event, () => setSoundMotion(false));
  }
  headerSound.addEventListener("click", () => {
    muted = soundAllowed && !muted;
    soundAllowed = true;
    try { localStorage.setItem("vit-sound-muted", String(muted)); } catch (_) { /* Optional preference. */ }
    syncSound();
  });
  document.addEventListener("click", (event) => {
    if (event.target.closest("#sound-toggle")) return;
    soundAllowed = true;
    syncSound();
  });
  document.addEventListener("visibilitychange", syncSound);
  reflectSound();

  let pointerFrame = 0;
  document.addEventListener("pointermove", (event) => {
    if (pointerFrame || event.pointerType !== "mouse") return;
    const control = event.target.closest(".button, .upload-entry, .method-choice, .image-card, .method-tab, .icon-control");
    if (!control) return;
    pointerFrame = requestAnimationFrame(() => {
      pointerFrame = 0;
      const bounds = control.getBoundingClientRect();
      control.style.setProperty("--pointer-x", `${event.clientX - bounds.left}px`);
      control.style.setProperty("--pointer-y", `${event.clientY - bounds.top}px`);
    });
  }, { passive: true });

  window.Cinema = { installNavigation, updateNavigation, move, showGuideScene };
})();

(() => {
  "use strict";

  const canvas = document.querySelector("#token-scene");
  const visual = canvas?.parentElement;
  const story = canvas?.closest(".spatial-story");
  const stage = story?.querySelector(".spatial-stage");
  const track = story?.querySelector(".spatial-track");
  const title = story?.querySelector(".spatial-copy");
  const heading = title?.querySelector("h1");
  const header = document.querySelector(".site-header");
  const footer = story?.querySelector(".spatial-footer");
  const fallback = visual?.querySelector(".spatial-fallback img");
  const navigation = story?.querySelector(".scene-method-nav");
  const context = canvas?.getContext("2d");
  if (!window.TokenPatches || !context || !visual || !stage || !track || !title || !heading ||
    !header || !footer || !fallback || !navigation) {
    delete document.body.dataset.homeEntry;
    return;
  }

  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const artLabel = visual.getAttribute("aria-label");
  const inputSource = fallback.src;
  const methods = Array.from(footer.querySelectorAll("[data-scene-overlay]"), (caption) => ({
    caption,
    label: caption.querySelector("h3").textContent,
    source: caption.dataset.sceneOverlay,
    image: null,
  }));
  const defaultMethod = methods[0];
  const sceneEnd = .96;
  const methodChangeDuration = 1300;
  // Keep the earlier openings available by URL for comparison.
  const intro = new URLSearchParams(window.location.search).get("intro");
  const useWireframeIntro = intro !== "assembled-grid";
  const scatterGrid = intro !== "wireframe";
  const refinedIntro = useWireframeIntro && scatterGrid && intro !== "classic-grid";
  const entryDuration = refinedIntro ? 2850 : (useWireframeIntro ? 5200 : 6200);
  const entryRenderer = useWireframeIntro ? drawEntry : drawRevealEntry;
  const structureReady = .225;
  const wireframeEnd = refinedIntro ? .35 : (useWireframeIntro ? .38 : .34);
  const surfaceEnd = refinedIntro ? .78 : (useWireframeIntro ? .72 : .84);
  const lensScale = 2.55;
  const columns = 14;
  const { ease, liftNearPointer, liftEasing, patchFace, createPainter } = window.TokenPatches;
  const { polygon, drawTexture, drawTile } = createPainter(context, columns);
  const tiles = Array.from({ length: columns ** 2 }, (_, index) => {
    const column = index % columns;
    const row = Math.floor(index / columns);
    const x = (column + .5) / columns - .5;
    const y = (row + .5) / columns - .5;
    const wireDelay = .03 + Math.random() * .2;
    return { column, row, x, y, wireDelay, lift: Math.cos(column * .65 + row * .4), hover: 0 };
  });
  const entryNodes = Array.from({ length: 48 }, (_, index) => ({
    x: (index % 8 / 7 - .5) * 1.7 + Math.sin(index * 2.3) * .05,
    y: (Math.floor(index / 8) / 5 - .5) * 1.35 + Math.cos(index * 1.7) * .05,
    z: Math.sin(index * .9) * .13,
  }));

  let inputImage;
  let selectedMethod = defaultMethod;
  let displayedOverlay;
  let availableMethods = [defaultMethod];
  let galleryLoading = false;
  let needsPaint = false;
  let methodChange = null;
  let queuedMethod = null;
  let frame = 0;
  let inView = true;
  let needsResize = true;
  let stickyTop = 0;
  let isSticky = false;
  let width = 0;
  let height = 0;
  let titleEdge = 0;
  let footerEdge = 0;
  let pixelRatio = 1;
  let lastProgress = -1;
  let lastTime = 0;
  let pointer = null;
  let hoverPeak = 0;
  let hoverPending = false;
  let entryElapsed = 0;
  let entryProgress = motion.matches ? 1 : 0;

  if (entryProgress < 1) story.dataset.sceneEntry = "wireframe";
  syncEntryChrome();

  function isActive() {
    return !document.hidden && document.body.dataset.workspace === "home";
  }

  function syncEntryChrome() {
    const playing = entryProgress < 1 && !motion.matches
      && document.body.dataset.workspace === "home";
    if (!playing) {
      delete document.body.dataset.homeEntry;
      for (const property of ["--entry-opacity", "--entry-offset", "--entry-visibility"]) {
        header.style.removeProperty(property);
      }
      for (const property of ["--entry-opacity", "--entry-offset"]) {
        heading.style.removeProperty(property);
      }
      return;
    }
    if (document.body.dataset.homeEntry !== "playing") document.body.dataset.homeEntry = "playing";
    const chrome = ease(.06, .5, entryProgress);
    const text = ease(.025, .38, entryProgress);
    header.style.setProperty("--entry-opacity", chrome.toFixed(3));
    header.style.setProperty("--entry-offset", `${(-8 * (1 - chrome)).toFixed(1)}px`);
    header.style.setProperty("--entry-visibility", chrome > 0 ? "visible" : "hidden");
    heading.style.setProperty("--entry-opacity", text.toFixed(3));
    heading.style.setProperty("--entry-offset", `${(12 * (1 - text)).toFixed(1)}px`);
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = url;
    });
  }

  function syncNavigation() {
    const hidden = availableMethods.length < 2 || (!motion.matches && !story.hasAttribute("data-scene-complete"));
    if (navigation.hidden !== hidden) navigation.hidden = hidden;
  }

  function loadGallery() {
    if (galleryLoading) return;
    galleryLoading = true;
    Promise.allSettled(methods.slice(1).map(async (method) => {
      method.image = await loadImage(method.source);
    })).then(() => {
      availableMethods = methods.filter((method) => method.image);
      syncNavigation();
    });
  }

  function describeMethod() {
    visual.setAttribute("aria-label", `Cat image with the ${selectedMethod.label} explanation overlay`);
  }

  function showStaticMethod() {
    fallback.src = selectedMethod.image.src;
    story.dataset.phase = "2";
    describeMethod();
    loadGallery();
  }

  function selectMethod(method) {
    if (method === selectedMethod) return;
    selectedMethod.caption.removeAttribute("data-selected");
    selectedMethod = method;
    selectedMethod.caption.setAttribute("data-selected", "");
    needsPaint = true;
    if (motion.matches) showStaticMethod();
    else schedule();
  }

  function stepMethod(direction) {
    if (navigation.hidden) return;
    const index = availableMethods.indexOf(queuedMethod?.method ?? methodChange?.to ?? selectedMethod);
    const count = availableMethods.length;
    const method = availableMethods[(index + direction + count) % count];
    if (motion.matches) selectMethod(method);
    else if (methodChange) queuedMethod = { method, direction };
    else startMethodChange(method, direction);
  }

  function startMethodChange(method, direction) {
    if (method === selectedMethod) return;
    methodChange = { from: selectedMethod, to: method, direction, startedAt: null, progress: 0 };
    schedule();
  }

  function endMethodChange() {
    const destination = queuedMethod?.method ?? methodChange?.to;
    methodChange = null;
    queuedMethod = null;
    if (destination) {
      selectMethod(destination);
      needsPaint = true;
    }
  }

  function updateMethodChange(time, complete) {
    if (!methodChange) return;
    if (!complete) {
      endMethodChange();
      return;
    }
    methodChange.startedAt ??= time;
    methodChange.progress = clamp((time - methodChange.startedAt) / methodChangeDuration);
    if (methodChange.progress >= .5) selectMethod(methodChange.to);
    if (methodChange.progress < 1) return;

    const next = queuedMethod;
    methodChange = null;
    queuedMethod = null;
    needsPaint = true;
    if (next) startMethodChange(next.method, next.direction);
  }

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function resize() {
    const bounds = canvas.getBoundingClientRect();
    width = bounds.width;
    height = bounds.height;
    titleEdge = title.offsetHeight + 10;
    footerEdge = footer.offsetTop - 12;
    pixelRatio = Math.min(window.devicePixelRatio || 1, 1.75);
    canvas.width = Math.max(1, Math.round(width * pixelRatio));
    canvas.height = Math.max(1, Math.round(height * pixelRatio));
    const stageStyle = getComputedStyle(stage);
    stickyTop = Number.parseFloat(stageStyle.top) || 0;
    isSticky = stageStyle.position === "sticky";
    lastProgress = -1;
    needsResize = false;
  }

  function drawLine(x1, y1, x2, y2) {
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
  }

  function backdrop(progress) {
    context.clearRect(0, 0, width, height);
    const glow = context.createRadialGradient(width * .48, height * .44, 0,
      width * .48, height * .44, Math.max(width, height) * .65);
    glow.addColorStop(0, "rgba(32, 61, 51, .6)");
    glow.addColorStop(.58, "rgba(20, 35, 30, .2)");
    glow.addColorStop(1, "rgba(20, 35, 30, 0)");
    context.fillStyle = glow;
    context.fillRect(0, 0, width, height);

    const horizon = height * (.59 - .06 * progress);
    const grid = context.createLinearGradient(0, horizon, 0, height);
    grid.addColorStop(0, "rgba(155, 225, 190, 0)");
    grid.addColorStop(.65, "rgba(155, 225, 190, .23)");
    grid.addColorStop(1, "rgba(155, 225, 190, .05)");
    context.strokeStyle = grid;
    context.lineWidth = 1;
    context.beginPath();
    for (let line = -7; line <= 7; line += 1) {
      drawLine(width * .5 + line * 7, horizon, width * .5 + line * width * .16, height);
    }
    for (let line = 1; line <= 9; line += 1) {
      const y = horizon + (height - horizon) * (line / 9) ** 2;
      drawLine(0, y, width, y);
    }
    context.stroke();

  }

  function projector(yaw, pitch, side, centerY) {
    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);
    const sinX = Math.sin(pitch);
    const cosX = Math.cos(pitch);
    const lens = side * lensScale;

    return (x, y, z) => {
      const horizontal = x * cosY + z * sinY;
      const rotatedDepth = z * cosY - x * sinY;
      const vertical = y * cosX - rotatedDepth * sinX;
      const depth = y * sinX + rotatedDepth * cosX;
      const scale = lens / (lens - depth);
      return { x: width / 2 + horizontal * scale, y: centerY + vertical * scale, depth };
    };
  }

  function pointerOnImage(project, side) {
    if (!pointer) return null;
    const { left, top } = canvas.getBoundingClientRect();
    const point = { x: pointer.x - left, y: pointer.y - top };
    const half = side / 2;
    const corners = [project(-half, -half, 0), project(half, -half, 0), project(half, half, 0), project(-half, half, 0)];
    const inside = corners.every((a, index) => {
      const b = corners[(index + 1) % corners.length];
      return (b.x - a.x) * (point.y - a.y) >= (b.y - a.y) * (point.x - a.x);
    });
    return inside ? point : null;
  }

  function updateHover(project, side, strength, elapsed) {
    const point = strength > 0 ? pointerOnImage(project, side) : null;
    hoverPending = false;
    if (!point && hoverPeak === 0) return false;

    const advanceLift = liftEasing(elapsed);
    let changed = false;
    hoverPeak = 0;
    for (const tile of tiles) {
      let target = 0;
      if (point) {
        const center = project(tile.x * side, tile.y * side, 0);
        const distance = Math.hypot(point.x - center.x, point.y - center.y);
        target = strength * liftNearPointer(distance, side);
      }
      const lift = advanceLift(tile.hover, target);
      changed ||= lift !== tile.hover;
      hoverPending ||= lift !== target;
      hoverPeak = Math.max(hoverPeak, lift);
      tile.hover = lift;
    }
    return changed;
  }

  function releasePointer() {
    pointer = null;
    if (hoverPeak) schedule();
  }

  function resetHover() {
    pointer = null;
    hoverPeak = 0;
    hoverPending = false;
    for (const tile of tiles) tile.hover = 0;
  }

  function placeHeatmap(opacity, side, centerY, yaw, pitch, fit = 1) {
    const overlay = selectedMethod.image;
    if (displayedOverlay !== overlay) {
      displayedOverlay?.remove();
      overlay.className = "spatial-heatmap";
      overlay.alt = "";
      canvas.after(overlay);
      displayedOverlay = overlay;
    }
    const style = overlay.style;
    style.opacity = opacity;
    if (!opacity) return;
    style.width = `${side}px`;
    style.top = `${centerY}px`;
    style.transform = `translate(-50%, -50%) scale(${fit}) perspective(${side * lensScale}px) rotateX(${pitch}rad) rotateY(${yaw}rad)`;
  }

  function fitPatches(patches, centerY, imageHeight) {
    let extentX = 0;
    let extentY = 0;
    for (const patch of patches) {
      for (const face of patch.back ? [patch.front, patch.back] : [patch.front]) {
        for (const point of face) {
          extentX = Math.max(extentX, Math.abs(point.x - width / 2));
          extentY = Math.max(extentY, Math.abs(point.y - centerY));
        }
      }
    }
    return Math.min(1, width * .46 / extentX, imageHeight * .5 / extentY);
  }

  function drawEntryField(project, side, progress, opacity = 1) {
    const visibility = opacity * ease(0, .18, progress) * (1 - ease(.46, .8, progress));
    if (visibility <= 0) return;
    const spread = 1.13 - .13 * ease(0, .7, progress);
    const points = entryNodes.map((node) => project(
      node.x * side * spread, node.y * side * spread, node.z * side
    ));
    context.lineWidth = .7;
    points.forEach((point, index) => {
      const alpha = visibility * (.15 + .2 * Math.sin(index * 1.6) ** 2);
      const trace = ease((index % 7) * .012, .3 + (index % 7) * .012, progress);
      context.strokeStyle = `rgba(191, 242, 216, ${alpha})`;
      context.beginPath();
      const neighbors = [];
      if (index % 8 < 7) neighbors.push(index + 1);
      if (index < 40) neighbors.push(index + 8);
      if (index < 40 && index % 8 < 7 && index % 2 === 0) neighbors.push(index + 9);
      for (const neighbor of neighbors) {
        const end = points[neighbor];
        drawLine(point.x, point.y,
          point.x + (end.x - point.x) * trace, point.y + (end.y - point.y) * trace);
      }
      context.stroke();
      context.fillStyle = `rgba(210, 255, 228, ${visibility * .6})`;
      context.fillRect(point.x - 1, point.y - 1, 2, 2);
    });
  }

  function tracePatch(points, progress) {
    let remaining = progress * 4;
    context.beginPath();
    context.moveTo(points[0].x, points[0].y);
    for (let edge = 0; edge < 4 && remaining > 0; edge += 1) {
      const start = points[edge];
      const end = points[(edge + 1) % 4];
      const fraction = Math.min(1, remaining);
      context.lineTo(start.x + (end.x - start.x) * fraction,
        start.y + (end.y - start.y) * fraction);
      remaining -= 1;
    }
    context.stroke();
  }

  function drawEntry(side, centerY, yaw, pitch, imageHeight, progress) {
    const camera = ease(0, .78, progress);
    const approach = refinedIntro ? .14 : .28;
    const size = side * (1 - approach * (1 - camera));
    const project = projector(
      yaw - (refinedIntro ? .22 : .38) * (1 - camera),
      pitch + (refinedIntro ? .12 : .2) * (1 - camera), size, centerY
    );
    const half = size / columns / 2;
    const patches = tiles.map((tile) => {
      const distance = Math.hypot(tile.x, tile.y) * Math.SQRT2;
      const delay = .04 + .18 * distance + .018 * (tile.row % 3);
      const wire = scatterGrid ? ease(tile.wireDelay, tile.wireDelay + .1, progress)
        : ease(delay, delay + .15, progress);
      // The last outline finishes by .33, before the first tile takes on color.
      const textureStart = refinedIntro
        ? wireframeEnd + .14 * distance + .23 * (tile.wireDelay - .03)
        : delay + .13;
      const opacity = ease(textureStart, textureStart + (refinedIntro ? .22 : .26), progress);
      const wave = clamp((progress - .48 - .13 * (tile.y + .5)) / .29);
      const lift = Math.sin(Math.PI * wave) ** 2 * (refinedIntro ? .46 : 1);
      const x = tile.x * size * (1 + .028 * lift);
      const y = tile.y * size * (1 + .035 * lift) - size * .012 * lift;
      const z = size * (.075 + .035 * tile.lift) * lift;
      const halfPatch = half - size * (.00055 + .0018 * lift);
      const tiltX = halfPatch * .3 * tile.lift * lift;
      const tiltY = halfPatch * .35 * lift;
      const face = (depth) => patchFace(project, x, y, depth, halfPatch, tiltX, tiltY);
      return {
        column: tile.column,
        row: tile.row,
        hover: lift,
        front: face(z),
        back: lift > .025 ? face(z - size * .026 * lift) : null,
        depth: project(x, y, z).depth,
        wire,
        opacity,
        lift,
      };
    }).sort((a, b) => a.depth - b.depth);
    const fit = fitPatches(patches, centerY, imageHeight);
    const blueprint = 1 - ease(.43, .86, progress);

    context.save();
    context.beginPath();
    context.rect(0, Math.max(0, centerY - imageHeight / 2), width, imageHeight);
    context.clip();
    context.translate(width / 2, centerY);
    context.scale(fit, fit);
    context.translate(-width / 2, -centerY);
    drawEntryField(project, size, progress, refinedIntro ? .42 : 1);
    for (const patch of patches) {
      if (patch.wire <= 0 && patch.opacity <= 0) continue;
      context.lineWidth = .75;
      if (refinedIntro) {
        const outline = patch.wire * blueprint * (1 - .58 * patch.opacity);
        const rim = patch.wire * (.11 + .32 * patch.lift) + .48 * outline;
        drawTile(patch, inputImage, inputImage, 0, rim, patch.opacity);
        continue;
      }
      drawTile(patch, inputImage, inputImage, 0,
        patch.wire * (.11 + .52 * patch.lift), patch.opacity);
      if (blueprint <= 0 || patch.wire <= 0) continue;
      const outlineOpacity = blueprint * (scatterGrid ? patch.wire : 1);
      const trace = scatterGrid ? 1 : patch.wire;
      context.lineWidth = 2.8;
      context.strokeStyle = `rgba(181, 245, 211, ${outlineOpacity * .09})`;
      tracePatch(patch.front, trace);
      context.lineWidth = .8;
      context.strokeStyle = `rgba(205, 255, 229, ${outlineOpacity * .75})`;
      tracePatch(patch.front, trace);
      if (patch.row % 4 === 1 && patch.column % 4 === 1 && patch.wire === 1) {
        const corner = patch.front[0];
        context.font = "8px ui-monospace, monospace";
        context.fillStyle = `rgba(215, 255, 234, ${blueprint * .7})`;
        context.fillText(String(patch.row * columns + patch.column + 1).padStart(3, "0"),
          corner.x + 3, corner.y + 10);
      }
    }
    context.restore();
  }

  function drawRevealEntry(side, centerY, yaw, pitch, imageHeight, progress) {
    // The frame reaches its resting pose and holds empty before the photo fills it.
    const assembly = clamp(progress / structureReady);
    const approach = ease(0, 1, assembly);
    const size = side * (.68 + .32 * approach);
    const project = projector(
      yaw - .34 * (1 - approach), pitch + .22 * (1 - approach), size, centerY
    );
    const half = size * (.5 / columns - .00055);
    const fill = clamp((progress - wireframeEnd) / (surfaceEnd - wireframeEnd));
    const gridGlow = 1 - ease(wireframeEnd, 1, progress);
    const network = assembly * .43 + ease(wireframeEnd, surfaceEnd, progress) * .37;
    const patches = tiles.map((tile) => {
      const traceStart = Math.hypot(tile.x, tile.y) * .7;
      const fillStart = (tile.y + .5 + .15 * (tile.x + .5)) * .65;
      return {
        column: tile.column,
        row: tile.row,
        front: patchFace(project, tile.x * size, tile.y * size, 0, half),
        wire: ease(traceStart, traceStart + .5, assembly),
        opacity: ease(fillStart, fillStart + .24, fill),
      };
    });
    const fit = fitPatches(patches, centerY, imageHeight);
    context.save();
    context.beginPath();
    context.rect(0, Math.max(0, centerY - imageHeight / 2), width, imageHeight);
    context.clip();
    context.translate(width / 2, centerY);
    context.scale(fit, fit);
    context.translate(-width / 2, -centerY);
    drawEntryField(project, size, network);

    for (const patch of patches) {
      const { front, wire, opacity } = patch;
      if (wire <= 0) continue;
      if (opacity < 1) {
        polygon(front);
        context.fillStyle = `rgba(35, 79, 61, ${wire * (1 - opacity) * .27})`;
        context.fill();
      }
      drawTexture(inputImage, patch, opacity);
      const rim = wire * (.11 + gridGlow * (.48 - .33 * opacity));
      context.lineWidth = .75;
      context.strokeStyle = `rgba(183, 241, 208, ${rim})`;
      if (wire < 1) tracePatch(front, wire);
      else {
        polygon(front);
        context.stroke();
      }
    }
    context.restore();
  }

  function drawMethodChange(side, centerY, yaw, pitch, imageHeight) {
    const { from, to, direction, progress } = methodChange;
    const imageOpacity = progress < .5 ? 1 - ease(0, .22, progress) : ease(.78, 1, progress);
    placeHeatmap(imageOpacity, side, centerY, yaw, pitch);
    if (imageOpacity === 1) return;

    const turn = Math.sin(Math.PI * progress) ** 2;
    const project = projector(yaw + direction * .28 * turn, pitch - .13 * turn, side, centerY);
    const half = side / columns / 2;
    const patches = tiles.map((tile) => {
      // Stagger the same token grid in the direction of travel, then close each seam.
      const delay = .20 * (tile.x * direction + .5) + .04 * (tile.y + .5);
      const phase = clamp((progress - delay) / .76);
      const lift = Math.sin(Math.PI * phase) ** 2;
      const x = side * (tile.x * (1 + .17 * turn) + direction * .027 * lift);
      const y = side * (tile.y * (1 + .13 * turn) - .025 * lift);
      const z = side * (.075 + .055 * tile.lift) * lift;
      const halfPatch = half - side * (.00055 + .0025 * lift);
      const tiltX = direction * halfPatch * (.2 + .18 * tile.lift) * lift;
      const tiltY = halfPatch * .36 * lift;
      const face = (depth) => patchFace(project, x, y, depth, halfPatch, tiltX, tiltY);
      return {
        column: tile.column,
        row: tile.row,
        hover: 0,
        front: face(z),
        back: lift > .025 ? face(z - side * .026 * lift) : null,
        depth: project(x, y, z).depth,
        blend: ease(.28, .72, phase),
        rim: .06 * (1 - imageOpacity) + .34 * lift,
      };
    });
    patches.sort((a, b) => a.depth - b.depth);
    const fit = fitPatches(patches, centerY, imageHeight);

    context.save();
    context.translate(width / 2, centerY);
    context.scale(fit, fit);
    context.translate(-width / 2, -centerY);
    context.lineWidth = .75;
    for (const patch of patches) {
      drawTile(patch, from.image, to.image, patch.blend, patch.rim);
    }
    context.restore();
  }

  function paint(progress, arrival, revealLabels, elapsed) {
    const finish = ease(.63, sceneEnd, progress);
    const turn = ease(0, .49, progress) * (1 - finish);
    const yaw = -.17 + turn * .46;
    const pitch = .08 + turn * .34;
    const separation = clamp(progress * 2.1) * (1 - ease(.58, .88, progress));
    const attribution = ease(.66, .91, progress);
    const merged = ease(.88, sceneEnd, progress);
    const endTop = Math.max(14, height * .025);
    const openingBottom = height - 20;
    const top = titleEdge * (1 - arrival) + endTop * arrival;
    const bottom = openingBottom * (1 - revealLabels) + footerEdge * revealLabels;
    const imageHeight = Math.max(1, bottom - top);
    // Both resting poses use the same scale, with room for the title or the controls.
    const restingHeight = Math.max(1, Math.min(openingBottom - titleEdge, footerEdge - endTop));
    const side = Math.min(width * (width <= 650 ? .88 : .83), restingHeight * (.96 + .1 * arrival * (1 - finish)));
    const centerY = top + imageHeight / 2;
    const project = projector(yaw, pitch, side, centerY);
    const hoverStrength = methodChange || entryProgress < 1
      ? 0 : 1 - ease(.025, .19, progress) + ease(.9, sceneEnd, progress);
    const hoverChanged = updateHover(project, side, hoverStrength, elapsed);
    if (!methodChange && !needsPaint && !hoverChanged && progress === lastProgress) return;

    if (progress >= sceneEnd && progress !== lastProgress) {
      navigation.style.setProperty("--scene-method-center", `${centerY}px`);
      navigation.style.setProperty("--scene-method-side", `${side}px`);
    }

    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    backdrop(progress);
    if (entryProgress < 1) {
      entryRenderer(side, centerY, yaw, pitch, imageHeight, entryProgress);
      return;
    }
    if (methodChange) {
      drawMethodChange(side, centerY, yaw, pitch, imageHeight);
      return;
    }
    // A single projected image lets the rejoined heatmap read without tile seams.
    if (merged === 1 && hoverPeak === 0) {
      placeHeatmap(merged, side, centerY, yaw, pitch);
      return;
    }

    context.lineWidth = .75;
    const half = side / columns / 2;
    const gap = side * (.00055 * (1 - merged) + separation * .003);
    const projectedTiles = tiles.map((tile) => {
      const x = tile.x * side * (1 + .12 * separation);
      const floorY = tile.y * side * (1 + .14 * separation);
      const y = floorY - side * .032 * tile.hover;
      const z = side * (.15 * separation * tile.lift + .15 * tile.hover);
      const halfTile = half - gap - side * .002 * tile.hover;
      const tilt = halfTile * tile.hover * .56;
      const face = (depth) => patchFace(project, x, y, depth, halfTile, tilt * tile.lift * .35, tilt);
      const depth = side * (.026 * separation + .042 * tile.hover);
      return {
        column: tile.column,
        row: tile.row,
        hover: tile.hover,
        front: face(z),
        back: separation > .04 || tile.hover > .025 ? face(z - depth) : null,
        floor: tile.hover > .025 ? patchFace(project, x, floorY, 0, half) : null,
        depth: project(x, y, z).depth,
      };
    });

    projectedTiles.sort((a, b) => a.depth - b.depth);
    // Keep the lifted outer patches inside the visual, including narrow layouts.
    const fit = fitPatches(projectedTiles, centerY, imageHeight);
    placeHeatmap(merged * (1 - ease(0, .21, hoverPeak)), side, centerY, yaw, pitch, fit);
    context.save();
    context.translate(width / 2, centerY);
    context.scale(fit, fit);
    context.translate(-width / 2, -centerY);
    for (const tile of projectedTiles) {
      if (!tile.floor) continue;
      polygon(tile.floor);
      context.fillStyle = `rgba(142, 239, 187, ${tile.hover * .38})`;
      context.fill();
    }
    const rim = (.11 + separation * .36) * (1 - merged);
    for (const tile of projectedTiles) {
      drawTile(tile, inputImage, selectedMethod.image, attribution, rim + tile.hover * .72);
    }
    context.restore();
  }

  function render(time) {
    frame = 0;
    if (!inputImage || !inView || motion.matches || !isActive()) {
      lastTime = 0;
      return;
    }
    if (needsResize) resize();
    if (!width || !height) return;

    const bounds = track.getBoundingClientRect();
    const distance = isSticky
      ? Math.max(1, bounds.height - stage.offsetHeight)
      : Math.max(1, height + window.innerHeight * .25);
    const origin = isSticky ? stickyTop : window.innerHeight * .55;
    const target = clamp((origin - bounds.top) / distance);
    // Time-based damping smooths wheel steps equally across refresh rates.
    const frameTime = lastTime ? time - lastTime : 16;
    const elapsed = Math.min(50, frameTime);
    const entering = entryProgress < 1;
    if (entering) {
      // Let the default opening keep time even when rendering briefly falls behind.
      entryElapsed += useWireframeIntro && !refinedIntro ? elapsed : frameTime;
      entryProgress = clamp(entryElapsed / entryDuration);
      needsPaint = true;
      if (entryProgress < 1) {
        const entryPhase = entryProgress < wireframeEnd ? "wireframe"
          : entryProgress < surfaceEnd ? "surface" : "settling";
        if (story.dataset.sceneEntry !== entryPhase) story.dataset.sceneEntry = entryPhase;
      } else {
        delete story.dataset.sceneEntry;
      }
      syncEntryChrome();
    }
    const smoothing = 1 - Math.exp(-elapsed / 145);
    const delta = target - lastProgress;
    const speedLimit = elapsed / 1550;
    let progress = entering ? 0
      : lastProgress < 0 ? target
        : lastProgress + Math.sign(delta) * Math.min(Math.abs(delta) * smoothing, speedLimit);
    if (Math.abs(target - progress) < .0002) progress = target;
    lastTime = time;
    const complete = !entering && target >= sceneEnd && progress >= sceneEnd;
    story.toggleAttribute("data-scene-complete", complete);
    syncNavigation();
    if (progress >= .5) loadGallery();
    updateMethodChange(time, complete);
    if (progress <= .025) selectMethod(defaultMethod);

    const arrival = ease(.005, .22, progress);
    const revealLabels = ease(.13, .29, progress);
    paint(progress, arrival, revealLabels, elapsed);
    if (progress !== lastProgress) {
      const intro = 1 - arrival;
      story.style.setProperty("--intro-opacity", intro.toFixed(3));
      story.style.setProperty("--intro-offset", `${((intro - 1) * 31).toFixed(1)}px`);
      story.style.setProperty("--intro-visibility", intro > 0 ? "visible" : "hidden");
      story.style.setProperty("--scene-label-opacity", revealLabels.toFixed(3));
      lastProgress = progress;
      canvas.classList.add("is-rendered");
    }
    const phase = progress < .32 ? "0" : progress < .69 ? "1" : "2";
    if (needsPaint || story.dataset.phase !== phase) {
      if (story.dataset.phase !== phase) story.dataset.phase = phase;
      if (phase === "2") describeMethod();
      else if (visual.getAttribute("aria-label") !== artLabel) visual.setAttribute("aria-label", artLabel);
    }
    needsPaint = false;
    if (entering || progress !== target || hoverPending || methodChange) schedule();
    else lastTime = 0;
  }

  function schedule() {
    if (!frame && inputImage && inView && !motion.matches && isActive()) {
      frame = requestAnimationFrame(render);
    }
  }

  function invalidateSize() {
    needsResize = true;
    schedule();
  }

  motion.addEventListener("change", () => {
    if (motion.matches) {
      entryProgress = 1;
      delete story.dataset.sceneEntry;
      syncEntryChrome();
      resetHover();
      endMethodChange();
      canvas.classList.remove("is-rendered");
      story.classList.remove("is-interactive");
      story.dataset.phase = "0";
      story.removeAttribute("data-scene-complete");
      navigation.removeAttribute("style");
      cancelAnimationFrame(frame);
      frame = 0;
      if (inputImage) showStaticMethod();
    } else if (inputImage) {
      fallback.src = inputSource;
      story.classList.add("is-interactive");
    }
    syncNavigation();
    invalidateSize();
  });

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      schedule();
    }).observe(track);
  }

  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(invalidateSize);
    [canvas, title, footer].forEach((element) => observer.observe(element));
  }
  window.addEventListener("resize", invalidateSize, { passive: true });
  window.addEventListener("scroll", schedule, { passive: true });
  navigation.querySelectorAll("[data-scene-step]").forEach((button) => {
    button.addEventListener("click", () => stepMethod(Number(button.dataset.sceneStep)));
  });
  document.addEventListener("keydown", (event) => {
    if (!isActive() || navigation.hidden || event.defaultPrevented || event.repeat || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    if (event.target.closest?.("a, button, input, select, textarea, [contenteditable]") && !navigation.contains(event.target)) return;
    event.preventDefault();
    stepMethod(event.key === "ArrowLeft" ? -1 : 1);
  });
  visual.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || motion.matches) return;
    pointer = { x: event.clientX, y: event.clientY };
    schedule();
  }, { passive: true });
  visual.addEventListener("pointerleave", releasePointer, { passive: true });
  window.addEventListener("blur", releasePointer);
  document.addEventListener("workspacechange", () => {
    syncEntryChrome();
    if (!isActive()) {
      resetHover();
      methodChange = null;
      queuedMethod = null;
      cancelAnimationFrame(frame);
      frame = 0;
      lastTime = 0;
      selectMethod(defaultMethod);
    }
    invalidateSize();
  });
  document.addEventListener("visibilitychange", () => {
    lastTime = 0;
    if (document.hidden) pointer = null;
    schedule();
  });

  Promise.all([
    loadImage(inputSource),
    loadImage(defaultMethod.source),
  ]).then(([input, overlay]) => {
    inputImage = input;
    defaultMethod.image = overlay;
    if (motion.matches) showStaticMethod();
    else story.classList.add("is-interactive");
    invalidateSize();
  }).catch(() => {
    entryProgress = 1;
    syncEntryChrome();
    delete story.dataset.sceneEntry;
    // The static image and caption remain available if the scene cannot load.
  });
})();

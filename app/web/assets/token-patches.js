(() => {
  "use strict";

  function ease(start, end, value) {
    const t = Math.max(0, Math.min(1, (value - start) / (end - start)));
    return t * t * (3 - 2 * t);
  }

  function liftNearPointer(distance, side) {
    return 1 - ease(0, side * .21, distance);
  }

  function liftEasing(elapsed) {
    const rise = 1 - Math.exp(-elapsed / 70);
    const settle = 1 - Math.exp(-elapsed / 165);
    return (value, target) => {
      const delta = target - value;
      const next = value + delta * (delta > 0 ? rise : settle);
      return Math.abs(target - next) < .002 ? target : next;
    };
  }

  function patchFace(project, x, y, z, half, tiltX = 0, tiltY = 0, halfY = half) {
    return [
      project(x - half, y - halfY, z - tiltX + tiltY),
      project(x + half, y - halfY, z + tiltX + tiltY),
      project(x + half, y + halfY, z + tiltX - tiltY),
      project(x - half, y + halfY, z - tiltX - tiltY),
    ];
  }

  function createPainter(context, columns, rows = columns) {
    function polygon(points) {
      context.beginPath();
      context.moveTo(points[0].x, points[0].y);
      points.slice(1).forEach(({ x, y }) => context.lineTo(x, y));
      context.closePath();
    }

    function drawTexture(image, tile, opacity) {
      if (opacity <= 0) return;
      const [topLeft, topRight, , bottomLeft] = tile.front;
      const sourceWidth = image.naturalWidth / columns;
      const sourceHeight = image.naturalHeight / rows;
      // Map the source pixels onto the projected face of the patch.
      context.save();
      context.transform(topRight.x - topLeft.x, topRight.y - topLeft.y,
        bottomLeft.x - topLeft.x, bottomLeft.y - topLeft.y, topLeft.x, topLeft.y);
      context.globalAlpha = opacity;
      context.drawImage(image, tile.column * sourceWidth, tile.row * sourceHeight,
        sourceWidth, sourceHeight, 0, 0, 1, 1);
      context.restore();
    }

    function drawTile(tile, from, to, blend, rim, opacity = 1) {
      if (tile.back) {
        const [a, b, c, d] = tile.front;
        const [, backB, backC, backD] = tile.back;
        context.fillStyle = tile.hover > .025 ? "#294c3d" : "#14281f";
        polygon([b, backB, backC, c]);
        context.fill();
        context.fillStyle = "#426b58";
        polygon([d, c, backC, backD]);
        context.fill();
        context.fillStyle = "#11241b";
        polygon([a, b, c, d]);
        context.fill();
      }
      if (blend < 1) drawTexture(from, tile, opacity);
      drawTexture(to, tile, blend * opacity);
      if (rim <= 0) return;
      polygon(tile.front);
      context.strokeStyle = `rgba(183, 241, 208, ${rim})`;
      context.stroke();
    }

    return { polygon, drawTexture, drawTile };
  }

  window.TokenPatches = { ease, liftNearPointer, liftEasing, patchFace, createPainter };

  const view = document.querySelector(".tokenized-image-view");
  const image = view?.querySelector("#tokenized-image");
  const canvas = view?.querySelector("canvas");
  const stage = view?.closest("[data-trace-stage]");
  const context = canvas?.getContext("2d");
  if (!context || !image || !stage) return;

  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let pointer;
  let frame = 0;
  let lastTime = 0;
  let lifts = [];
  let columns = 0;
  let rows = 0;
  let painter;

  function reset() {
    pointer = null;
    cancelAnimationFrame(frame);
    frame = 0;
    lastTime = 0;
    lifts.fill(0);
    canvas.hidden = true;
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(render);
  }

  function render(time) {
    frame = 0;
    if (motion.matches || document.hidden || stage.hidden || !image.complete || !image.naturalWidth ||
      document.body.dataset.workspace !== "analysis" || document.documentElement.hasAttribute("data-trace-motion")) {
      reset();
      return;
    }

    const bounds = view.getBoundingClientRect();
    const { width, height } = bounds;
    if (!width || !height) { reset(); return; }
    const style = view.style;
    const nextColumns = Number(style.getPropertyValue("--trace-columns")) || 14;
    const nextRows = Number(style.getPropertyValue("--trace-rows")) || 14;
    if (nextColumns !== columns || nextRows !== rows) {
      columns = nextColumns;
      rows = nextRows;
      lifts = new Float32Array(columns * rows);
      painter = createPainter(context, columns, rows);
    }

    const ratio = Math.min(width / image.naturalWidth, height / image.naturalHeight);
    const photoWidth = image.naturalWidth * ratio;
    const photoHeight = image.naturalHeight * ratio;
    const tileWidth = photoWidth / columns;
    const tileHeight = photoHeight / rows;
    const side = Math.max(photoWidth, photoHeight);
    const left = bounds.left + (width - photoWidth) / 2;
    const top = bounds.top + (height - photoHeight) / 2;
    const point = pointer && { x: pointer.x - left, y: pointer.y - top };
    const inside = point && point.x >= 0 && point.x <= photoWidth && point.y >= 0 && point.y <= photoHeight;
    const advanceLift = liftEasing(lastTime ? Math.min(50, time - lastTime) : 16);
    const raised = [];
    let settling = false;

    for (let index = 0; index < lifts.length; index += 1) {
      const column = index % columns;
      const row = Math.floor(index / columns);
      const x = (column + .5) * tileWidth;
      const y = (row + .5) * tileHeight;
      const target = inside ? liftNearPointer(Math.hypot(point.x - x, point.y - y), side) : 0;
      const lift = advanceLift(lifts[index], target);
      lifts[index] = lift;
      settling ||= lift !== target;
      if (lift > 0) raised.push({ column, row, x, y, hover: lift });
    }

    if (raised.length === 0) { reset(); return; }
    // Match the canvas overscan in CSS so edge patches have room to lift.
    const bleed = .12;
    const pixelRatio = Math.min(devicePixelRatio || 1, 1.75);
    const rasterWidth = Math.round(width * (1 + bleed * 2) * pixelRatio);
    const rasterHeight = Math.round(height * (1 + bleed * 2) * pixelRatio);
    if (canvas.width !== rasterWidth) canvas.width = rasterWidth;
    if (canvas.height !== rasterHeight) canvas.height = rasterHeight;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, rasterWidth, rasterHeight);
    context.setTransform(pixelRatio, 0, 0, pixelRatio,
      pixelRatio * (width * bleed + left - bounds.left),
      pixelRatio * (height * bleed + top - bounds.top));

    const project = (x, y, z) => {
      const scale = side * 2.55 / (side * 2.55 - z);
      return { x: photoWidth / 2 + (x - photoWidth / 2) * scale,
        y: photoHeight / 2 + (y - photoHeight / 2) * scale };
    };
    for (const tile of raised) {
      context.fillStyle = `rgba(7, 25, 17, ${tile.hover * .78})`;
      context.fillRect(tile.column * tileWidth, tile.row * tileHeight, tileWidth, tileHeight);
    }
    raised.sort((a, b) => a.hover - b.hover);
    context.lineWidth = .8;
    for (const tile of raised) {
      const lift = tile.hover;
      const half = tileWidth * (.5 - .045 * lift);
      const halfY = tileHeight * (.5 - .045 * lift);
      const tilt = half * lift * .56;
      const y = tile.y - side * .032 * lift;
      const z = side * .15 * lift;
      const front = patchFace(project, tile.x, y, z, half, tilt * .25, tilt, halfY);
      const back = lift > .025
        ? patchFace(project, tile.x, y, z - side * .042 * lift, half, tilt * .25, tilt, halfY)
        : null;
      painter.drawTile({ ...tile, front, back }, image, image, 0, lift * .72, ease(0, .09, lift));
    }
    canvas.hidden = false;
    lastTime = settling ? time : 0;
    if (settling) schedule();
  }

  function settle() {
    pointer = null;
    if (!canvas.hidden) schedule();
  }

  image.addEventListener("load", () => {
    const aspect = image.naturalWidth / image.naturalHeight;
    view.style.setProperty("--patch-field-width", `${Math.min(1, aspect) * 100}%`);
    view.style.setProperty("--patch-field-height", `${Math.min(1, 1 / aspect) * 100}%`);
    if (pointer) schedule();
  });
  view.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || motion.matches) return;
    pointer = { x: event.clientX, y: event.clientY };
    schedule();
  }, { passive: true });
  view.addEventListener("pointerleave", settle);
  view.addEventListener("pointercancel", reset);
  window.addEventListener("scroll", settle, { passive: true });
  window.addEventListener("resize", reset);
  window.addEventListener("blur", reset);
  motion.addEventListener("change", reset);
  document.addEventListener("workspacechange", reset);
  document.addEventListener("visibilitychange", reset);
  new MutationObserver(reset).observe(stage, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(reset).observe(image, { attributes: true, attributeFilter: ["src"] });
})();

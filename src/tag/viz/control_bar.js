// tag.viz control bar, injected by Scene.write_html through plotly's post_script ({plot_id} is filled in by plotly).
// It replaces plotly's built-in animation slider, whose redraw cost grows with the frame count (ADR 0003).
// Frame names, UTC times, elapsed seconds and readout rows come from layout.meta.tag_viz (one entry per frame).
(function () {
  const gd = document.getElementById("{plot_id}");
  const meta = gd.layout.meta.tag_viz;
  const n = meta.frames.length;
  const BASE_FPS = 10;
  const OPTS = { frame: { duration: 0, redraw: true }, transition: { duration: 0 }, mode: "immediate" };

  const bar = document.createElement("div");
  bar.id = "tag-viz-controls-{plot_id}";
  bar.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:6px;font:13px sans-serif";
  const el = (tag, attrs, text) => {
    const e = document.createElement(tag);
    Object.assign(e, attrs);
    if (text !== undefined) e.textContent = text;
    bar.appendChild(e);
    return e;
  };
  const back = el("button", { title: "Step back one frame" }, "◀");
  const play = el("button", { title: "Play / pause" }, "Play");
  const fwd = el("button", { title: "Step forward one frame" }, "▶");
  const seek = el("input", { type: "range", min: 0, max: n - 1, step: 1, value: 0, title: "Seek" });
  seek.style.flex = "1 1 200px";
  const speed = el("select", { title: "Playback speed" });
  for (const s of [0.25, 0.5, 1, 2, 4, 8]) {
    const o = document.createElement("option");
    o.value = s;
    o.textContent = "×" + s;
    o.selected = s === 1;
    speed.appendChild(o);
  }
  // Sun toggle, only when the figure has a Sun vector (a RIC view): the trace is found by the meta tag that
  // meta.sun_trace names.
  const sunIndex = meta.sun_trace === undefined ? -1 : gd.data.findIndex((t) => t.meta === meta.sun_trace);
  if (sunIndex >= 0) {
    const sun = el("button", { id: "tag-viz-sun-{plot_id}", title: "Show / hide the Sun vector" });
    const sunLabel = () => (sun.textContent = gd.data[sunIndex].visible === false ? "Sun: off" : "Sun: on");
    sun.addEventListener("click", async () => {
      await Plotly.restyle(gd, { visible: gd.data[sunIndex].visible === false }, [sunIndex]);
      sunLabel();
    });
    sunLabel();
  }
  const clock = el("span", {});
  clock.style.cssText = "font-family:monospace;white-space:pre";
  const readout = document.createElement("div");
  readout.style.cssText = "padding:0 6px 6px;font:12px monospace;white-space:pre";
  gd.parentNode.insertBefore(bar, gd);
  gd.parentNode.insertBefore(readout, gd);

  let current = 0;
  let playing = false;
  let busy = false;
  let pending = null;

  function label(k) {
    clock.textContent = meta.utc[k] + "   t = " + meta.elapsed[k].toFixed(1) + " s";
    readout.textContent = meta.readout.map((row) => row.label + ": " + row.values[k]).join("\n");
  }

  // Draw frame k. A request made while a draw is in flight replaces any older one, so dragging the seek bar
  // never queues up stale frames.
  async function show(k) {
    current = Math.max(0, Math.min(n - 1, k));
    seek.value = current;
    label(current);
    if (busy) {
      pending = current;
      return;
    }
    busy = true;
    try {
      await Plotly.animate(gd, [meta.frames[current]], OPTS);
    } finally {
      busy = false;
    }
    if (pending !== null) {
      const p = pending;
      pending = null;
      await show(p);
    }
  }

  function pause() {
    playing = false;
    play.textContent = "Play";
  }

  async function run() {
    playing = true;
    play.textContent = "Pause";
    if (current >= n - 1) await show(0);
    while (playing && current < n - 1) {
      const start = performance.now();
      await show(current + 1);
      const wait = 1000 / (BASE_FPS * Number(speed.value)) - (performance.now() - start);
      if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
    }
    pause();
  }

  play.addEventListener("click", () => (playing ? pause() : run()));
  back.addEventListener("click", () => {
    pause();
    show(current - 1);
  });
  fwd.addEventListener("click", () => {
    pause();
    show(current + 1);
  });
  seek.addEventListener("input", () => {
    pause();
    show(Number(seek.value));
  });
  label(0);
})();

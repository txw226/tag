// tag.viz control bar, injected by Scene.write_eci_html / write_ric_html through plotly's post_script ({plot_id} is
// filled in by plotly). It replaces plotly's built-in animation slider, whose redraw cost grows with the frame count
// (ADR 0003). Frame names, UTC times, elapsed seconds, readout rows, the Sun traces' tag and the share of the figure
// the grid takes come from layout.meta.tag_viz (one entry per frame where per-frame).
(function () {
  const gd = document.getElementById("{plot_id}");
  const meta = gd.layout.meta.tag_viz;
  const n = meta.frames.length;
  const BASE_FPS = 10;
  const OPTS = { frame: { duration: 0, redraw: true }, transition: { duration: 0 }, mode: "immediate" };

  // The header (control bar, then readout) sticks to the top of the window; the figure below it is sized so its
  // grid fills the rest of the window, and any strips sit below that, reached by scrolling.
  const header = document.createElement("div");
  header.style.cssText = "position:sticky;top:0;z-index:10;background:white;border-bottom:1px solid #ddd";
  const bar = document.createElement("div");
  bar.id = "tag-viz-controls-{plot_id}";
  bar.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:6px;font:13px sans-serif";
  header.appendChild(bar);
  const el = (tag, attrs, text) => {
    const e = document.createElement(tag);
    Object.assign(e, attrs);
    if (text !== undefined) e.textContent = text;
    bar.appendChild(e);
    return e;
  };
  const reverse = el("button", { title: "Play in reverse / pause (r)" }, "◀◀");
  const back = el("button", { title: "Step back one frame (←)" }, "|◀");
  const play = el("button", { title: "Play / pause (Space)" }, "Play");
  const fwd = el("button", { title: "Step forward one frame (→)" }, "▶|");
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
  const reset = el("button", { title: "Restore every panel's initial ranges and cameras" }, "Reset view");
  // Sun toggle, only when the figure has Sun vectors (the RIC page): one per panel, found by the meta tag that
  // meta.sun_trace names, shown or hidden together.
  const sunIndices =
    meta.sun_trace === undefined ? [] : gd.data.flatMap((t, i) => (t.meta === meta.sun_trace ? [i] : []));
  if (sunIndices.length > 0) {
    const sun = el("button", { id: "tag-viz-sun-{plot_id}", title: "Show / hide the Sun vector" });
    const sunShown = () => gd.data[sunIndices[0]].visible !== false;
    const sunLabel = () => (sun.textContent = sunShown() ? "Sun: on" : "Sun: off");
    sun.addEventListener("click", async () => {
      await Plotly.restyle(gd, { visible: !sunShown() }, sunIndices);
      sunLabel();
    });
    sunLabel();
  }
  const clock = el("span", {});
  clock.style.cssText = "font-family:monospace;white-space:pre";
  const readout = document.createElement("div");
  readout.style.cssText = "padding:0 6px 6px;font:12px monospace;white-space:pre";
  if (meta.readout.length > 0) header.appendChild(readout);
  gd.parentNode.insertBefore(header, gd);
  document.body.style.margin = "0";

  // Size the figure to the window and refit the 2D panels: plotly only ever widens an equal-aspect panel's range to
  // fill it (constrain="range"), so each resize starts again from the built ranges (this undoes a 2D zoom).
  function fit() {
    const height = Math.max(200, (window.innerHeight - header.offsetHeight) / meta.grid_fraction);
    gd.style.height = height + "px";
    Plotly.Plots.resize(gd).then(() => Plotly.relayout(gd, meta.ranges));
  }
  window.addEventListener("resize", fit);
  new ResizeObserver(fit).observe(header); // the header grows when its controls wrap or the readout fills in

  // The initial ranges of every 2D axis, as built (gd.layout holds the ranges plotly widened them to), and every
  // 3D scene's camera: Reset view restores them.
  const initial = { ...meta.ranges };
  for (const key of Object.keys(gd.layout)) {
    if (/^scene\d*$/.test(key)) initial[key + ".camera"] = JSON.parse(JSON.stringify(gd._fullLayout[key].camera));
  }

  let current = 0;
  let direction = 0; // +1 playing forward, -1 in reverse, 0 paused
  let run = 0; // bumped on every play or pause, so a superseded playback loop stops
  let busy = false;
  let pending = null;

  function label(k) {
    clock.textContent = meta.utc[k] + "   t = " + meta.elapsed[k].toFixed(1) + " s";
    readout.textContent = meta.readout.map((row) => row.label + ": " + row.values[k]).join("\n");
  }

  // Draw frame k. A request made while a draw is in flight replaces any older one, so dragging the seek bar or
  // holding an arrow key never queues up stale frames.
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

  function setDirection(d) {
    direction = d;
    run += 1;
    play.textContent = d === 0 ? "Play" : "Pause";
    reverse.style.fontWeight = d === -1 ? "bold" : "";
  }

  const pause = () => setDirection(0);

  // Play in direction d until the first or last frame, where playback stops (it never wraps around). Asked to play
  // from the end it is heading for, it starts over from the other end.
  async function playback(d) {
    setDirection(d);
    const mine = run;
    if (current + d < 0 || current + d > n - 1) await show(d > 0 ? 0 : n - 1);
    while (run === mine && current + d >= 0 && current + d <= n - 1) {
      const start = performance.now();
      await show(current + d);
      const wait = 1000 / (BASE_FPS * Number(speed.value)) - (performance.now() - start);
      if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
    }
    if (run === mine) pause();
  }

  // Space and the play button: play forward, or pause if anything is playing.
  const togglePlay = () => (direction === 0 ? playback(1) : pause());
  // r and the ◀◀ button: play in reverse, or pause if already reversing (forward play switches straight to reverse).
  const toggleReverse = () => (direction === -1 ? pause() : playback(-1));
  function step(d) {
    pause();
    show(current + d);
  }

  play.addEventListener("click", togglePlay);
  reverse.addEventListener("click", toggleReverse);
  back.addEventListener("click", () => step(-1));
  fwd.addEventListener("click", () => step(1));
  seek.addEventListener("input", () => {
    pause();
    show(Number(seek.value));
  });
  // Reset view keeps the frame and the play state: frames never carry layout, so playback carries on.
  reset.addEventListener("click", () => Plotly.relayout(gd, initial));

  // Shortcut keys work wherever focus is on the page, overriding the seek bar's, the speed menu's and a focused
  // button's own handling of them (a button would otherwise also "click" on Space). Held arrows repeat the step.
  const KEYS = { " ": togglePlay, r: toggleReverse, R: toggleReverse };
  document.addEventListener(
    "keydown",
    (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        e.stopPropagation();
        step(e.key === "ArrowLeft" ? -1 : 1);
      } else if (e.key in KEYS) {
        e.preventDefault();
        e.stopPropagation();
        if (!e.repeat) KEYS[e.key]();
      }
    },
    true,
  );
  document.addEventListener(
    "keyup",
    (e) => {
      if (e.key === " ") e.preventDefault();
    },
    true,
  );
  label(0);
})();

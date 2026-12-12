# Orbit visualization is our own plotly page, not Vizard or Cesium

`tag.viz` (#40) renders a run as two self-contained plotly HTML pages, all from plain arrays: an ECI page, and a RIC page about a chief or virtual chief (a 2×2 grid of C vs R, C vs I, 3D RIC and R vs I, with a covariance bubble and its marginal ellipses, plus synced stats plots below; #54). We chose writing our own over adopting an existing open-source viewer because none of them met the whole brief, and Tag's inertial frame is deliberately loosely defined, which tools with strict frames turn into frame-mismatch bugs.

## Considered Options

- **Basilisk Vizard** (ISC, a Unity desktop app fed protobuf `.bin` files): the most polished 3D view, with Hill-frame relative orbits, Sun pointing lines and per-frame ellipsoids. Rejected because:
  - its relative-orbit chief must be a spacecraft, so a virtual chief is a hack
  - its ellipsoids are axis-aligned in the Hill or body frame, so a correlated covariance needs a fake attitude
  - it has no stats plots or custom readouts, and no single-frame step
  - it needs a desktop install with a GPU and can't share a file
  - it expects well-defined frames and time
- **CesiumJS + CZML** (Apache-2.0): the best timeline and globe, but a moving relative frame is awkward, and it's a large JS bundle needing a local server and Ion workarounds offline.
- **PyVista/VTK**: good 3D rendering, but heavy, a desktop window only, and play/stats would be hand-built anyway.
- **GMAT, Cosmographia, OpenSpace, NASA 42, CNES VTS**: mission or astronomy tools that are too heavy, data-format bound (SPICE, CIC), not open source (VTS), or unable to play back external data (42).
- **Hand-written three.js**: fast and flexible, but it means maintaining JS. It's the fallback if plotly's speed stops being enough.

## Consequences

- plotly's built-in animation slider is not used. A throwaway prototype (two 3D scenes, two stats strips, 7 moving traces) measured in headless Chromium with software WebGL: the slider makes each frame cost O(frames), 60 ms at 300 frames and 190 ms at 3000. Without it, it's 45–54 ms at either count. `tag.viz` therefore injects its own small JS control bar (play/pause, reverse play, step, seek, speed, reset view, shortcut keys). Frames update only moving traces, axis ranges are fixed up front, and frames are thinned to `max_frames`.
- An embedded page is about 4.7 MB of plotly.js plus about 10 KB per frame. A CDN option keeps files small when online.
- Exporting to Vizard or Cesium stays possible later from the same arrays, but no exporter is planned.

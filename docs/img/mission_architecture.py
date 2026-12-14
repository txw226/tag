"""Generate docs/img/mission_architecture.svg.

Regenerate after changing the diagram here:

    python docs/img/mission_architecture.py > docs/img/mission_architecture.svg
"""

import sys
from html import escape

W, H = 1000, 1375
INK, TEXT, MUTED, LINE = "#1f2937", "#374151", "#6b7280", "#9ca3af"
BLUE, GREEN, ORANGE, RED, PURPLE = "#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed"

out: list[str] = []


def add(s: str) -> None:
    out.append(s)


def text(x, y, s, fill=TEXT, anchor="start", size=None, weight=None, italic=False, rotate=None, halo=False):
    attrs = f'x="{x}" y="{y}" fill="{fill}"'
    if halo and rotate is None:
        fs = size or 13
        w = len(s) * fs * 0.5 + 6
        left = {"start": x - 3, "middle": x - w / 2, "end": x - w + 3}[anchor]
        add(f'<rect x="{left:.1f}" y="{y - fs + 1}" width="{w:.1f}" height="{fs + 3}" fill="#ffffff"/>')
    elif halo:
        attrs += ' stroke="#ffffff" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
    if anchor != "start":
        attrs += f' text-anchor="{anchor}"'
    if size:
        attrs += f' font-size="{size}"'
    if weight:
        attrs += f' font-weight="{weight}"'
    if italic:
        attrs += ' font-style="italic"'
    if rotate is not None:
        attrs += f' transform="rotate({rotate} {x} {y})"'
    add(f"<text {attrs}>{escape(s)}</text>")


def lines(x, y, rows, dy=15, **kw):
    for i, r in enumerate(rows):
        text(x, y + i * dy, r, **kw)


def box(x, y, w, h, stroke=INK, fill="#ffffff", fill_opacity=None, dash=None, rx=6, width=1.5):
    attrs = f'x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"'
    if fill_opacity is not None:
        attrs += f' fill-opacity="{fill_opacity}"'
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    add(f"<rect {attrs}/>")


MARKERS = {INK: "ink", BLUE: "blue", GREEN: "green", ORANGE: "orange", MUTED: "muted", PURPLE: "purple", RED: "red"}


def arrow(points, color=INK, dash=None, width=1.5):
    d = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(points))
    attrs = f'd="{d}" fill="none" stroke="{color}" stroke-width="{width}" marker-end="url(#{MARKERS[color]})"'
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    add(f"<path {attrs}/>")


add(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'font-family="Helvetica,Arial,sans-serif" font-size="13">'
)
add("<defs>")
for color, name in MARKERS.items():
    add(
        f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
    )
add("</defs>")
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------------------------------------------------------- 1. components and the boundary
text(20, 26, "1. Who holds what, and what crosses the world / flight software boundary", INK, size=15, weight="bold")

# RL adapter (outside the mission)
box(40, 44, 920, 66, PURPLE, PURPLE, 0.06)
text(52, 63, "RL adapter: MissionEnv (rl.py, PettingZoo Parallel API; optional extra tag[rl])", PURPLE, weight="bold")
lines(
    52,
    80,
    [
        "reset() builds a Mission(decision_period=...); step(actions): every agent's act(k, action) is read, then each list is",
        "committed; then mission.step() until the next decision tick. Reward = the Scores of those steps summed per agent.",
    ],
    size=12,
)

# Mission frame
box(15, 140, 970, 590, LINE, dash="6,4", rx=10)
text(38, 158, "Mission (mission.py)", MUTED, size=12, weight="bold")

# World
box(40, 172, 330, 300, INK, "#f3f4f6")
text(52, 192, "WORLD (world.py): the only holder of truth", INK, weight="bold")
box(55, 205, 300, 78, INK)
text(65, 222, "truth: states (S, 6) ECI", INK, weight="bold", size=12)
lines(
    65,
    238,
    [
        "advance(ticks): two-body over each base tick plus",
        "that tick's white-noise kick (propagate_kicked);",
        "a burn tick through propagate_burn_step",
    ],
    size=12,
)
box(55, 293, 300, 64, GREEN)
text(65, 310, "true sensors (sensors.py)", GREEN, weight="bold", size=12)
lines(
    65,
    326,
    ["TrueSensor.measure(observer, target, rng):", "GnssSensor, RangeBearingSensor (relative)"],
    size=12,
)
box(55, 367, 300, 92, ORANGE)
text(65, 384, "pending commands, per satellite", ORANGE, weight="bold", size=12)
lines(
    65,
    400,
    [
        "set_commands replaces the whole list (ECI only,",
        "after now, one per base tick); at the burn the",
        "execution-error model turns commanded into",
        "executed (the same object without one)",
    ],
    size=12,
)
arrow([(55, 413), (47, 413), (47, 244), (53, 244)], ORANGE)
text(44, 330, "executed Δv", ORANGE, "middle", size=10, rotate=-90, halo=True)
text(162, 486, "random streams: one per name", MUTED, size=11)

# Boundary
add(f'<line x1="500" y1="166" x2="500" y2="476" stroke="{RED}" stroke-width="2" stroke-dasharray="8,5"/>')
text(500, 158, "boundary (boundary.py): only frozen values, read-only arrays", RED, "middle", size=11, halo=True)

# Flight software
box(630, 172, 345, 300, BLUE, BLUE, 0.06)
text(642, 192, "FLIGHT SOFTWARE, one per satellite: no truth", BLUE, weight="bold")
box(645, 205, 300, 92, BLUE)
text(655, 222, "OrbitTracker (navigation.py)", BLUE, weight="bold", size=12)
lines(
    655,
    238,
    [
        "one EKF on itself and the satellites it tracks,",
        "jointly; assumed sensor models; predicts split at",
        "its own commanded burns; estimate at the wake",
        "(time of validity)",
    ],
    size=12,
)
box(645, 315, 300, 50, BLUE)
text(655, 332, "guidance(inputs, estimate)", BLUE, weight="bold", size=12)
text(655, 348, "no-op (OpenLoop) / planner (PlanningFlightSoftware)", size=12)
box(645, 383, 300, 76, ORANGE)
text(655, 400, "CommandSchedule (schedule.py)", ORANGE, weight="bold", size=12)
lines(
    655,
    416,
    [
        "queue, queue_plan, cancel, replan; commands(x̂)",
        "points RIC burns to ECI with the estimate",
        "(the full pending list, every wake)",
    ],
    size=12,
)
arrow([(795, 297), (795, 313)], BLUE)
arrow([(795, 365), (795, 381)], BLUE)
# commanded burns fed back to the tracker at the next wake
arrow([(945, 421), (952, 421), (952, 251), (947, 251)], ORANGE, dash="4,3")
text(966, 340, "commanded burns, at the next wake", ORANGE, "middle", size=10, rotate=90)

# Crossing arrows
arrow([(355, 222), (643, 222)], INK)
text(500, 213, "InitialKnowledge(x̂₀, P₀), at reset", INK, "middle", size=11, halo=True)
text(500, 237, "per (owner, target): world.initial_knowledge", MUTED, "middle", size=11, halo=True)
text(500, 250, "→ fsw.reset(clock, knowledge)", MUTED, "middle", size=11, halo=True)
arrow([(355, 320), (385, 320), (385, 288), (643, 288)], GREEN)
text(510, 266, "Measurement(k, t, sensor,", GREEN, "middle", size=11, halo=True)
text(510, 279, "observer, target, z)", GREEN, "middle", size=11, halo=True)
text(510, 303, "world.measure(); buffered per observer;", MUTED, "middle", size=11, halo=True)
text(510, 316, "at its wake: step(FlightSoftwareInput(", MUTED, "middle", size=11, halo=True)
text(510, 329, "k, t, measurements since the last wake))", MUTED, "middle", size=11, halo=True)
arrow([(645, 425), (357, 425)], ORANGE)
text(500, 412, "commands: the full pending list (ECI)", ORANGE, "middle", size=11, halo=True)
text(500, 441, "FlightSoftwareOutput.commands →", MUTED, "middle", size=11, halo=True)
text(500, 454, "world.set_commands, in phase 4", MUTED, "middle", size=11, halo=True)

# RL arrows
arrow([(880, 110), (880, 170)], PURPLE)
text(874, 128, "act(k, action) → command list", PURPLE, "end", size=11)
arrow([(660, 170), (660, 112)], PURPLE)
text(654, 128, "observe(): own estimate", PURPLE, "end", size=11)
arrow([(300, 110), (300, 170)], PURPLE)
text(306, 128, "Mission.commit → world.set_commands", PURPLE, size=11)

# Referee and recorder
box(40, 530, 420, 150, INK)
text(52, 550, "REFEREE (referee.py): scores from truth", INK, weight="bold")
lines(
    52,
    568,
    [
        "reset(clock, satellites, truth at tick 0)",
        "score(RefereeInput) every scoring_period: k, t, k_from, truth",
        "snapshot (S, 6), manoeuvres and reports since k_from",
        "→ Score: rewards, terminations, truncations per satellite",
        "(the mission fills in the rest, truncates all at t_max)",
        "Nothing it sees reaches a flight software.",
    ],
    size=12,
)
box(540, 530, 420, 150, INK)
text(552, 550, "RECORDER (recorder.py): passive, on one log grid", INK, weight="bold")
lines(
    552,
    568,
    [
        "record_truth(k, world.states) on log-grid ticks",
        "record_manoeuvre(CarriedOutManoeuvre)",
        "record_output(sat, output): estimates, updates",
        'recording "full" / "thin" (truth, manoeuvres) / "off"',
        "log() → MissionLog → tag.viz.scene_from_mission_log",
    ],
    size=12,
)
# truth down to referee and recorder
arrow([(150, 472), (150, 528)], INK)
text(156, 515, "truth, executed", INK, size=11)
arrow([(355, 472), (355, 494), (570, 494), (570, 528)], INK)
text(576, 512, "truth, manoeuvres", INK, size=11)
# reports down to recorder and referee
arrow([(880, 472), (880, 528)], BLUE)
text(874, 512, "reports", BLUE, "end", size=11)
arrow([(760, 472), (760, 518), (420, 518), (420, 528)], BLUE)
text(754, 512, "reports", BLUE, "end", size=11)
# score up to the RL adapter
arrow([(40, 605), (28, 605), (28, 77), (38, 77)], INK)
text(24, 400, "Score, returned by Mission.step()", INK, "middle", size=11, rotate=-90)
lines(
    40,
    700,
    [
        "Mission: run() = step() until t_max; it keeps each observer's measurement buffer and holds the outputs until phase 4.",
        "Reports = FlightSoftwareOutput.estimates (Estimate: k, t, x, P, unabsorbed_run) and .updates (UpdateRecord: outcome, NIS).",
    ],
    size=11,
    fill=MUTED,
)

# ---------------------------------------------------------------- 2. one tick
Y2 = 760
text(
    20,
    Y2,
    "2. One step(), tick k → k+1: every flight software reads the same snapshot; nothing is written before phase 4",
    INK,
    size=15,
    weight="bold",
)
phases = [
    (
        "1. execute",
        INK,
        [
            "world.advance(ticks): burns in",
            "(tₖ, tₖ₊₁] at their exact τ,",
            "commanded → executed; truth",
            "to tₖ₊₁ with each tick's kick",
            "→ recorder.record_manoeuvre",
        ],
    ),
    (
        "2. measure",
        GREEN,
        [
            "world.measure(): sensors due",
            "at k+1, on the truth snapshot,",
            "in declared order; each",
            "Measurement buffered for its",
            "observer",
        ],
    ),
    (
        "3. flight software",
        BLUE,
        [
            "each due at k+1 (k+1 a multiple",
            "of its wake): fsw.step(input)",
            "on its buffer; reads only,",
            "outputs held back",
            "",
        ],
    ),
    (
        "4. commit, score, record",
        ORANGE,
        [
            "world.set_commands(sat,",
            "output.commands); referee.score",
            "→ Score; recorder.record_truth,",
            "record_output",
            "",
        ],
    ),
]
px, pw, gap, py, ph = 40, 205, 33, Y2 + 22, 112
for i, (title, color, rows) in enumerate(phases):
    x = px + i * (pw + gap)
    box(x, py, pw, ph, color)
    text(x + 10, py + 19, title, color, weight="bold")
    lines(x + 10, py + 37, rows, size=12)
    if i < 3:
        arrow([(x + pw, py + ph / 2), (x + pw + gap - 2, py + ph / 2)], INK)
# read / write brackets
yb = py + ph + 10
add(
    f'<path d="M{px + pw + gap},{yb} L{px + pw + gap},{yb + 6} L{px + 3 * pw + 2 * gap},{yb + 6} L{px + 3 * pw + 2 * gap},{yb}" fill="none" stroke="{BLUE}"/>'
)
text(
    (px + pw + gap + px + 3 * pw + 2 * gap) / 2,
    yb + 21,
    "READ: same snapshot for all, any order gives the same run",
    BLUE,
    "middle",
    size=11,
)
x4 = px + 3 * (pw + gap)
add(f'<path d="M{x4},{yb} L{x4},{yb + 6} L{x4 + pw},{yb + 6} L{x4 + pw},{yb}" fill="none" stroke="{ORANGE}"/>')
text(x4, yb + 21, "WRITE: effective next tick", ORANGE, size=11)
# between ticks: decision, then loop back
yd = yb + 36
box(x4, yd, pw, 54, PURPLE, PURPLE, 0.06)
lines(
    x4 + 10,
    yd + 17,
    ["between steps, on a decision tick:", "MissionEnv: act for every agent,", "then Mission.commit each"],
    size=11,
    fill=PURPLE,
)
arrow([(x4 + pw - 15, py + ph + 2), (x4 + pw - 15, yd - 2)], PURPLE, dash="4,3")
arrow([(x4, yd + 27), (px + pw / 2, yd + 27), (px + pw / 2, py + ph + 4)], MUTED, dash="4,3")
lines(
    px + pw / 2 + 8,
    yd + 5,
    [
        "next step(). With skip_idle it jumps to the next event tick; phase 1 steps",
        "the idle ticks between, each with its own kick (same result, bit for bit).",
    ],
    size=11,
    fill=MUTED,
)

# ---------------------------------------------------------------- 3. rate groups
Y3 = 1010
text(
    20,
    Y3,
    "3. Rate groups on one base tick (example: Δ = 1 s; every period a whole multiple of Δ, held as a tick count)",
    INK,
    size=15,
    weight="bold",
)
x0, dx, n = 250, 34.5, 20
rows3 = [
    ("base tick Δ = 1 s", INK, list(range(n + 1)), "tick"),
    ("sensor A, every 3 s", GREEN, list(range(3, n + 1, 3)), "dot"),
    ("sensor B, every 5 s", GREEN, list(range(5, n + 1, 5)), "dot"),
    ("flight software wake, 10 s", BLUE, [10, 20], "square"),
    ("RL decision, 20 s", PURPLE, [0, 20], "diamond"),
    ("log grid, 10 s (gcd of wakes)", MUTED, [0, 10, 20], "bar"),
    ("commanded burn, t = 12.4 s", ORANGE, [13], "burn"),
    ("step() lands on (skip_idle)", INK, [3, 5, 6, 9, 10, 12, 13, 15, 18, 20], "ring"),
]
ry0, rdy = Y3 + 38, 30
# grid lines
for k in range(n + 1):
    x = x0 + k * dx
    add(f'<line x1="{x}" y1="{ry0 - 12}" x2="{x}" y2="{ry0 + (len(rows3) - 1) * rdy + 10}" stroke="#e5e7eb"/>')
for j, (label, color, ks, kind) in enumerate(rows3):
    y = ry0 + j * rdy
    text(40, y + 4, label, color, size=12)
    add(f'<line x1="{x0}" y1="{y}" x2="{x0 + n * dx}" y2="{y}" stroke="{LINE}"/>')
    for k in ks:
        x = x0 + k * dx
        if kind == "tick":
            add(f'<line x1="{x}" y1="{y - 5}" x2="{x}" y2="{y + 5}" stroke="{INK}" stroke-width="1.5"/>')
        elif kind == "dot":
            add(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        elif kind == "square":
            add(f'<rect x="{x - 6}" y="{y - 6}" width="12" height="12" fill="{color}"/>')
        elif kind == "diamond":
            add(f'<path d="M{x},{y - 7} L{x + 7},{y} L{x},{y + 7} L{x - 7},{y} z" fill="{color}"/>')
        elif kind == "bar":
            add(f'<rect x="{x - 2}" y="{y - 8}" width="4" height="16" fill="{color}"/>')
        elif kind == "ring":
            add(f'<circle cx="{x}" cy="{y}" r="6" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    if kind == "burn":
        xb = x0 + 12.4 * dx
        add(f'<line x1="{xb}" y1="{y - 9}" x2="{xb}" y2="{y + 9}" stroke="{ORANGE}" stroke-width="3"/>')
        add(f'<path d="M{x0 + 12 * dx},{y + 12} L{x0 + 13 * dx},{y + 12}" stroke="{ORANGE}" stroke-width="1.5"/>')
        text(x0 + 13 * dx + 8, y + 4, "step (t₁₂, t₁₃]: k = 13, τ = 0.4 s (Clock.tick_of)", ORANGE, size=11, halo=True)
# tick numbers
yt = ry0 + (len(rows3) - 1) * rdy + 26
for k in range(0, n + 1, 1):
    text(x0 + k * dx, yt, str(k), MUTED, "middle", size=11)
text(x0 - 10, yt, "k", MUTED, "end", size=11)
# buffer bracket for wake 10
yw = ry0 + 3 * rdy
text(x0 + 0.4 * dx, yw + 4, "buffer (t₀, t₁₀]: the samples at 3, 5, 6, 9, 10 →", BLUE, size=11, halo=True)
lines(
    40,
    yt + 26,
    [
        "At a wake the tracker predicts to each sample over its own interval (Clock.interval), updates, then predicts to the wake:",
        "the estimate's time of validity, which is on the log grid. Flight software never wakes at tick 0 (reset hands it the initial",
        "knowledge there). Sensors due on one tick are taken in declared order. Mission._event_ticks (wakes, log, decision, scoring)",
        "plus World.next_event_tick (samples, burns) give the ticks step() lands on; the referee scores its scoring ticks, k − k_from each.",
    ],
    size=12,
)

add("</svg>")
sys.stdout.write("\n".join(out) + "\n")

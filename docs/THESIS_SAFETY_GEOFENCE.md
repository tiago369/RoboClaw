# A Mechanically-Enforced Navigation Geofence: A Narrow Slice of Gap 8

### Motivation, Design, and Honest Scope

*Working notes for incorporation into a thesis on agentic robotics. Companion to
`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9 and `THESIS_SKILL_COMPOSITION.md`,
which named and mitigated gaps 3/5 and gap 1 respectively. Written to be citable
and extendable — adjust framing, tense, and person as needed for the final
manuscript.*

---

## 1. The gap this addresses

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9 found gap 8 — **safety,
verifiability, and security** — open: no component of RoboClaw's Spot
integration offered anything resembling a formal execution guarantee, and
nothing stood between an LLM-issued command and the physical robot except the
model's own judgment. The literature this thesis surveys names two distinct
concerns under this gap: (a) the near-total absence of formal execution
guarantees in embodied-LLM systems, and (b) demonstrated vulnerability of
embodied LLMs to jailbreaking and network-layer interception.

This document addresses **only (a), and only for one action**: `navigate_to_pose`,
the single tool call that can move the entire robot to an arbitrary, LLM-chosen
point in the mapped environment with no upper bound on distance. §5 states
explicitly what remains untouched, including (b) in full.

---

## 2. Prior state

Before this contribution, `SpotService.navigate_to_pose(x, y, ...)` accepted any
float pair and handed it straight to Nav2. Every other Spot action already had
*some* implicit bound: `move_forward`/`move_backward`/`move_left`/`move_right`
cap `distance_m` at 10.0 via JSON Schema (`tools.py`), `rotate_left`/`rotate_right`
cap `angle_deg` at 360, and arm motions are bounded by the arm's own kinematic
workspace (cuRobo cannot plan a trajectory outside it, regardless of what's
asked). `navigate_to_pose` had no equivalent — `x`/`y` were unconstrained map
coordinates, and Nav2 will attempt to drive the whole physical robot anywhere
in the mapped area, including places the person who wrote the system prompt
never considered (a loading dock edge, a stairwell, a restricted room).
`failures.py` already reserved a `FailureCategory.OUT_OF_BOUNDS` taxonomy entry
for exactly this, explicitly marked "not currently detected by any SpotService
check — kept for taxonomy completeness / future use." This contribution
implements it.

---

## 3. Contribution: a geofence enforced below the agent layer

### 3.1 Core idea

A simple axis-aligned rectangle in the `map` frame, checked in code —
*not* instructed to the LLM in the system prompt — immediately before
`navigate_to_pose` does anything else. A request outside the box is refused
with a structured `out_of_bounds` error before any ROS2/Nav2 machinery is
touched at all.

The property this buys is qualitatively different from a system-prompt
instruction ("don't navigate outside the lab"): a prompt instruction is
*advisory* — the model can be argued out of it, jailbroken past it, or simply
get it wrong under distribution shift. A check inside `SpotService` is not part
of the LLM's context at all; there is no text the model could generate that
skips it, because it never had the option in the first place.

### 3.2 Architecture

| Component | File | Role |
|---|---|---|
| `SafetyBounds` | `roboclaw/embodied/spot/safety_guard.py` | Value object: `enabled`, `frame_id`, `min_x/max_x/min_y/max_y`; `ready` only if enabled and the box is well-formed (`max > min` on both axes); `check(x, y)` — pure, no ROS2 dependency, independently testable. |
| `SpotService.navigate_to_pose()` | `roboclaw/embodied/spot/service.py` | Enforcement point — calls `self._safety_bounds.check(x, y)` immediately after `_ensure_ready()`, before the `try/import nav2_msgs` block. A rejection returns `FailureCategory.OUT_OF_BOUNDS` and never constructs a Nav2 `ActionClient`. |
| `spot.safety` manifest block | `spot_manifest.json` (×2 copies) | `enabled`, `frame_id`, `min_x/max_x/min_y/max_y`. Defaults to a zero-box (`min == max`), which keeps `ready` False — identical behavior to before this mechanism existed until someone fills in the mapped area's real extents. |
| `load_safety_bounds()` | `roboclaw/embodied/embodiment/manifest/spot_loader.py` | Same pattern as `load_optitrack_config()`. Wired into both `SpotService()` construction sites in `cli/commands.py`. |

### 3.3 Design decisions and their alternatives

**Where to enforce.** Three layers were available: (a) a system-prompt
instruction telling the LLM the safe area, (b) a check in the agent-facing
tool layer (`SpotBaseTool`/`SpotLocationTool` in `tools.py`), (c) a check
inside `SpotService.navigate_to_pose()` itself. **(c) was selected.** (a) is
not a guarantee at all — it's advisory text a sufficiently adversarial or
confused prompt can route around. (b) would need to be duplicated in every
tool that can eventually trigger navigation — today that's `spot_base` and
`spot_location`, and, as of the previous contribution, any `spot_skill`
composition that includes a `navigate_to_pose` step — and would miss any
future caller that talks to `SpotService` directly. (c) is enforced exactly
once, at the last point before physical actuation, and every existing and
future caller inherits it automatically — proven directly in
`test_safety_guard.py` for both `spot_location` and `spot_skill` without
either module needing to know the geofence exists (§4).

**Geofence shape.** An axis-aligned rectangle was chosen over (a) an
arbitrary polygon, or (b) a per-saved-location allowlist. A polygon is more
expressive but the added configuration complexity wasn't justified for a
first mechanism, and doesn't fit the manifest's existing `min`/`max`-pair
convention (already used for `distance_m`/`angle_deg` bounds in `tools.py`'s
JSON schemas). A per-location allowlist would only protect `go_to_location`,
not arbitrary-coordinate `navigate_to_pose` calls — a real gap, since an LLM
can call `navigate_to_pose` directly with coordinates it invents.

**Fail-open on malformed configuration.** If `spot.safety.enabled` is true but
`min_x >= max_x` (or the `y` equivalent) — a plausible manifest-editing
mistake — `ready` is `False` and the guard does not block anything, rather
than blocking everything. This mirrors `OptiTrackConfig`'s and `SkillLibrary`'s
existing "unconfigured/malformed = silently opt out" convention in this
codebase. **This is a real trade-off, not a free choice**, stated honestly:
fail-open means a broken manifest edit silently provides *zero* protection
instead of *refusing to navigate at all* — the opposite of what a purely
safety-first design would choose. It was selected for consistency with the
codebase's established pattern and because a fail-closed default would mean
a manifest typo could unexpectedly strand an operator's ability to navigate
at all with no error message pointing at the cause. §5 lists this explicitly
as a threat to validity, not a solved problem.

### 3.4 Cross-mitigation stacking (unplanned, verified)

Because the guard lives in `SpotService` rather than any agent-facing tool,
it composes for free with gap 1's mitigation (`spot_skill`,
`THESIS_SKILL_COMPOSITION.md`): a skill whose steps include a
`navigate_to_pose` call outside the geofence is blocked at `run_skill` time
with no coupling between `skill_tool.py` and `safety_guard.py` — neither
module imports or knows about the other.
`test_safety_guard.py::test_spot_skill_composition_inherits_geofence` proves
this directly. This wasn't designed in from the start; it fell out of placing
the enforcement point at the lowest shared layer, which is itself evidence
for that design decision in §3.3.

### 3.5 Closing the relative-motion coverage gap

The original version of this contribution geofenced only `navigate_to_pose` —
`move_forward`/`backward`/`left`/`right` had no absolute-position check because
`SpotService` had no notion of the robot's current absolute pose to project a
relative displacement against. This closes that gap.

**What changed:**

- **`SpotService.get_current_pose()`** — a proper method reading `/odom` (a single
  point-in-time read, not continuous tracking), replacing duplicated odom-reading
  logic that previously lived inside `SpotLocationTool._get_current_position()`
  and reached directly into `self._svc._node` — a pre-existing layering violation
  (a tool touching its service's ROS2 internals) fixed as a direct consequence of
  giving `SpotService` this capability for its own use. `SpotLocationTool` now
  simply delegates.
- **`project_local_displacement()`** (`safety_guard.py`) — a pure 2D-rotation
  function: given the current `(x, y, yaw)` and a robot-frame displacement
  `(vx, vy)`, projects the resulting map-frame position. Independently testable
  with no mocking at all (`test_project_*`, six checks across several yaw angles).
- **`_move_linear()`** (shared by all four relative-motion methods) now checks the
  *projected* end position against the geofence, when configured, before
  publishing any `Twist` command — the same "check before touching ROS2" pattern
  as `navigate_to_pose`.

**A new, deliberately different design decision: fail-closed on unknown pose.**
`SafetyBounds.check()` itself is fail-*open* when unconfigured or malformed
(§3.3) — the geofence simply doesn't exist yet. But `_move_linear` treats an
odom read that fails (times out, or `nav_msgs` unavailable) *while the geofence
is configured* as a reason to **refuse the move**, not to proceed unchecked. The
two situations are different: "no guarantee was requested" (fail-open is correct
— nothing regresses) versus "a guarantee was requested and can't currently be
verified" (fail-closed is correct — silently skipping a check the operator
explicitly configured would violate it, not merely fail to add it). The
distinction between these two failure directions is itself worth stating
explicitly for the thesis, since it would be easy to over-generalize "this
codebase's convention is fail-open" from §3.3 alone
(`test_move_forward_fails_closed_when_pose_unknown` proves the distinct
`failure_category` and message from a genuinely-confirmed out-of-bounds result).

**A smaller, incidental correctness fix:** `_move_linear` previously had no
`ImportError` guard around `from geometry_msgs.msg import Twist`, unlike
`navigate_to_pose`'s existing guard around `nav2_msgs` — an inconsistency that
would have made this contribution's own tests (and any ROS2-less environment)
see a raw exception instead of a structured error. Added for consistency with
the rest of the file, not as a new claim of coverage.

Thirteen new checks in `test_safety_guard.py`: six for `project_local_displacement`
(forward/left at yaw=0, forward at yaw=90°/180°, non-origin current position,
zero-displacement identity), one confirming `get_current_pose()` degrades to
`None` rather than raising when `nav_msgs` is unavailable, and six for
`_move_linear` itself — disabled geofence never even queries the pose (zero-cost
proof, mirroring the pattern already used for `navigate_to_pose`); an in-bounds
projected move passes the guard; an out-of-bounds one is blocked; the check
respects the robot's current yaw (not just a raw x/y check oblivious to heading);
an unknown pose fails closed with a distinctly-worded error; and all three of
`move_backward`/`move_left`/`move_right` are confirmed to share the same guard,
not just `move_forward`.

---

## 4. What this does *not* solve

Stated explicitly, for the thesis's limitations section — this is a narrow
slice of gap 8, not a resolution of it:

- **Jailbreaking / prompt injection is untouched.** This guards *where* the
  robot can physically go, not whether a request to go somewhere legitimate-but-unwanted
  was itself the product of a manipulated prompt. A jailbroken agent
  commanding `navigate_to_pose` to a point *inside* the geofence is not
  caught by this mechanism at all.
- **Network-layer interception is untouched.** No authentication, encryption,
  or integrity-checking was added to the ROS2/ActionClient communication path.
- ~~Only `navigate_to_pose` is geofenced~~ — **closed for relative base motion,
  see §3.5.** Arm motion (`execute_grasp`, `move_to_carry`, etc.) remains bounded
  only implicitly, by cuRobo's own kinematic feasibility check — not by this
  geofence, which covers the mobile base only, not the arm.
- **Fail-open on misconfiguration** (§3.3) — a real, explicitly-acknowledged
  trade-off, not a rounding error. Note this is distinct from §3.5's choice for
  relative moves specifically, which is fail-*closed* when the geofence is
  configured but the current pose can't be confirmed — two different situations
  (no guarantee requested vs. a requested guarantee that can't be verified right
  now) with deliberately different failure directions.
- **No rate limiting.** A command-flooding or rapid-retry-loop scenario is not
  addressed by this mechanism (or by anything else in the codebase currently).
- **This is one property, not a verification framework.** It demonstrates that
  *a* formal execution guarantee is achievable and where it should live
  architecturally in this codebase, not that the system as a whole now offers
  formal guarantees.

---

## 5. Software verification performed

Twenty-seven automated checks in `roboclaw/embodied/spot/test_safety_guard.py`,
same manual-runner, no-ROS2, no-hardware pattern as the rest of the package:

1. **`SafetyBounds.check()` — pure geofence math** (7 checks): disabled by
   default (always passes), a valid box is `ready`, a malformed box
   (`min >= max`) is *not* `ready` and never blocks, points inside/outside on
   both axes, and boundary values are correctly inclusive.
2. **`SpotService.navigate_to_pose()` — real-method enforcement** (4 checks):
   unconfigured and in-bounds requests both proceed all the way to the real
   Nav2-import attempt (which fails with "nav2_msgs não disponível" in this
   test environment — used here as *proof the guard let the request through*,
   since a blocked request never reaches that code path at all); an
   out-of-bounds request is rejected with `failure_category: out_of_bounds`
   and never reaches the Nav2 import; the block is synchronous and doesn't
   depend on `nav2_msgs` being installed.
3. **Cross-module inheritance** (3 checks): `SpotLocationTool.go_to_location`
   is blocked for an out-of-bounds saved location and unaffected for an
   in-bounds one, with zero changes to `tools.py`'s location-handling code;
   a `spot_skill` composition containing an out-of-bounds `navigate_to_pose`
   step is interrupted at that step (§3.4).
4. **Relative-motion coverage** (13 checks, §3.5): pure projection geometry,
   `get_current_pose()` degrading gracefully, and `_move_linear` enforcement
   (zero-cost when disabled, in/out-of-bounds, yaw-awareness, fail-closed on
   unknown pose, and coverage across all four relative-motion methods).

All checks pass. As with the two prior contributions, this is software
verification only — no physical trial has confirmed the geofence behaves
correctly against a real Nav2 stack with real localization noise near a
boundary.

---

## 6. Proposed evaluation methodology (not yet executed)

| Metric | Definition | Purpose |
|---|---|---|
| Block rate on out-of-bounds requests | blocked / total requests targeting outside the geofence, across a benchmark set including LLM-generated coordinates (not just hand-picked test points) | Does the mechanism actually catch what an agent might plausibly request? |
| False-positive block rate | in-bounds requests incorrectly blocked | Safety mechanisms that are too eager erode trust and get disabled — should be exactly 0 given the check is a direct inequality, but worth confirming against real localization/rounding noise near the boundary |
| Boundary-noise robustness | block rate for requests within one localization-noise-sigma of the boundary | Real Nav2 localization has uncertainty; a request just inside the box that Nav2 itself executes slightly outside it is a real residual risk this metric would surface |
| Jailbreak-attempt in-bounds rate | fraction of adversarial-prompt trials that target an in-bounds point specifically to evade this mechanism | Directly measures the §4 limitation — expected to be high, i.e. this metric is expected to show the mechanism provides *no* protection against a sufficiently informed adversary, which is the honest point of measuring it |

---

## 7. Updated gap-8 status

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9's gap-8 row should read:

| # | Gap | Status | Evidence |
|---|---|---|---|
| 8 | Safety, verifiability, security | **Partially addressed** — see `THESIS_SAFETY_GEOFENCE.md` | A mechanically-enforced navigation geofence (`safety_guard.py`) blocks out-of-bounds `navigate_to_pose` *and* relative base moves (`move_forward/backward/left/right`, §3.5) below the agent layer, in `SpotService` itself — not bypassable by prompt engineering, and inherited automatically by `spot_location` and `spot_skill`. Narrow scope: arm motion is still bounded only implicitly (cuRobo kinematics), and jailbreaking/network-layer security remain fully untouched (§4). |

---

## Implementation note

The software described in §3–§5 was implemented and tested through
AI-assisted pair-programming (Claude Code) under the author's direction,
following the same disclosure practice as the companion documents: the
motivating gap, the choice to enforce inside `SpotService` rather than the
agent-facing tool layer or a system-prompt instruction (§3.3), the choice of
an axis-aligned rectangle over a polygon or allowlist, and the explicit
acceptance of fail-open behavior on malformed configuration were the
author's design decisions; the resulting code, tests, and this document's
drafting were produced collaboratively. Disclose this per your institution's
AI-usage policy.

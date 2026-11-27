# Staleness-Aware Location Memory: A Gap-4 Mitigation

### Motivation, Design, and Honest Scope

*Working notes for incorporation into a thesis on agentic robotics. Companion to
`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9, `THESIS_SKILL_COMPOSITION.md`, and
`THESIS_SAFETY_GEOFENCE.md`, which named and mitigated gaps 3/5, gap 1, and gap 8
respectively. Written to be citable and extendable — adjust framing, tense, and
person as needed for the final manuscript.*

---

## 1. The gap this addresses

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9 found gap 4 — **static-environment
and static-map assumptions** — fully open: `location_memory.py` stored fixed
`(x, y, yaw)` named poses with no staleness detection or re-verification
mechanism, and nothing in the codebase tracked whether a saved location still
reflected reality. The literature this thesis surveys names this as undermining
"most 3D-scene-graph and landmark-based navigation methods once objects move or
scenes change." RoboClaw's named-location memory is exactly this kind of
landmark-based system: `spot_location(save_location)` freezes a claim about the
world ("the kitchen table is at (3.2, 1.5)") that the agent then trusts
indefinitely on every subsequent `go_to_location`.

---

## 2. Prior state

A saved location had exactly one timestamp, `saved_at`, used only for sort order
in `list_locations` — never consulted for anything about validity. Once saved, a
location was trusted forever: `go_to_location` navigated there and reported
success purely from the Nav2 goal's own success, with no signal to the agent
that the destination's *meaning* (what's actually there, what the room looks
like) might have drifted from what was true when it was saved — days, weeks, or
months earlier for a long-running deployment.

---

## 3. Contribution: an explicit freshness clock, not a blocked door

### 3.1 Core idea

Every saved location gains a second timestamp, `last_verified_at`, distinct from
`saved_at`. `go_to_location` doesn't block on staleness — it **navigates and
then mechanically appends a warning** when the location hasn't been reconfirmed
within a configured window, explicitly directing the agent to
`spot_perception(verify_scene)` before trusting what it expects to find, and to
call the new `confirm_location` action afterward to reset the clock. `list_locations`
surfaces the same signal up front, before the agent even commits to navigating.

This mirrors the enforcement-layer reasoning from `THESIS_SAFETY_GEOFENCE.md`
(mechanical signal in the tool's return value, not just an LLM's own memory of
"this might be old") while deliberately choosing *not* to block — argued
explicitly in §3.3, since blocking here would be the wrong response to the
actual risk.

### 3.2 Architecture

| Component | File | Role |
|---|---|---|
| `StalenessPolicy` | `roboclaw/embodied/spot/location_staleness.py` | `enabled`, `max_age_hours`; `ready` only if enabled and the threshold is positive; `is_stale(last_verified_at)` — pure, no I/O, independently testable. |
| `LocationMemory.save()` / `.mark_verified()` | `roboclaw/embodied/spot/location_memory.py` | `save()` now stamps `last_verified_at` equal to `saved_at` (a fresh save is, by definition, current); re-saving the same name also resets it, since reaffirming a position is itself a form of confirmation. `mark_verified(name)` resets the clock without touching position/description — the explicit reconfirmation primitive. |
| `SpotLocationTool` | `roboclaw/embodied/spot/tools.py` | `go_to_location` appends a staleness warning (pointing at `verify_scene` + `confirm_location`) when stale; `list_locations` tags stale entries `[desatualizado]`; new `confirm_location` action wraps `mark_verified()`. |
| `spot.location_staleness` manifest block | `spot_manifest.json` (×2 copies) | `enabled`, `max_age_hours` (default 24h). Disabled by default — zero behavioral change until configured, same convention as every prior contribution's manifest block. |
| `load_staleness_policy()` | `roboclaw/embodied/embodiment/manifest/spot_loader.py` | Same pattern as `load_optitrack_config()`/`load_safety_bounds()`. Wired into both `create_spot_tools()` call sites in `agent/loop.py` (not `cli/commands.py` — this is a `LocationMemory`/tool-layer concern, orthogonal to `SpotService`, unlike the OptiTrack and geofence configs). |

### 3.3 Design decisions and their alternatives

**Block, warn, or auto-expire.** Three responses to a stale location were
weighed: (a) refuse to navigate to a location past its freshness window (mirroring
the geofence's hard-block pattern), (b) navigate but surface a mechanical
warning requiring the agent to re-verify, (c) silently delete locations once
stale. **(b) was selected.** (a) is actively counterproductive here: a stale
location is often *exactly* where the robot needs to go in order to re-verify
it — refusing to navigate would make the location impossible to ever refresh
without a manual manifest edit or a raw-coordinate `save_location` call,
defeating the memory's purpose. (c) discards potentially-still-valid
information (a location doesn't necessarily become wrong just because it's
old) and destroys the ability to reason about *why* it's untrusted — a stale-but-
present entry is strictly more useful to the agent than a silently vanished one.
This is a different trade-off than the geofence's, and deliberately so: a
geofence protects against unbounded physical motion (where blocking is the
correct response to the risk), while staleness is an epistemic property about
*trust in remembered information* (where the correct response is verification,
not refusal).

**Where to enforce.** Following `THESIS_SAFETY_GEOFENCE.md` §3.3's reasoning,
the mechanism lives in `SpotLocationTool` (the one caller of `LocationMemory`
that also has access to a human-readable response channel) rather than inside
`LocationMemory` itself. `LocationMemory` stays a pure store — it doesn't know
what a "warning" is or that an LLM will read its output — matching the
established split (data object vs. policy object) already used by
`OptiTrackConfig`/`GraspCoMotionVerifier` and `SafetyBounds`/`SpotService`.

**Two timestamps, not one.** `saved_at` (creation time) and `last_verified_at`
(freshness clock) are kept distinct rather than overloading `saved_at` for
both purposes, because a location's *age* and its *trustworthiness* are
different questions — a location saved a year ago but re-confirmed five
minutes ago should read as fresh, and `list_locations`'s existing sort-by-
`saved_at` behavior (unrelated to staleness) shouldn't change meaning underfoot.

### 3.4 Cross-mitigation interaction

Because the warning is appended to `go_to_location`'s own return string rather
than gating execution, it composes the same way the prior two contributions
did: a `spot_skill` composition containing a `go_to_location` step still
receives the warning text in its per-step log (`skill_tool.py`'s `_run_skill`
appends each step's raw return value), without `skill_tool.py` needing to know
staleness exists — the same "lowest shared layer" pattern as
`THESIS_SAFETY_GEOFENCE.md` §3.4, though weaker here: since a stale location
doesn't fail the step, `run_skill` won't interrupt on it (correctly — this is
advisory, not a hard failure), so a skill silently swallowing the mid-log
warning without the top-level agent reading it is a real, more modest, version
of the same risk named in the safety-geofence doc's own limitations.

---

## 4. What this does *not* solve

- ~~No automatic scene-change detection.~~ — **closed, see §4.1.**
- **No enforcement that the agent actually acts on the warning.** The warning
  is text in a tool's return value; nothing prevents the agent from reading it
  and proceeding to trust the location anyway. Unlike the safety geofence
  (§3 of that document, a hard block), this is advisory by design (§3.3) — which
  means, honestly, it inherits exactly the "advisory instructions can be
  ignored" weakness that motivated the geofence being a *code*-level guarantee
  rather than a prompt instruction in the first place. The difference is that
  here, blocking is the wrong response to the risk (§3.3), so this document
  accepts a weaker guarantee deliberately rather than by oversight.
- **Only named locations in `LocationMemory` are covered.** Raw-coordinate
  `navigate_to_pose`/`spot_skill` calls that never went through
  `save_location`/`save_current_as` have no staleness concept to check against.
- **No confidence gradation.** A location is binary fresh/stale; no partial-trust
  signal (e.g., "70% likely still valid") is computed, which a more
  sophisticated treatment (e.g., decaying confidence, or Bayesian update from
  repeated confirmations/disconfirmations) could offer.

### 4.1 Closing the scene-change-detection gap

The time-based clock is a proxy, not a measurement — a location confirmed five
minutes before the room was rearranged still reads as fresh by the clock alone.
This closes that specific gap with a real visual signal: a **reference photo**,
captured at `save_current_as`/`confirm_location` time via the camera already used
by `spot_perception(verify_scene)`, and a new `spot_location(check_scene)` action
that captures a fresh frame and returns **both images** to the LLM for a direct
visual before/after judgment — not a hand-rolled pixel-diff or embedding-similarity
heuristic.

**Design decisions:**

- **LLM-judged comparison, not a CV pipeline.** Consistent with every other visual
  check in this codebase (`verify_scene`'s task-outcome judgment,
  `GraspCoMotionVerifier`'s physical rather than visual signal for the *other* gap),
  scene-change judgment is handed to the model that's already reasoning about the
  task, rather than introducing a new dependency (embedding model, SSIM, histogram
  diff) whose own failure modes (lighting sensitivity, viewpoint sensitivity) would
  need separate characterization. The trade-off: this is only as reliable as the
  LLM's own visual judgment, same caveat `verify_scene` already carries.
- **Best-effort capture, never blocking.** `save_current_as`/`confirm_location`
  attempt to grab a frame but succeed either way — a location without a camera
  frame available at save time still saves; `confirm_location` without one still
  resets the freshness clock, just without an updated photo
  (`test_save_current_as_no_image_when_camera_unavailable`,
  `test_confirm_location_keeps_old_image_when_camera_unavailable`). Matches this
  document's own §3.3 principle: verification failure shouldn't block the primary
  operation when blocking isn't actually the correct response to the risk.
- **A fresh `save()` always clears the old photo; `mark_verified()` keeps it if no
  new one is captured.** A full re-save means the *position* itself may have
  changed, so an old photo of a possibly-different place is misleading and is
  dropped rather than carried over; a `mark_verified()` re-confirmation doesn't
  change position, so an old-but-still-relevant photo is worth keeping over having
  none at all if the camera isn't available at that exact moment.
- **Lives on `spot_location`, not `spot_perception`.** `check_scene` needs both
  `LocationMemory` (for the stored reference) and `SpotService.get_camera_jpeg_b64()`
  (for the current frame) — `SpotLocationTool` already holds both, while giving
  `SpotPerceptionTool` a `LocationMemory` reference would be new, unwanted
  cross-tool coupling for a capability that's really about *locations*, not
  *perception* in the abstract.

Six new checks in `test_location_staleness.py`: a reference image is captured on
`save_current_as` when the camera is available, and absent (not an error) when it
isn't; `confirm_location` updates the image when available and preserves the old
one when not; `check_scene` returns both images as multimodal content when a
reference exists; and it fails clearly (not silently, not by crashing) when there's
no reference yet or the current camera is unavailable.

---

## 5. Software verification performed

Twenty-five automated checks in `roboclaw/embodied/spot/test_location_staleness.py`,
same manual-runner, no-ROS2, no-hardware pattern as the rest of the package:

1. **`StalenessPolicy.is_stale()` — pure age math** (5 checks): disabled by
   default (never stale, even for an epoch-0 timestamp), a positive threshold
   is `ready`, a zero threshold is not `ready` and never blocks, recent
   verification is not stale, verification older than the threshold is stale.
2. **`LocationMemory`** (4 checks): `save()` stamps `last_verified_at` equal to
   `saved_at`; `mark_verified()` resets the clock without touching position;
   `mark_verified()` on an unknown name returns `False`; re-saving an existing
   name also resets the clock.
3. **`SpotLocationTool`** (8 checks): no warning when the policy is disabled
   (even for a very old location); a warning appears for a stale location and
   names both `verify_scene` and `confirm_location`; no warning for a fresh
   location; `confirm_location` clears a future warning; an unknown name is
   reported clearly; `list_locations` tags only the stale entry; the new
   action appears in the JSON Schema.
4. **Reference-image capture and `check_scene`** (6 checks, §4.1): a reference
   image is captured on `save_current_as` when the camera is available and absent
   (not an error) when it isn't; `confirm_location` updates the image when
   available and preserves the old one when not; `check_scene` returns both
   images as multimodal content for the LLM when a reference exists; it fails
   clearly for an unknown location, a location with no reference yet, and an
   unavailable current camera.
5. **Factory wiring** (1 check): `staleness_policy` passed to `create_spot_tools()`
   reaches `spot_location` correctly.

All checks pass. As with the three prior contributions, this is software
verification only — no field deployment has confirmed the chosen default
(`max_age_hours: 24.0`) is a sensible threshold for any particular real
environment's actual rate of change.

---

## 6. Proposed evaluation methodology (not yet executed)

| Metric | Definition | Purpose |
|---|---|---|
| True staleness rate | fraction of warned locations where the scene actually changed, per blinded human/reference-image judgment | Is the time-based proxy actually correlated with real staleness? |
| Missed staleness rate | fraction of *un*warned (fresh-by-clock) locations where the scene had, in fact, changed | The proxy's false-negative rate — a location can go stale from a single event long before the clock expires |
| Warning-heeded rate | fraction of stale-location visits where the agent actually called `verify_scene` before acting, vs. proceeding anyway | Directly measures §4's "advisory, not enforced" limitation in practice |
| Threshold sensitivity | true/missed staleness rate swept across `max_age_hours` values | Justifies (or revises) the chosen default rather than treating 24h as authoritative |

---

## 7. Updated gap-4 status

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9's gap-4 row should read:

| # | Gap | Status | Evidence |
|---|---|---|---|
| 4 | Static-environment / static-map assumptions | **Partially addressed** — see `THESIS_LOCATION_STALENESS.md` | `StalenessPolicy` (`location_staleness.py`) tracks a `last_verified_at` clock per saved location, distinct from `saved_at`. `go_to_location` mechanically warns when a location hasn't been reconfirmed within a configured window and `list_locations` tags stale entries. `check_scene` (§4.1) adds a real visual signal — a stored reference photo compared against the current camera frame, LLM-judged — rather than the time-based proxy alone. Deliberately advisory, not enforced (§3.3/§4) — nothing prevents the agent from ignoring either signal. |

---

## Implementation note

The software described in §3–§5 was implemented and tested through
AI-assisted pair-programming (Claude Code) under the author's direction,
following the same disclosure practice as the companion documents: the
motivating gap, the choice to warn rather than block (§3.3, and why that
differs from the safety geofence's hard-block choice), the choice to keep
`LocationMemory` a pure store with the warning logic in the tool layer, and
the choice of two distinct timestamps were the author's design decisions;
the resulting code, tests, and this document's drafting were produced
collaboratively. Disclose this per your institution's AI-usage policy.

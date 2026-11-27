# Bounded Skill Composition: Closing (Part of) the Closed-Skill-Set Gap

### Motivation, Design, and Honest Scope

*Working notes for incorporation into a thesis on agentic robotics. Companion to
`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9, which first named this gap. Written to
be citable and extendable — adjust framing, tense, and person as needed for the
final manuscript.*

---

## 1. The gap this addresses

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9 audited RoboClaw's Spot contributions
against nine recurring open problems drawn from the surveyed literature (RQ1) and
found gap 1 — **generalization / closed-vocabulary, closed-skill-set limits** —
explicitly open: RoboClaw's `spot_arm` pipeline used open-vocabulary *object*
segmentation (Gemini+depth), but the agent's *skill* vocabulary was fixed at four
hand-coded tool groups (`spot_base`, `spot_arm`, `spot_perception`, `spot_location`),
enumerated in Python source. A request the agent could not decompose into that fixed
set — even one trivially expressible as a sequence of actions it already knows how
to perform individually — had no path to success short of a code change.

This document describes a bounded mitigation: **`spot_skill`**, a fifth tool that
lets the agent define new, named, reusable skills at runtime by composing
already-existing primitive actions, without a code change — while deliberately
*not* adopting full code generation, for reasons argued in §4.

---

## 2. RoboClaw's Spot tool surface prior to this contribution

Four tool groups, each with a fixed `enum` of actions (`roboclaw/embodied/spot/tools.py`):

| Tool | Actions |
|---|---|
| `spot_base` | `move_forward/backward/left/right`, `rotate_left/right`, `navigate_to_pose` |
| `spot_arm` | `segment_object`, `generate_grasps`, `plan_trajectory`, `execute_grasp`, `full_grasp_pipeline`, `move_to_home/observe/carry`, `open/close_gripper` |
| `spot_perception` | `camera_status`, `verify_scene` |
| `spot_location` | `save_location`, `go_to_location`, `list_locations`, `save_current_as`, `delete_location` |

These primitives are already fairly fine-grained — the agent can already chain them
freely within a single conversation turn (e.g. move forward, then open the gripper,
then verify the scene). What was missing was **persistence and naming**: any useful
composition the agent worked out had to be re-derived from scratch, in full, on
every request, and could never be handed a name the user could invoke directly
("do the shelf-restock routine") without the agent re-deriving the whole sequence
from natural language each time.

---

## 3. Contribution: `spot_skill` — composition, not code generation

### 3.1 Core idea

A **skill** is an ordered sequence of steps, each `{tool, action, kwargs}`, drawn
*only* from actions the four existing tools already expose. `spot_skill` adds four
meta-actions:

```
define_skill(name, steps, description)  → validates each step against the
                                            target tool's already-existing action
                                            enum, then persists the sequence
run_skill(name)                          → dispatches each step through the
                                            SAME tool instances the agent already
                                            uses directly; stops at first failure
list_skills()                            → names + step summaries
delete_skill(name)                       → removes a skill
```

Once defined, a skill is callable by name — the agent (or, transitively, the user)
can build up a growing, task-specific vocabulary ("pre-grasp approach", "return and
stow") without any of those names having existed in the original tool surface.

### 3.2 Architecture

| Component | File | Role |
|---|---|---|
| `SkillStep` | `roboclaw/embodied/spot/skill_library.py` | Value object: one step (`tool`, `action`, `kwargs`). |
| `SkillLibrary` | `roboclaw/embodied/spot/skill_library.py` | JSON-persisted CRUD store for named skills, same shape/pattern as `LocationMemory`. |
| `SpotSkillTool` | `roboclaw/embodied/spot/skill_tool.py` | The agent tool. Holds references to the four existing tool *instances* (not copies) and calls `tool.execute(...)` directly for each step — reuses each tool's own validation, memory hooks, and result formatting rather than reimplementing dispatch. |
| `SpotTool` (renamed from `_SpotTool`) | `roboclaw/embodied/spot/tools.py` | Shared base class, made cross-module-visible since `SpotSkillTool` now subclasses it from a sibling file. |
| `create_spot_tools()` | `roboclaw/embodied/spot/tools.py` | Now builds a `tool_registry` dict of the four primitive tools and wires `SpotSkillTool` as the fifth returned tool. |

### 3.3 Design decisions and their alternatives

**Composition mechanism.** Three options were weighed:

(a) **Full code generation** — let the LLM write and execute arbitrary Python
against `SpotService` directly (the VoxPoser / code-as-policies pattern the source
literature cites for this exact gap). Most general, but reopens gap 8 (safety/
verifiability) severely: arbitrary code execution against a real, physically
capable robot has no bound on what it can command, and the reference thesis's own
recovery machinery (tool-level retry, taxonomy, home-pose resets) assumes actions
come from a known, finite set it can reason about.

(b) **Bounded skill composition** (macro of existing validated primitive actions,
sequenced, no free-form code) — **selected**. Every step must independently pass
the same `_valid_actions` check each tool already applies to direct LLM calls, so a
skill can never invoke a capability the agent could not already invoke directly —
it only adds naming and persistence on top of what's already reachable and already
safety-reviewed.

(c) **Object-vocabulary extension only** (e.g. fine-tuning the segmentation model
on more object classes) — rejected as not actually addressing this gap: object
vocabulary was already reasonably open via Gemini; the closed part was the *skill*
vocabulary, which (c) does not touch at all.

**Failure handling on run_skill.** Stop at the first failing step and report which
step failed, rather than (a) continuing best-effort through remaining steps, or (b)
silently retrying the failed step internally. Selected to keep `spot_skill`
orthogonal to the existing task-failure recovery loop (`AgentLoop._maybe_retry_failed_task`,
gap 3) — retry/recovery policy belongs there, not duplicated inside skill
execution.

### 3.4 What this does *not* solve

This is a bounded mitigation, not a resolution of gap 1. Stated explicitly, for the
thesis's limitations section:

- The **primitive** vocabulary is still fixed — `spot_skill` can only recombine the
  ~20 actions the four existing tools already expose. It cannot invent a genuinely
  new primitive (e.g. a wholly new sensor modality or actuator mode) without a code
  change; it only removes the need for a code change to *name and reuse a
  composition* of what already exists.
- No learning signal decides which skills are useful — skills are defined either by
  the agent within a single reasoning turn or by a user instruction; there is no
  automatic mining of successful ad-hoc action sequences into named skills.
- ~~No parameterization beyond literal `kwargs` per step~~ — **closed, see §3.5.**

---

### 3.5 Closing the parameterization gap

The third bullet above was closed directly: a `kwargs` value in the exact format
`"{name}"` is now a **placeholder**, resolved from an optional `params` dict passed
to `run_skill` at call time. A single skill definition —
`{"tool": "spot_base", "action": "navigate_to_pose", "kwargs": {"x": "{x}", "y": "{y}"}}`
— is now reusable across arbitrarily many concrete targets instead of needing a new
`define_skill` call per target, closing the concrete residual limitation named in
the OptiTrack doc's §9 reading note ("gaps 1... were subsequently given bounded,
partial mitigations").

**Design decisions:**

- **Exact-match placeholder syntax, not string interpolation.** A kwargs value must
  match `^\{(\w+)\}$` *exactly* to be treated as a placeholder — `"{x}"` substitutes,
  `"pose: {x}"` does not (passes through literally). Partial-string interpolation
  was rejected: it would silently and ambiguously conflate "this is a template" with
  "this happens to contain a brace character," a distinction worth keeping explicit
  and simple to reason about for something that gates real robot motion.
- **Fail before executing any step, not fail at the missing step.** `run_skill`
  computes every step's required placeholders and checks all of them against the
  supplied `params` *before* dispatching step 1 — not lazily, discovering a missing
  parameter only after some physical actions have already run. A partially-executed
  skill because of a typo in `params` would be a worse failure mode than a clean
  refusal up front (`test_run_skill_missing_param_fails_before_any_step` proves zero
  calls reach the mocked service when a param is missing).
- **Params are still opaque values, not expressions.** `params` supplies literal
  values (`{"x": 1.0}`), not, say, arithmetic or references to another skill's
  output — keeping this a substitution mechanism, not a second, smaller programming
  language layered on top of the tool-composition one. Extending it that way would
  reopen exactly the code-generation safety trade-off §3.3 argues against.

Five new checks in `test_skill_tool.py` (§4 below reflects the updated total):
substitution succeeds; the same skill is reusable across calls with different
`params`; a missing required param is rejected before any step executes;
placeholder-free (literal) skills are completely unaffected — proving backward
compatibility rather than just asserting it; `list_skills` now shows each skill's
required parameters.

---

## 4. Software verification performed

Twenty-two automated checks in `roboclaw/embodied/spot/test_skill_tool.py`,
following the same manual-runner, no-ROS2, no-hardware pattern as the package's
other test files:

1. **`SkillStep`/`SkillLibrary` persistence** (4 checks) — round-trip serialization,
   save/get/delete, cross-instance persistence, empty-by-default.
2. **`define_skill` validation** (5 checks) — a valid composition is saved; missing
   `name`/`steps` are rejected; an unknown `tool` or an `action` not in that tool's
   own `_valid_actions` is rejected *and nothing is persisted* — the same
   fail-closed behavior as direct tool calls.
3. **`run_skill` execution** (3 checks) — a defined skill dispatches, in order,
   through the *real* tool instances (verified via call-order assertions on the mock
   service, not a reimplementation); an unknown skill name is reported clearly;
   a mid-skill failure stops execution at that step and does not run subsequent
   steps.
4. **`run_skill` parameterization** (5 checks, §3.5) — a placeholder is substituted
   from `params`; the same skill definition is reused across calls with different
   `params`; a missing required param is rejected with zero steps executed;
   placeholder-free skills are unaffected; `list_skills` shows required params only
   for skills that have them.
5. **`list_skills`/`delete_skill`** (2 checks).
6. **Factory integration** (3 checks) — `create_spot_tools()` returns `spot_skill`
   as a fifth tool; its `tool_registry` points at the *same* tool instances used
   elsewhere in the returned list (not copies), proving a skill defined through
   `spot_skill` actually drives the shared `SpotService`.

All checks pass. As with the OptiTrack contribution, this is software verification
only — it confirms the mechanism behaves as designed, not that skill composition
measurably improves task coverage or success rate on a real robot.

---

## 5. Proposed evaluation methodology (not yet executed)

Extending `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §6's methodology framing to this
contribution:

| Metric | Definition | Purpose |
|---|---|---|
| Skill reuse rate | (skill-dispatched task completions) / (total task completions) | How often the agent reuses a named skill vs. re-deriving from scratch |
| Composition coverage | fraction of a fixed benchmark task set expressible as a `spot_skill` composition without any code change | Directly measures how much of gap 1 this mitigation actually closes |
| Definition overhead | wall-clock / turns spent defining a skill vs. one-off execution of the same steps | Cost side of the mechanism |
| Composition failure rate | fraction of `define_skill` calls rejected by step validation | How often the agent proposes compositions outside the known-safe action set |

A **threat to validity** worth flagging up front: composition coverage is bounded
above by the primitive tool surface (§3.4) — a benchmark task set chosen to include
genuinely novel primitives (not just novel *sequences* of existing ones) will show
this mechanism topping out well short of 100%, by design, not by defect.

---

## 6. Updated gap-1 status

`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9's gap-1 row should read:

| # | Gap | Status | Evidence |
|---|---|---|---|
| 1 | Generalization / closed-vocabulary, closed-skill-set limits | **Partially addressed** | `spot_skill` (this document) opens the *skill*-naming/reuse vocabulary at runtime, bounded to compositions of the already-existing, already-validated primitive action set (`skill_library.py`, `skill_tool.py`), now with call-time parameterization (§3.5) so one definition serves many concrete targets. Object vocabulary was already open via Gemini segmentation. The *primitive* vocabulary itself (new sensors/actuators/action types) remains fixed in code — see §3.4. |

---

## Implementation note

The software described in §3–§4 was implemented and tested through AI-assisted
pair-programming (Claude Code) under the author's direction, following the same
disclosure practice as `THESIS_OPTITRACK_GRASP_VERIFICATION.md`: the motivating
gap, the choice of bounded composition over full code generation (§3.3), and the
choice to stop `run_skill` at the first failing step were the author's explicit
design decisions; the resulting code, tests, and this document's drafting were
produced collaboratively. Disclose this per your institution's AI-usage policy.

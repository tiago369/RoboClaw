# RoboClaw / Spot — Handoff: Full Implementation + Evaluation Methodology

*Condensed reference for an agent picking up the scientific-methodology work.
Full prose/rationale lives in `docs/THESIS_*.md` (four documents),
`docs/ARCHITECTURE.md`, and `docs/MEMORY_ANALYSIS.md` — this file pulls
**everything committed** under this line of work (30 commits, one author,
`1cc088a`..`75d71a4`) plus the uncommitted work-in-progress, into one place:
what was built, why, what's already tested (software-only), and every
"proposed methodology, not yet run" section from the four thesis docs.
Do not re-derive design rationale from scratch — it's already argued in the
source docs; cite them.*

---

## 0. What this project is

**RoboClaw**: open-source embodied-agent framework (chat + tools + cron +
memory + MCP) extended with a robotics subsystem. Three separated concerns:
agent core (`roboclaw/agent/`, LLM-agnostic via LiteLLM), embodied stack
(`roboclaw/embodied/`, hardware + per-robot manifest), channel/dashboard
layer (`roboclaw/channels/`, `roboclaw/http/`). Full breakdown:
`docs/ARCHITECTURE.md`.

**Reference thesis** this work extends: A. Deshmukh, *"Architectural
Adaptation of Embodied AI Frameworks with Episodic Memory and Recovery
Mechanisms for Orchestrating Robotic Task Sequences in Flexible Assembly
Automation,"* RWTH Aachen Master Thesis (2026), supervised by L. M. Pinheiro
de Souza — Isaac Sim, Kinova Gen3 + Kairos AB, defines the TSA/RTR/RSR/CFR/TSR
metric framework this work adopts, and explicitly names its own gaps:
"richer feedback signals for memory-driven recovery" and real-world
deployment as future work. RoboClaw's Spot integration (real ROS2, Boston
Dynamics Spot, cuRobo instead of MoveIt2) is the real-world instantiation
that fills those gaps.

**Final Spot tool surface** (`roboclaw/embodied/spot/tools.py` +
`skill_tool.py`): `spot_base` (locomotion + Nav2), `spot_arm` (4-phase grasp
pipeline: segment→grasp→plan→execute, + OptiTrack verification), `spot_perception`
(camera health + LLM visual verification), `spot_location` (named places +
staleness), `spot_skill` (composed, parameterized skills). All five are
geofenced below the tool layer (§7.3) and hooked into episodic memory (§2).

---

## 1. Full commit ledger (everything committed, `1cc088a`..`75d71a4`, 30 commits, single author)

Chronological. "Theme" groups commits into the narrative sections below.

| Commit | Message | Theme |
|---|---|---|
| `1cc088a` | Add episodic memory | §2 memory v1 |
| `0466303` | Add spot tools | §4 Spot v1 (service.py + tools.py, 3 groups) |
| `5ea006b` | Add eap | §3 EAP |
| `f003959` | move memory directory | §2 packaging (`roboclaw_memory` → subpackage) |
| `91ab529` | Add spot | §4 Spot v2 (location_memory, manifest, spot-fetch skill, big tools/service rewrite) |
| `d55d9cd` | Edit manifest | §4 `spot_loader.py` + manifest integration tests |
| `2a2e6a0` | Update agent to new functionalities | §5 CLI/agent wiring (large `agent/commands.py`) |
| `b31d58c` | Add working dockerfile | §5 ROS2 Docker base image |
| `7ab01ff` | Update submodule to add fork with spot support | `engine` (LeRobot) submodule → Spot-support fork |
| `a8f04c0` | Bump engine submodule | submodule bump |
| `c08dc49` | Remove duplicate create_spot_tools() definition | cleanup |
| `9a14fb7` | Isolate embodied tests from the real ~/.roboclaw home directory | test hygiene |
| `09757c2` | Clean up whitespace and import order across roboclaw package | cleanup |
| `ffa54a2` | Wire SpotService into the agent/gateway CLI commands | §5 moved Spot wiring `agent/commands.py` → `cli/commands.py` |
| `649a671` | Fix rclpy Future/asyncio bridge and missing ROS deps for Spot | §4 async bridge fix |
| `16b83f2` | Tag episodes by kind and fix Spot tools discarding memory retrieval | §6 fixes MEMORY_ANALYSIS items 1, 8 |
| `ec3c613` | Replace mutating episode consolidate() with stats() + LLM distillation | §6 fixes MEMORY_ANALYSIS items 3, 4 |
| `b850d3c` | Add test coverage for roboclaw_memory | §2 test coverage |
| `bed44c9` | Add Spot failure taxonomy and task-level visual verification | §6 fixes MEMORY_ANALYSIS items 6, 7 |
| `7a43f42` | Build live-agent task-failure recovery loop | §6 fixes MEMORY_ANALYSIS item 2 (largest gap) |
| `2202ed9` | Add OptiTrack-based grasp verification to the Spot pipeline | §7.1 |
| `6a72d94` | Add mocked-ROS2 test coverage for the OptiTrack verifier | §7.1 tests |
| `970aade` | Add real-ROS2 smoke test for OptiTrack grasp verification | §7.1 tests |
| `b41fc55` | Wire OptiTrack verification into full_grasp_pipeline; add bounded skill composition (spot_skill) | §7.1 + §7.2 |
| `721169c` | Add navigation safety geofence to the Spot pipeline | §7.3 |
| `47732b3` | Add staleness-aware location memory to the Spot pipeline | §7.4 |
| `80bb99e` | Add call-time parameterization to spot_skill | §7.2 residual-gap closure |
| `48c148a` | Extend navigation geofence to relative base moves | §7.3 residual-gap closure |
| `4efda1a` | Add visual scene-change detection to location memory | §7.4 residual-gap closure |
| `75d71a4` | Update tests | regression pass |

Uncommitted, working tree only (§8): `roboclaw/embodied/spot/ros_link/*`,
`Dockerfile.ros_bridge`, plus diffs to `Dockerfile`, `docker-compose.yml`,
`cli/commands.py`, `spot/__init__.py`, `spot/service.py`,
`spot/test_safety_guard_ros.py`, `spot/tools.py`,
`roboclaw_memory/store.py`. Also untracked and non-code:
`docs/ARCHITECTURE.md`, `docs/MEMORY_ANALYSIS.md`, `docs/SPOT_TUTORIAL.html`,
`main.md`/`main.pdf` (reference thesis copy), `commit-plan.md` (a prior
session's commit-staging notes for commits 16–23 by number — historical, superseded
by this file), `.vscode/`.

---

## 2. Episodic memory system (`roboclaw_memory`) — commits `1cc088a`, `f003959`, `16b83f2`, `ec3c613`, `b850d3c`

A separate package from the agent's own conversational `MemoryConsolidator`
(`roboclaw/agent/memory.py`), purpose-built for tracking robot task
attempts/outcomes across retries. SQLite-backed with real embedding search —
more capable storage than the reference thesis's flat-JSON approach, but the
sophistication was initially unwired (see `docs/MEMORY_ANALYSIS.md`); the
later commits in this ledger closed that gap.

### 2.1 Architecture

| Component | File | Role |
|---|---|---|
| `Episode` | `roboclaw_memory/store.py` | dataclass: `subtask`, `outcome` (success/failed/recovered), `env_state`, `task_id`, `attempt`, `kind` (`"task"` vs `"eap_reset"`), optional embedding. |
| `EpisodeStore` | `roboclaw_memory/store.py` | SQLite (`episodes` + `embeddings` tables, indices on `task_id`/`subtask`/`kind`). `insert`, `get`, `get_by_task`, `get_recent(kind=...)`, `count(kind=...)`, `search` (cosine similarity via `sentence-transformers/all-MiniLM-L6-v2`, falls back to substring match if the model fails to load), `delete`. |
| `RoboClawMemory` | `roboclaw_memory/memory.py` | Public API: `store()`, `retrieve()`, `stats()`, `distill()`/`maybe_distill()`, `WorkingMemory` (in-turn scratch: active skill, tool-call history, pending episodes). |
| `MemoryConsolidator` | `roboclaw/agent/memory.py` | **Separate system** — conversational session summarization, unrelated to `RoboClawMemory`. Don't conflate the two when writing about "memory" in a methodology chapter. |

### 2.2 Core code (current state, post-fixes)

```python
# store.py — kind-tagged schema + migration for older DBs
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subtask TEXT NOT NULL, outcome TEXT NOT NULL,
    env_state TEXT NOT NULL, timestamp REAL NOT NULL,
    task_id TEXT NOT NULL DEFAULT '', attempt INTEGER NOT NULL DEFAULT 1,
    kind TEXT NOT NULL DEFAULT 'task');
# ALTER TABLE ... ADD COLUMN kind ... for DBs predating this field
# idx_kind lets get_recent(kind="task")/search(kind="task") filter cheaply

def search(self, query, top_k=3, kind=None) -> list[tuple[Episode, float]]:
    # cosine similarity over stored embeddings, WHERE kind=? when given
    ...
```

```python
# memory.py — stats() + distill(), replacing the old mutating consolidate()
def stats(self, limit=None, kind: str = "task") -> dict:
    """Read-only success/failure/recovery breakdown over recent episodes."""
    episodes = self._store.get_recent(limit=limit or 10_000, kind=kind)
    ...
    return {"total_episodes": total, "successes": succ, "failures": fail,
            "recoveries": rec, "success_rate": round(succ/total, 2),
            "problematic_subtasks": [s for s, c in counts.items() if c > 1]}

async def distill(self, provider, model, max_episodes=15) -> str:
    """LLM summary (<300 words) of recent episodes + stats, replacing raw dumps."""
    ...  # feeds ContextBuilder.build_system_prompt()'s
         # "Robotic episode memory (distilled experience)" section

async def maybe_distill(self, provider, model, every=5, max_episodes=15) -> None:
    """Re-distills only after `every` new task episodes since the last pass."""
```

```python
# tools.py — SpotTool base class: the retrieval-fix + kind-exclusion, together
def _retrieve(self, action: str, kwargs: dict) -> str:
    """Busca experiência passada relevante (kind='task', exclui resets do EAP)."""
    if self._mem is None:
        return ""
    query = f"{action} {' '.join(str(v) for v in kwargs.values())}"
    return self._mem.retrieve(query, top_k=3, as_context_string=True, kind="task")
    # ^ return value is now actually appended to the tool's response via
    #   SpotTool.execute() -> _append_memory(result, mem_context) — previously
    #   discarded entirely (see §6, MEMORY_ANALYSIS item 1).
```

### 2.3 What changed across commits

- `1cc088a` **Add episodic memory** — first version: `Episode`, `EpisodeStore`,
  `embeddings.py` (real sentence-transformer, cosine similarity), wired into
  `agent/context.py`/`agent/loop.py`. At this point retrieval already existed
  but (per `docs/MEMORY_ANALYSIS.md`, written against this version) was never
  actually surfaced to the LLM from the Spot tool layer, and `consolidate()`
  mutated state and was never called anywhere in production.
- `f003959` **move memory directory** — restructured into the proper
  `roboclaw/roboclaw_memory/roboclaw_memory/` subpackage layout (package
  name and directory now match, needed for correct `pyproject.toml`
  packaging).
- `16b83f2` **Tag episodes by kind and fix Spot tools discarding memory
  retrieval** — the two highest-impact fixes from `MEMORY_ANALYSIS.md`:
  (a) `_retrieve()`'s return value is finally appended to the tool's
  response instead of being computed and thrown away (`_SpotTool._retrieve`
  bug, MEMORY_ANALYSIS "Critical bug found"); (b) a `kind` column
  distinguishes `"task"` episodes from `"eap_reset"` episodes so EAP's
  reset-between-recordings noise doesn't pollute task-relevant retrieval
  (MEMORY_ANALYSIS item 8).
- `ec3c613` **Replace mutating episode consolidate() with stats() +
  LLM distillation** — `consolidate()` (which mutated the episode list) is
  gone; `stats()` is a pure read-only aggregate, and `distill()`/`maybe_distill()`
  add the LLM summarization pass the reference thesis's own empirical finding
  argued for (raw structured injection causes real information loss —
  MEMORY_ANALYSIS item 3). `ContextBuilder.build_system_prompt()` now injects
  `get_distilled_summary()` instead of 5 raw `to_context_string()` lines.
- `b850d3c` **Add test coverage for roboclaw_memory** —
  `tests/test_roboclaw_memory.py`, 175 lines, first real test coverage for
  the whole package (store round-trips, stats, distillation triggering,
  kind filtering).

---

## 3. EAP — Error/Entangled Auto-recovery Procedure — commit `5ea006b`

**Different problem from the agent recovery loop in §6** — solves resetting
the physical scene *between LeRobot data-collection recording episodes*, not
recovering from a failed live agent task. `docs/MEMORY_ANALYSIS.md` names
this distinction explicitly: don't conflate the two "recovery" concepts.

- **File**: `roboclaw/embodied/service/session/eap.py` (404 lines) +
  `test_eap.py` (431 lines).
- **Flow**: `RecordSession` enters its `RESETTING` phase (LeRobot emits "Reset
  the environment") → `EAPController.on_reset_detected()` → executes an
  inverse policy π← via a pluggable `ResetExecutor` protocol (any object
  implementing `execute_reset(env_state) -> ResetResult`; `SpotResetExecutor`,
  a LeRobot-policy executor, or a mock are all interchangeable) → on success,
  emits `SKIP_RESET` so recording continues without a human pressing a key.
- **Retry**: bounded by `max_reset_retries`; exhausting retries escalates to
  a human rather than looping silently.
- **Memory**: `EAPController._store_episode()` logs every reset attempt into
  the *same* `RoboClawMemory` store Spot task episodes use — this is exactly
  why the `kind` field (§2.3, commit `16b83f2`) was needed: without it,
  reset-episode noise would leak into task-relevant retrieval once retrieval
  was actually wired up.
- **Status**: solid, tested mechanism for its actual problem (dataset-recording
  automation), not a live-task recovery loop — that's §6.

---

## 4. `SpotService` + Spot tool surface (foundational layer) — commits `0466303`, `91ab529`, `d55d9cd`, `649a671`, `bed44c9`

The base architecture every later contribution in §7 builds on.

### 4.1 `SpotService` (`roboclaw/embodied/spot/service.py`, ~1000 lines)

Lazy-initialized ROS2 node (`_ensure_ready()` creates it on first use, so the
agent loop never crashes if the ROS2 driver isn't running — tools just
return a structured error per call). Publishes `cmd_vel`/arm-pose commands,
subscribes to camera topics (rgb/depth/camera_info + `/arm_command_status`),
and drives the **grasp_pipeline_interfaces** service clients:

```
segment_object   → Gemini + depth (ThreeDSegmentator srv) → segmented point cloud
generate_grasps  → Contact-GraspNet (Graspnet srv)        → candidate grasp poses
plan_trajectory  → cuRobo (TargetPoses srv)                → collision-free target pose
execute_grasp    → arm motion + gripper close/open (Grasping srv)
```

Plus `move_to_home`/`move_arm_to_observe`/`move_arm_to_carry`,
`open_gripper`/`close_gripper`, `get_camera_jpeg_b64()`, `camera_status()`
(moved here from the tool layer in the uncommitted `ros_link` work, §8), and
(added in later contributions) `navigate_to_pose()` + `_move_linear()`
(geofenced, §7.3), `verify_grasp_optitrack()` (§7.1), `get_current_pose()`
(§7.3).

- **`649a671` Fix rclpy Future/asyncio bridge and missing ROS deps for
  Spot** — fixed a real integration bug: `rclpy`'s own `Future` type isn't
  directly awaitable from Python's `asyncio` event loop; this commit bridges
  the two correctly (needed for every async `SpotService` method that awaits
  a ROS2 service call) and adds missing ROS2 package dependencies to the
  Dockerfile so the grasp pipeline actually has what it needs at runtime.
- **`bed44c9` Add Spot failure taxonomy and task-level visual verification**
  — introduces `roboclaw/embodied/spot/failures.py`:

```python
class FailureCategory:
    PLANNING = "planning"                  # cuRobo could not find/execute a trajectory
    GRASP = "grasp"                        # closing the gripper on the target failed
    PLACE = "place"                        # releasing/placing failed
    SEGMENTATION = "segmentation"          # target object not found in point cloud
    IMAGE_CAPTURE = "image_capture"        # camera topic has no data
    GRASP_PROCESSING = "grasp_processing"  # Contact GraspNet produced no viable grasp
    TIMEOUT = "timeout"                    # a ROS2 node/service didn't respond in time
    OUT_OF_BOUNDS = "out_of_bounds"        # reserved here, implemented later in §7.3
    TASK_INCOMPLETE = "task_incomplete"    # tools said success, visual check disagreed
```
  Mirrors the reference thesis's own 9-category taxonomy (§4.4.1) — directly
  closes MEMORY_ANALYSIS item 7 ("ad-hoc per-method error strings, no
  taxonomy"). This commit also adds `spot_perception(verify_scene)` — the
  task-level visual-verification step the reference thesis's design calls
  for (§3.6.1): captures a hand-camera frame and hands it to the LLM to
  judge the *physical* outcome, not just each tool's own reported status.
  Directly closes MEMORY_ANALYSIS item 6.

### 4.2 Spot tool surface (`roboclaw/embodied/spot/tools.py`)

```python
class SpotTool(Tool):
    _valid_actions: list[str] = []   # overridden per subclass — the fail-closed
                                       # action allowlist every later contribution
                                       # (spot_skill validation, geofence inheritance) relies on

    async def execute(self, **kwargs) -> str | list:
        action = kwargs.get("action", "")
        if action not in self._valid_actions:
            return f"Erro: ação desconhecida '{action}' para {self.name}."
        mem_context = self._retrieve(action, kwargs)          # §2 hook
        result = await self._execute_action(action, kwargs)
        return self._append_memory(result, mem_context)        # §2 hook — the fix
```

Three original tool groups (`0466303`), extended to four in `91ab529`:

| Tool | Actions | Added in |
|---|---|---|
| `spot_base` | `move_forward/backward/left/right`, `rotate_left/right`, `navigate_to_pose` | `0466303` |
| `spot_arm` | `segment_object`, `generate_grasps`, `plan_trajectory`, `execute_grasp`, `full_grasp_pipeline`, `move_to_home/observe/carry`, `open/close_gripper` | `0466303` |
| `spot_perception` | `camera_status`, `verify_scene` | `camera_status` in `0466303`; `verify_scene` in `bed44c9` |
| `spot_location` | `save_location`, `go_to_location`, `list_locations`, `save_current_as`, `delete_location` (+ `confirm_location`/`check_scene` later, §7.4) | `91ab529` |
| `spot_skill` | see §7.2 | `b41fc55` |

`91ab529` **Add spot** is the largest single commit in this ledger (+3173/-968
across 10 files): adds `location_memory.py` (base CRUD, pre-staleness — see
§7.4 for the later timestamp/photo extension), the `spot.*` blocks in
`spot_manifest.json`, `test_bridge.py`/`test_fetch.py` (end-to-end fetch-task
tests), and the `spot-fetch` `SKILL.md`. It also substantially rewrote
`service.py`/`tools.py` from the `0466303` baseline.

`d55d9cd` **Edit manifest** adds `roboclaw/embodied/embodiment/manifest/spot_loader.py`
— the canonical manifest reader (`load_optitrack_config()`, `load_safety_bounds()`,
used everywhere except the minimal `ros_link` sidecar, §8) — plus
`test_spot_integration.py` (365 lines) and a `catalog.py` registration hook so
Spot shows up in the embodiment catalog like any other registered robot.

### 4.3 `location_memory.py` (base version, before §7.4's staleness layer)

```python
class LocationMemory:
    def save(self, name, x, y, yaw_deg=0.0, frame_id="map", description="") -> None: ...
    def get(self, name) -> dict | None: ...      # partial, case-insensitive match
    def delete(self, name) -> bool: ...
    def list_all(self) -> list[dict]: ...
```
JSON-persisted at `~/.roboclaw/locations.json`. §7.4 later adds
`last_verified_at`/`mark_verified()`/`reference_image_b64` on top of this —
the CRUD shape itself is unchanged.

---

## 5. Agent/CLI wiring — commits `2a2e6a0`, `b31d58c`, `7ab01ff`, `a8f04c0`, `c08dc49`, `9a14fb7`, `09757c2`, `ffa54a2`

Mostly plumbing, listed for completeness since "everything committed" was
asked for:

- `2a2e6a0` **Update agent to new functionalities** — added a ~1200-line
  `agent/commands.py` (slash-command implementations) and touched
  `context.py`/`loop.py`. Also adds a `mock_data/mock_data_0.db3` fixture
  (47MB — a recorded-session mock database for dev/testing, not something to
  cite in a methodology chapter).
- `b31d58c` **Add working dockerfile** — first working ROS2-based Docker
  build (`ros:jazzy-ros-base`).
- `7ab01ff`/`a8f04c0` — pointed the `engine` submodule (LeRobot) at a fork
  with Spot support, then bumped it.
- `c08dc49` — removed an accidental duplicate `create_spot_tools()`
  definition (two competing copies of the same factory function).
- `9a14fb7` **Isolate embodied tests from the real ~/.roboclaw home
  directory** — test hygiene: several test files were touching the real
  user's `~/.roboclaw` instead of a temp fixture, a source of test
  flakiness/pollution.
- `09757c2` — whitespace/import-order cleanup across the package, no
  behavior change.
- `ffa54a2` **Wire SpotService into the agent/gateway CLI commands** —
  deleted the 1215-line duplicate Spot-wiring block that had accumulated in
  `agent/commands.py` and consolidated it into `cli/commands.py`'s
  `agent()`/`gateway()` functions (the actual entry points) — this is the
  code path the uncommitted `ros_link` work in §8 now further modifies
  (`SpotService(...)` → `SpotServiceClient()`).

---

## 6. Live-agent task-failure recovery loop — commit `7a43f42`

**MEMORY_ANALYSIS.md's largest-impact item (#2)**: before this commit, no
equivalent of the reference thesis's task-level recovery existed anywhere in
`agent/loop.py`. This commit builds it, following the thesis's evaluated
two-layer design (§3.6.2/§4.4.2 of the reference thesis) as closely as a
different codebase allows:

```python
# agent/context.py — the recovery policy, added to the system prompt
## Embodied Task Failure & Recovery Policy
Applies only to physical robot actions (spot_base / spot_arm / spot_perception /
spot_location tools) — not to file edits, shell commands, or other tools.
- If a spot_* tool call fails, you may retry that exact tool call once. Before
  retrying an arm/grasp action, first call spot_arm with action=move_to_home
  to return to a safe, known state.
- If the retry also fails, stop retrying that tool — do not loop.
- If, after your one permitted retry, the overall physical task still could
  not be completed, end your final reply with ... `[TASK_STATUS: FAILED]`.
```

```python
# agent/loop.py — the external (non-LLM) monitoring layer
_TASK_FAILED_MARKER = "[TASK_STATUS: FAILED]"

async def _maybe_retry_failed_task(self, initial_messages, final_content, on_progress):
    """One additional full attempt with failure context, capping total
    task attempts at two — same as the reference design. Not called a
    second time, so a repeat failure on the retry is simply reported as-is."""
    if not final_content or self._TASK_FAILED_MARKER not in final_content:
        return self._strip_failure_marker(final_content)
    retry_messages = [*initial_messages, {"role": "user", "content":
        f"Your previous attempt failed:\n\n{...}\n\nThis is your one "
        "additional full attempt at the SAME task. Return to a safe/home "
        "position first if applicable, then retry. If it fails again, "
        "stop, explain what happened, and ask how to proceed."}]
    retry_content, _, _ = await self._run_agent_loop(retry_messages, on_progress=on_progress)
    return self._strip_failure_marker(retry_content)
```

Two layers, matching the reference thesis exactly:
1. **Tool-level retry** — system-prompt-instructed (`context.py`): one retry
   per failed `spot_*` call, return-to-home first for arm actions, abort
   after the second failure.
2. **Task-level retry** — code-level, outside the LLM (`loop.py`): detects
   the structured `[TASK_STATUS: FAILED]` marker in the agent's own final
   response and reinvokes the whole agent loop once more with failure
   context injected, capped at two total task attempts.

`tests/test_loop_task_recovery.py` (97 lines) covers this. This is also the
mechanism the later OptiTrack contribution's **pipeline restart** (§7.1)
composes underneath — a failed `verify_grasp_optitrack()` triggers the
*tool-level* pipeline restart first; if that's also exhausted, the failure
still propagates up to this task-level layer as the reference design
intends.

---

## 7. Four later contributions, each a bounded mitigation to a literature gap

Full prose in `docs/THESIS_*.md`. Each follows the same shape: **a gap named
in the literature → a mechanically-enforced (not prompt-instructed) mechanism
→ an explicit trade-off analysis over rejected alternatives → automated
software verification → a proposed (not yet executed) empirical evaluation.**
The literature gap numbering (1, 3/5, 4, 8) comes from the 9-gap synthesis
audited in `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9, reproduced in §10
below.

### 7.1 OptiTrack rigid co-motion grasp verification (gap 3/5, commits `2202ed9`/`6a72d94`/`970aade`/`b41fc55`)

- **Problem**: tool-status booleans and 2D VLM scene judgment (§4/§6) are the
  only grasp-success signals; neither is physically grounded (occlusion,
  lighting, VLM error).
- **Mechanism**: two OptiTrack-tracked rigid bodies (gripper marker, object
  marker) — read the gripper→object transform before and after a commanded
  carry-lift; `drift = ‖T1 − T0‖`. `drift ≤ tolerance` ⇒ rigid co-motion ⇒
  grasp confirmed; else `FailureCategory.GRASP`, restart pipeline from
  `segment_object`.
- **Code**: `roboclaw/embodied/spot/optitrack.py`:
  ```python
  @dataclass
  class OptiTrackConfig:
      enabled: bool = False
      gripper_frame: str = ""
      object_frame: str = ""
      base_frame: str = ""          # reserved, unused today
      position_tolerance_m: float = 0.03
      lookup_timeout_s: float = 2.0
      settle_time_s: float = 1.0
      max_pipeline_retries: int = 2

      @property
      def ready(self) -> bool:
          return self.enabled and bool(self.gripper_frame) and bool(self.object_frame)

  class GraspCoMotionVerifier:
      def __init__(self, tf_buffer, config: OptiTrackConfig): ...
      def lookup_relative_translation(self) -> Vector3 | None: ...  # None = unavailable, not an error
      def check(self, before, after) -> tuple[bool, float]:
          drift = math.dist(before, after)
          return drift <= self._cfg.position_tolerance_m, round(drift, 4)
  ```
  Wired in `SpotService.verify_grasp_optitrack()` and the retry loop in
  `SpotArmTool.full_grasp_pipeline`, bounded by `max_pipeline_retries`.
- **Rejected alternatives**: height threshold (scene-specific tuning, breaks
  on angled grasps), distance threshold (false positives when merely
  adjacent). Retry-scope: narrow regrasp (rejected — no guarantee object is
  where vision last saw it) vs. no local retry (rejected — wastes the
  ground-truth signal). **Full pipeline restart** selected.
- **Manifest**: `spot.optitrack` block, blank frames ⇒ silently disabled.
- **Verified (software only)**: 21 checks across 3 layers — tool-retry logic
  (mocked), verifier logic against a simulated `/tf` (real method executed,
  caught a real `AttributeError` bug on unconfigured OptiTrack), real-ROS2
  integration (`test_optitrack_ros.py`, streaming transforms at 50 Hz — found
  that a **one-shot `Time()` lookup provably fails** with
  `ExtrapolationException`; continuous streaming is a *necessary condition*,
  not a nicety).

### 7.2 Bounded skill composition — `spot_skill` (gap 1, commits `b41fc55`/`80bb99e`)

- **Problem**: agent's *skill* vocabulary fixed at four hard-coded tool
  groups in Python source; no way to name/reuse a useful action sequence
  without a code change.
- **Mechanism**: `spot_skill` = fifth tool. `define_skill(name, steps, desc)`
  validates each `{tool, action, kwargs}` step against the target tool's
  *existing* `_valid_actions` enum (same check as a direct LLM call, §4.2),
  then persists. `run_skill(name, params=...)` dispatches steps **through the
  same live tool instances** the agent already uses (not copies), stopping
  at first failure.
- **Code**: `roboclaw/embodied/spot/skill_library.py` (`SkillStep`,
  `SkillLibrary` — JSON CRUD, same shape as `LocationMemory`) +
  `roboclaw/embodied/spot/skill_tool.py` (`SpotSkillTool`). Call-time
  parameterization (`80bb99e`, closes a residual gap): a kwargs value
  matching `^\{(\w+)\}$` exactly is a placeholder resolved from `params`;
  **all** required placeholders are checked before dispatching step 1 (not
  discovered mid-execution):
  ```python
  _PARAM_RE = re.compile(r"^\{(\w+)\}$")

  def _required_params(steps: list[dict]) -> set[str]: ...   # scans kwargs for "{name}"
  def _resolve_kwargs(kwargs: dict, params: dict) -> dict: ... # substitutes exact matches only

  async def _run_skill(self, kwargs: dict) -> str:
      ...
      required = _required_params(skill["steps"])
      missing = required - params.keys()
      if missing:
          return f"Erro: skill requer {missing}. Nenhum passo foi executado."
      for i, step in enumerate(skill["steps"], start=1):
          tool = self._tools[step["tool"]]
          result = await tool.execute(action=step["action"], **_resolve_kwargs(step["kwargs"], params))
          if isinstance(result, str) and result.startswith(("Erro", "Error")):
              return f"interrompida no passo {i}"  # stop-at-first-failure
  ```
- **Rejected alternatives**: full code generation (VoxPoser-style — rejected,
  reopens gap 8/safety, arbitrary code has no bound); object-vocabulary-only
  extension (doesn't address the actual gap, which is skill not object
  vocabulary).
- **Verified**: 22 checks — persistence, `define_skill` validation
  (fail-closed on unknown tool/action, nothing persisted), `run_skill`
  dispatch through real tool instances (call-order asserted on mock
  service), parameterization (5 checks), factory wiring (same tool
  instances, not copies — proven, not assumed).
- **Residual limitation, explicit**: primitive vocabulary (~20 actions) is
  still fixed in code; no learning signal mines useful ad-hoc sequences into
  named skills.

### 7.3 Mechanically-enforced navigation geofence (gap 8, commits `721169c`/`48c148a`)

- **Problem**: `navigate_to_pose(x, y)` accepted arbitrary map coordinates,
  handed straight to Nav2 — no upper bound, unlike every other Spot action
  (`distance_m`≤10, `angle_deg`≤360, arm bounded by cuRobo kinematics).
- **Mechanism**: axis-aligned rectangle in `map` frame, checked **inside
  `SpotService`** (not the tool layer, not the system prompt) immediately
  before any Nav2/ROS2 call — not part of the LLM's context at all, so no
  jailbreak or prompt-argument can skip it.
  ```python
  # safety_guard.py
  def project_local_displacement(x, y, yaw_deg, vx, vy) -> tuple[float, float]:
      yaw_rad = math.radians(yaw_deg)
      return (x + vx*math.cos(yaw_rad) - vy*math.sin(yaw_rad),
              y + vx*math.sin(yaw_rad) + vy*math.cos(yaw_rad))

  @dataclass
  class SafetyBounds:
      enabled: bool = False
      frame_id: str = "map"
      min_x: float = 0.0; max_x: float = 0.0
      min_y: float = 0.0; max_y: float = 0.0

      @property
      def ready(self) -> bool:      # malformed box (min>=max) => fail-OPEN
          return self.enabled and self.max_x > self.min_x and self.max_y > self.min_y

      def check(self, x, y) -> tuple[bool, str]:
          if not self.ready:
              return True, ""       # nothing configured = nothing blocked
          ...
  ```
  `SpotService._move_linear()` (shared by `move_forward/backward/left/right`,
  added `48c148a`) projects the commanded displacement via
  `get_current_pose()` (reads `/odometry`, one point-in-time read) and checks
  it — **fail-CLOSED** if the pose can't be confirmed while the geofence *is*
  configured (deliberately the opposite failure direction from
  `SafetyBounds.check()`'s own fail-open on missing config — two different
  situations: "no guarantee requested" vs. "a guarantee requested and
  unverifiable right now").
- **Rejected alternatives**: system-prompt instruction (advisory, not a
  guarantee); tool-layer check (would need duplicating in every current *and
  future* caller). Geofence shape: polygon (unjustified complexity) /
  per-location allowlist (misses raw-coordinate calls) rejected in favor of
  the rectangle.
- **Free composition**: because enforcement lives at the lowest shared
  layer, `spot_location` and `spot_skill` compositions inherit the geofence
  automatically — proven in tests, not designed in from the start.
- **Verified**: 27 checks — pure geofence math, real-method enforcement
  (blocked request never reaches Nav2 import), cross-module inheritance
  (`spot_location`, `spot_skill`), relative-motion coverage (13 checks:
  projection geometry, yaw-awareness, fail-closed-on-unknown-pose). Plus
  `test_safety_guard_ros.py` (real `rclpy`/`nav_msgs` — 7 checks against a
  live `/odometry` publisher, not mocks).
- **Explicitly untouched**: jailbreaking/prompt injection, network-layer
  interception, arm-motion bounds (implicit via cuRobo only), rate limiting.

### 7.4 Staleness-aware location memory (gap 4, commits `47732b3`/`4efda1a`)

- **Problem**: saved named locations (`(x, y, yaw)`, §4.3) trusted forever;
  no signal that the room might have changed since saving.
- **Mechanism**: a second timestamp `last_verified_at` (distinct from
  `saved_at`). `go_to_location` **navigates and then appends a mechanical
  warning** (doesn't block) when stale, pointing at `verify_scene` + a new
  `confirm_location` action that resets the clock.
  ```python
  @dataclass
  class StalenessPolicy:
      enabled: bool = False
      max_age_hours: float = 24.0

      @property
      def ready(self) -> bool:
          return self.enabled and self.max_age_hours > 0

      def is_stale(self, last_verified_at: float) -> bool:
          if not self.ready:
              return False
          return (time.time() - last_verified_at) / 3600.0 > self.max_age_hours
  ```
- **Design decision (block vs. warn vs. auto-expire)**: **warn selected**.
  Blocking is wrong here (unlike §7.3's geofence) — a stale location is
  often exactly where the robot needs to go *to* re-verify it; auto-expiring
  destroys still-possibly-valid information. This is an *epistemic* trust
  question, not a physical-motion bound.
- **Closed residual gap — visual scene-change detection (`4efda1a`)**: a
  reference JPEG captured at `save_current_as`/`confirm_location` time; new
  `check_scene` action captures a fresh frame and returns **both images** to
  the LLM for direct visual judgment (not a CV pixel-diff/embedding
  heuristic — consistent with `verify_scene`'s own LLM-judged pattern, §4.1).
  Best-effort capture, never blocking the underlying save/confirm. A fresh
  `save()` always clears the old photo (position may have changed);
  `mark_verified()` keeps it if no new one is captured.
- **Verified**: 25 checks — pure age math, `LocationMemory` timestamp
  semantics, `SpotLocationTool` warning behavior, reference-image
  capture/`check_scene` (6 checks), factory wiring.
- **Explicitly untouched**: no enforcement the agent acts on the warning
  (advisory by design); only named locations covered, not raw-coordinate
  navigation; no confidence gradation (binary fresh/stale).

---

## 8. New, uncommitted infrastructure change (not yet in any thesis doc)

**ROS2 distro split: `roboclaw-ros-bridge` sidecar.** Working tree currently
has this half-built (`roboclaw/embodied/spot/ros_link/`, `Dockerfile.ros_bridge`,
`docker-compose.yml`/`cli/commands.py` diffs) — **not yet documented in any
`THESIS_*.md` and not yet committed.** Relevant to a "real-world deployment"
methodology chapter because it's exactly the kind of engineering friction the
reference thesis's own Limitations section (§7.2, quoted in
`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §2) predicted for real hardware.

- **Why**: the real Spot driver's `rmw_zenoh_cpp` middleware version is tied
  to its ROS2 distro (Humble), and `rmw_zenoh_cpp` does not guarantee wire
  compatibility across versions. Forcing the whole `roboclaw-ai` process
  (which needs a newer Python for `lerobot`/`oauth-cli-kit` etc.) onto the
  driver's distro/Python version isn't viable, so only the small ROS2-facing
  surface (`SpotService`, §4.1) now runs in a minimal `ros:humble-ros-base`
  sidecar; everything else talks to it over local HTTP/JSON-RPC.
- **New files**:
  - `roboclaw/embodied/spot/ros_link/server.py` — wraps a single shared
    `SpotService` in a `ThreadingHTTPServer`, `POST /rpc {"method","args"}`.
    Dispatch via `getattr(service, method)`: awaits if coroutine, calls if
    callable, returns as-is if a property (`optitrack_ready`,
    `optitrack_max_retries`). **`ALLOWED_METHODS` is an explicit allowlist**
    (not `getattr` on anything) so the HTTP surface can't reach
    `_ensure_ready()`/private state even by guessing a name.
  - `roboclaw/embodied/spot/ros_link/client.py` — `SpotServiceClient`, a
    drop-in stand-in for `SpotService` with the identical method surface
    `tools.py` calls (same names/async-sync split/return shapes), so
    `tools.py` needs zero changes when switching between in-process
    `SpotService` and the HTTP client.
  - `roboclaw/embodied/spot/ros_link/manifest.py` — deliberately **not**
    `spot_loader` (§4.2 — would drag in the whole `embodiment` package/
    hardware registries the minimal sidecar image doesn't install); small
    local duplicate of `load_optitrack_config`/`load_safety_bounds` reading
    the same two manifest blocks.
  - `Dockerfile.ros_bridge` — `ros:humble-ros-base`, builds only
    `grasp_pipeline_interfaces` (msg/srv definitions), copies only
    `roboclaw/embodied/spot/` (not the whole package) — deliberately minimal
    so it never regrows the Python-version conflicts that motivated the
    split.
- **Wiring**: `cli/commands.py`'s `agent()`/`gateway()` (§5, `ffa54a2`'s
  consolidation point) now construct `SpotServiceClient()` instead of
  `SpotService(...)` directly. `docker-compose.yml` adds a
  `roboclaw-ros-bridge` service (host networking, privileged,
  `SPOT_ROS_LINK_URL` env var consumed by the client); gateway/cli containers
  now `depends_on` it.
- **Incidental fixes bundled in this diff** (`service.py`): grasp-pipeline
  service clients (`grasp_pipeline_interfaces`) are now created lazily
  (`_ensure_grasp_clients()`) so `spot_base`/geofence/navigation work even
  without that package installed/sourced — needed because the bridge
  container builds `grasp_pipeline_interfaces` separately and shouldn't hard
  fail if it's briefly unavailable. `camera_status()` moved from
  `SpotPerceptionTool` into `SpotService` itself (§4.1 — the bridge client
  only exposes public `SpotService` methods, not tool internals like
  `_cam_lock`/`_latest_rgb`). `/odom` renamed to `/odometry` throughout
  (matches the real driver's actual topic name — was a latent naming
  mismatch, not caught until pointed at a real bridge).
- **Status**: uncommitted, not yet documented, not yet covered by any
  automated test update beyond the existing `test_safety_guard_ros.py`
  (topic-name-only diff). **This is the piece most directly relevant to a
  "real hardware" methodology chapter** — it's the actual deployment
  topology the physical trials in §9 below would run against, and its own
  failure modes (HTTP RPC timeout/latency, `ALLOWED_METHODS` completeness,
  bridge container restart behavior) are a legitimate methodology-relevant
  threat to validity not yet named in any thesis doc.

---

## 9. Consolidated proposed evaluation methodology (not yet executed — this is the part to develop)

All four §7 contributions state "software verification ≠ empirical
validation" explicitly and stop short of physical trials. This section
merges every "Proposed evaluation methodology" table across the four docs
into one reference so a methodology chapter can be built without
cross-referencing four files.

### 9.1 Research questions (from `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §6.1 — governs all four contributions, not just OptiTrack)

Principal RQ: *How can an LLM-based system serve as an interpretation and
planning layer to enable a human operator to control a mobile manipulator
via natural language, for complex autonomous missions in real environments?*

| # | Secondary RQ | Which contribution(s) answer it |
|---|---|---|
| RQ1 | State of art / literature gaps | §10 gap-audit table |
| RQ2 | System architecture — decomposing commands into executable tasks | §7.2 (`spot_skill`), §7.3 (geofence enforcement layer choice), §6 (task-decomposition/recovery loop) |
| RQ3 | NL-interpretation precision/robustness | Not yet instrumented by any contribution — open |
| RQ4 | Navigation/planning sufficiency under real constraints | §7.3 (geofence), §7.4 (location staleness) |
| RQ5 | Physical manipulation — grasping/pick-and-place impact | §7.1 (OptiTrack verification) |
| RQ6 | Experimental validation — success rate, latency, precision, interpretation accuracy | Not yet run for any contribution — the actual gap this handoff exists to close |

Literature-review inclusion/exclusion criteria (for RQ1, if a systematic
review section is still needed): IC1–IC4 (topic relevance, mobile
manipulation platform, human-in-the-loop NL control, pioneering
architectures) / EC1–EC6 (no LLM, no robotics, fully autonomous with no
human, non-mobile platform, insufficient methodological detail, duplicate
publication) — full wording in `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §6.1.

### 9.2 Per-contribution independent variables, metrics, and protocols

**OptiTrack grasp verification** (`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §6.2–§6.6):

| Factor | Levels |
|---|---|
| Verification modality | none · visual-only (`verify_scene`) · OptiTrack-only · combined |
| `position_tolerance_m` | {0.01, 0.02, 0.03, 0.05, 0.08} |
| Object class | rigid/compact · irregular/elongated · compliant/deformable (expected failure mode) |
| Retry policy | none · regrasp-only · full pipeline restart |
| `max_pipeline_retries` | {0, 1, 2, 3} |

| Metric | Definition | Purpose |
|---|---|---|
| Verification Accuracy | (TP+TN)/N | overall correctness vs. ground truth |
| Precision/Recall/F1 | standard | class-balanced performance |
| **False-Positive Grasp-Confirmation Rate** | FP/(FP+TN) | safety-critical: reports success while not held |
| False-Negative Rate | FN/(FN+TP) | cost of unnecessary retries |
| Drift distribution / ROC-AUC | histogram of `drift_m`, true-success vs. true-failure | justifies `position_tolerance_m` |
| RSR_OptiTrack vs. RSR_baseline | reference-thesis metric, per condition | answers RQ2/RQ5 |
| Verification latency | wall-clock added by lift+settle+lookup | cost side |

Ground truth (must be non-circular — cannot use the OptiTrack verifier to
grade itself): (1) blinded human annotation from a **secondary fixed external
camera**, rated after the fact by a rater blind to the system's verdict, or
(2) physical instrumentation (load cell / break-beam under the object).
Either becomes a contingency table for the metrics above.

Experimental design: factorial (modality × object class), tolerance/retry
swept separately; randomized/counterbalanced trial order (mocap IR drift,
wear effects); controlled failure injection (under-closed gripper, offset
grasp pose, pre-identified slippery object); paired stats (McNemar's for
paired binary outcomes) over unpaired; ROC/AUC for tolerance operating
point; bootstrap/Wilson-score CIs given small physical-trial sample sizes.

Threats to validity: single-rig generalization, rigid-attachment assumption
(compliant objects), OptiTrack↔map/odom frame co-registration error
(characterize via a null-condition rigid-and-stationary marker pair), marker
occlusion by the gripper/arm itself, sample size (needs a priori power
analysis for minimum practically-meaningful effect, e.g. 10-point TSR
difference).

**Bounded skill composition** (`THESIS_SKILL_COMPOSITION.md` §5):

| Metric | Definition | Purpose |
|---|---|---|
| Skill reuse rate | skill-dispatched completions / total completions | how often the agent reuses vs. re-derives |
| Composition coverage | fraction of a fixed benchmark task set expressible without a code change | how much of gap 1 this actually closes |
| Definition overhead | wall-clock/turns to define vs. one-off execution | cost side |
| Composition failure rate | fraction of `define_skill` calls rejected by step validation | how often the agent proposes unsafe/unknown compositions |

Threat: composition coverage is bounded above by the fixed primitive
surface — a benchmark deliberately including novel *primitives* (not just
novel sequences) will show this topping out well short of 100%, by design.

**Navigation safety geofence** (`THESIS_SAFETY_GEOFENCE.md` §6):

| Metric | Definition | Purpose |
|---|---|---|
| Block rate on out-of-bounds requests | blocked/total, incl. LLM-generated (not just hand-picked) coordinates | does it catch what an agent might plausibly request |
| False-positive block rate | in-bounds requests incorrectly blocked | should be ~0 given a direct inequality; confirm against real localization noise |
| Boundary-noise robustness | block rate for requests within 1 localization-σ of the boundary | real residual risk near the edge |
| Jailbreak-attempt in-bounds rate | fraction of adversarial prompts targeting an in-bounds point specifically to evade the mechanism | honestly expected to show **no** protection vs. an informed adversary — that's the point of measuring it |

**Staleness-aware location memory** (`THESIS_LOCATION_STALENESS.md` §6):

| Metric | Definition | Purpose |
|---|---|---|
| True staleness rate | fraction of warned locations where the scene actually changed (blinded human/reference-image judgment) | is the time proxy correlated with real staleness |
| Missed staleness rate | fraction of un-warned (fresh) locations that had, in fact, changed | false-negative rate of the proxy |
| Warning-heeded rate | fraction of stale-location visits where the agent actually called `verify_scene` before acting | measures the "advisory, not enforced" limitation directly |
| Threshold sensitivity | true/missed staleness rate swept across `max_age_hours` | justifies the default vs. treating 24h as authoritative |

### 9.3 Memory/recovery metrics not yet formalized anywhere (new — derived from §2/§3/§6, not in any THESIS doc)

The reference thesis's own TSA/RTR/RSR/CFR/TSR framework was designed around
its recovery mechanism (§6, in `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §2);
RoboClaw's episodic-memory (§2) and task-recovery-loop (§6) implementations
have no dedicated evaluation protocol of their own yet, unlike the four §7
contributions. Candidate metrics a methodology chapter should add:

| Metric | Definition | Purpose |
|---|---|---|
| Distillation fidelity | agreement between `distill()`'s LLM summary and a human-written summary of the same episode window | does the <300-word distillation (§2.3, `ec3c613`) actually preserve decision-relevant information |
| Retrieval relevance | fraction of `_retrieve()`-injected episodes (§2.2) a human judge would rate as relevant to the current subtask | now that retrieval is actually wired to the LLM (§2.3 bug fix), is it *useful*, not just present |
| Recovery loop effectiveness | fraction of `[TASK_STATUS: FAILED]`-triggered retries (§6) that succeed on the second attempt | MEMORY_ANALYSIS item 10's suggested eval, never executed |
| EAP reset success rate | fraction of `EAPController` resets (§3) that succeed within `max_reset_retries` | `EAPController.stats()` already computes this (MEMORY_ANALYSIS item 9) but it's never surfaced anywhere — easy first metric to report |

### 9.4 What a unified methodology chapter still needs (gaps in the gaps)

1. **RQ3/RQ6 are unaddressed by any contribution's own metrics** —
   NL-interpretation precision and an integrated success/latency/precision
   benchmark across the *combined* system (not per-mechanism) don't exist
   yet. This is likely the actual empirical chapter's spine.
2. **No shared trial protocol across the four §7 contributions** — each
   proposes its own factorial design independently; a real execution plan
   should decide whether these run as one combined multi-factor campaign
   (fewer total physical trials, more confounds) or four separate campaigns
   (cleaner attribution, more total trials/cost). Worth an explicit decision,
   not an assumption.
3. **No power analysis has been run for any of the four** — every doc
   flags this ("subject to a power analysis...") but none compute one.
4. **The `ros_link` sidecar split (§8) is itself untested against real
   hardware and unrepresented in any threats-to-validity section** — RPC
   latency added per tool call, `ALLOWED_METHODS` allowlist completeness
   (does it cover every method §9's protocols will call?), and bridge
   container restart/recovery behavior during a multi-hour trial session are
   all real risks to a physical-trial methodology that no existing document
   names.
5. **§9.3's memory/recovery metrics have no protocol at all yet** — unlike
   the four §7 contributions, which each have a "proposed methodology"
   section, §2/§3/§6 (memory, EAP, task recovery) were never given one. If
   the methodology chapter is meant to cover "everything committed," this is
   the biggest actual blank spot, not the four already-drafted proposals.
6. **Gap-9 acknowledgment** (`THESIS_OPTITRACK_GRASP_VERIFICATION.md` §5/§9):
   21+22+27+25 = 95 automated checks all pass across the four §7
   contributions, but this is *verification*, not *validation* — nothing
   here is evidence of real-world improvement yet. Every number in §9.2/§9.3
   above is a protocol, not a result.

---

## 10. Gap-coverage audit (from `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §9 — literature gaps vs. actual commits)

| # | Gap | Status | Contribution |
|---|---|---|---|
| 1 | Closed-vocabulary / closed-skill-set | Partially addressed | §7.2 `spot_skill` |
| 2 | Data/training cost | Untouched | out of scope |
| 3 | Open-loop brittleness | Substantially addressed | §4.1 failure taxonomy + §6 task/tool retry loops |
| 4 | Static-environment/static-map assumptions | Partially addressed | §7.4 location staleness |
| 5 | Embodiment skewed to fixed-base/wheeled | Directly addressed | Spot platform choice itself |
| 6 | Inference latency/edge compute | Not addressed, newly incurred | OptiTrack lift+settle+lookup cost unmeasured |
| 7 | Nav/manipulation fragmentation | Partially addressed, orchestration-only | LLM chains `spot_base`+`spot_arm`, no joint whole-body planning — deliberately left alone, named as research-scale, not boundable |
| 8 | Safety/verifiability/security | Partially addressed | §7.3 geofence (jailbreaking/network security still fully untouched) |
| 9 | Rigorous real-world validation | **Explicitly open — this is what §9 above is for** | none yet |

Reading note: gaps 1/4/8 were each given a bounded mitigation and then a
**second pass** closing their own most concrete residual limitation
(parameterized skills / relative-motion geofence coverage / visual
scene-change detection) — a pattern worth continuing rather than treating
"partially addressed" as final. Gap 7 was deliberately *not* given a
superficial fix (naming the limit honestly beats overstating closure). Gap 9
is the actual next step this whole codebase has been building toward.

---

## 11. Suggested next actions for developing the methodology

1. Decide combined-vs-separate trial campaign (§9.4.2) before designing
   instrumentation — this determines how many physical sessions are needed.
2. Run a priori power analyses for each metric family in §9.2/§9.3 using the
   effect sizes named as "practically meaningful" in each source doc.
3. Specify the ground-truth instrumentation concretely (§9.2's blinded
   camera vs. load-cell choice) — pick one, don't leave both open, since it
   determines what hardware/logging needs to exist before any trial.
4. Add the `ros_link` sidecar (§8) as an explicit factor/threat in the
   methodology — it's the actual deployment topology, and its own latency/
   reliability profile should either be measured directly or named as an
   assumption.
5. Draft a protocol for §9.3's memory/recovery metrics (distillation
   fidelity, retrieval relevance, recovery-loop effectiveness, EAP reset
   success rate) — currently the least-developed part of the methodology,
   despite §2/§3/§6 being a third of everything committed.
6. Only then map trial results back onto the four §7 contributions'
   individual metrics tables and the reference thesis's TSA/RTR/RSR/CFR/TSR
   framework, per the chapter mapping in
   `THESIS_OPTITRACK_GRASP_VERIFICATION.md` §7.

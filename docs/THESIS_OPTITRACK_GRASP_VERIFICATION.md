# OptiTrack-Based Grasp Verification in RoboClaw

### Motivation, Design, and a Proposed Evaluation Methodology

*Working notes for incorporation into a thesis on agentic robotics. Written to be
citable and extendable — adjust framing, tense, and person as needed for the final
manuscript.*

---

## 1. Introduction: RoboClaw

**RoboClaw** is an open-source embodied-intelligence agent framework in the
nanobot/OpenClaw lineage: a general-purpose conversational AI agent (chat channels,
tool calling, cron scheduling, persistent memory, MCP support) extended with a
substantial **embodied-robotics subsystem** — arm/hand teleoperation, calibration,
demonstration-dataset curation, LeRobot-based policy training/inference, and native
support for the Boston Dynamics **Spot** mobile manipulator via ROS2.

Architecturally, RoboClaw separates three concerns that are usually conflated in
research-grade robot-LLM integrations:

- **The agent core** (`roboclaw/agent/`) — an `AgentLoop` that consumes chat messages,
  builds LLM context, dispatches tool calls through a `ToolRegistry`, and is
  provider-agnostic (works with any LLM exposed through LiteLLM, OpenAI-compatible
  endpoints, or vendor OAuth flows).
- **The embodied stack** (`roboclaw/embodied/`) — hardware abstraction, a declarative
  per-robot manifest (`spot_manifest.json`), and robot-specific service wrappers
  exposed to the agent as tools.
- **The channel/dashboard layer** (`roboclaw/channels/`, `roboclaw/http/`) — chat
  platform adapters and a FastAPI + SPA dashboard for the full embodied workflow
  (device discovery → calibration → teleop/record → curation → training → inference),
  independent of which robot or which LLM is in use.

For Spot specifically, RoboClaw exposes four tool groups to the agent
(`roboclaw/embodied/spot/tools.py`): `spot_base` (locomotion and Nav2 navigation),
`spot_arm` (a four-phase grasp pipeline — open-vocabulary segmentation via a
Gemini-plus-depth service, Contact-GraspNet grasp-pose generation, cuRobo motion
planning, and execution), `spot_perception` (camera health checks and LLM-based
visual task verification), and `spot_location` (persisted named places). A user (or
another chat participant, since RoboClaw bridges to Telegram, Slack, Discord,
WhatsApp, etc.) can issue a request such as *"go to the kitchen table and bring me
the mug"* in natural language; the agent decomposes it into the appropriate sequence
of tool calls with no fixed command syntax required.

This document concerns one specific, recently added capability of that `spot_arm`
grasp pipeline: **physically grounded grasp verification using OptiTrack motion
capture**, and how it can be evaluated in a scientifically rigorous way.

---

## 2. Foundational Work: Episodic Memory and Recovery in Embodied Agents

RoboClaw's failure-detection and recovery design for Spot is a direct software
implementation of the architecture proposed in a Master's thesis at the Chair of
Intelligence in Quality Sensing (WZL), RWTH Aachen University:

> A. Deshmukh, *"Architectural Adaptation of Embodied AI Frameworks with Episodic
> Memory and Recovery Mechanisms for Orchestrating Robotic Task Sequences in
> Flexible Assembly Automation,"* Master Thesis, RWTH Aachen University, supervised
> by L. M. Pinheiro de Souza, examined by Prof. Dr.-Ing. R. Schmitt, Aachen, 2026.

That thesis (hereafter *the reference thesis*) proposes and evaluates, in Isaac Sim
simulation on a Kinova Gen3 arm and a Kairos AB mobile robot, a two-layer failure
handling design (§3.6, §4.4 of the reference thesis):

1. **Tool-level retry** — if a single tool call fails, the agent retries it once,
   returning to a safe home pose first; a second failure aborts the current task.
2. **Task-level retry** — an external monitoring loop inspects the agent's final
   response for a structured failure marker. If present, it reinvokes the agent once
   more with the prior failure injected as context, capping total task attempts at
   two before escalating to a human.

It also introduces a **visual verification step** (§3.6.1): because tool-level
success (a ROS2 service returning `true`) does not imply task-level success (the
object may have slipped after a reported-successful grasp), a captured scene image is
handed to an LLM to visually judge whether the intended outcome was actually
achieved.

The reference thesis defines its evaluation around five quantitative metrics
(§5.3.2), which this document adopts and extends in §6:

| Metric | Definition |
|---|---|
| **TSA** — Tool Selection Accuracy | *N*<sub>correct</sub> / *N*<sub>expected</sub> |
| **RTR** — Recovery Trigger Rate | *N*<sub>triggered</sub> / *N*<sub>failures</sub> |
| **RSR** — Recovery Success Rate | *N*<sub>recovered</sub> / *N*<sub>failures</sub> |
| **CFR** — Catastrophic Failure Rate | *N*<sub>catastrophic</sub> / *N*<sub>tasks</sub> |
| **TSR** — Task Success Rate | *N*<sub>success</sub> / *N*<sub>tasks</sub> |

Critically, the reference thesis explicitly flags two open points that this
contribution addresses directly. Under **Limitations** (§7.2):

> "All evaluations were conducted in a controlled simulation environment. Deployment
> in real-world settings is expected to introduce additional challenges, including
> varying lighting conditions, sensor noise, hardware constraints, and imperfect
> perception."

And under **Future Research Directions** (§7.3), the final listed direction:

> "Integration of advanced grasp planning frameworks and learning-based grasp
> prediction models to enable adaptive manipulation strategies [...] and to provide
> **richer feedback signals for memory-driven recovery mechanisms**."

RoboClaw's Spot integration already diverges from the reference thesis in platform
(Spot instead of Kinova/Kairos AB), grasp stack (cuRobo instead of MoveIt 2, plus an
open-vocabulary Gemini-based segmentation phase not present in the original), and
deployment target (a real ROS2-driven robot rather than Isaac Sim). The contribution
described below closes the second gap quoted above directly: it is a genuinely new,
non-visual, physically grounded feedback signal for the recovery mechanism —
something neither the reference thesis nor RoboClaw's pre-existing Spot pipeline had.

---

## 3. RoboClaw's Spot Subsystem Prior to This Contribution

Before this work, `spot_arm(full_grasp_pipeline)` executed four phases in sequence
(`roboclaw/embodied/spot/service.py`):

```
segment_object   → Gemini + depth → segmented point cloud
generate_grasps  → Contact-GraspNet → candidate grasp poses
plan_trajectory  → cuRobo → collision-free target pose
execute_grasp    → arm motion + gripper close/open
```

Every phase returns a structured JSON result tagged with one of nine
`FailureCategory` values (`roboclaw/embodied/spot/failures.py`) — `planning`,
`grasp`, `place`, `segmentation`, `image_capture`, `grasp_processing`, `timeout`,
`out_of_bounds`, `task_incomplete` — mirroring the failure taxonomy needed by the
reference thesis's recovery layer. On top of that:

- `AgentLoop._maybe_retry_failed_task()` implements the reference thesis's
  task-level retry: one additional full attempt with failure context, capped at two
  total attempts.
- `spot_perception(action=verify_scene)` implements the reference thesis's visual
  verification step: a hand-camera frame plus a text prompt telling the LLM to judge
  the *physical* outcome, not just the reported tool status.
- An **EAP (Error Auto-recovery Procedure)** resets the scene autonomously between
  dataset-recording episodes (a related but distinct concern — data collection, not
  live task recovery).

What was *not* present before this contribution: any signal about grasp success that
did not ultimately route through either (a) a ROS2 service returning `success: true`
(which says nothing about whether the object is physically held) or (b) an LLM
judging a 2D camera frame (which inherits every limitation of vision-based
perception — occlusion by the gripper itself during the grasp, lighting, the
VLM's own judgment error rate).

---

## 4. Contribution: Rigid Co-Motion Grasp Verification via OptiTrack

### 4.1 Core idea

The author's key insight — and the design decision made explicitly over the
alternatives considered (see §4.3) — is to exploit motion-capture markers already
mounted, for this rig, on the gripper and on the target object, as an independent,
non-visual ground-truth channel for a narrow but critical question: *is the object
currently moving rigidly with the gripper?*

Two rigid bodies that are genuinely attached to one another maintain an
(approximately) constant relative transform even while one of them moves. So:

```
1. read   T(gripper → object)                     before a lift        (T0)
2. move   the arm to its carry pose (a real, commanded lift)
3. read   T(gripper → object) again                after the lift      (T1)
4. drift = ‖T1 − T0‖

   drift ≤ tolerance  →  rigid co-motion   →  grasp confirmed
   drift >  tolerance  →  object stayed behind → FailureCategory.GRASP
```

If the object never left the table, was never actually grasped, or slipped free
during the lift, its position in the gripper's own reference frame changes by
approximately however far the gripper travelled — a signal that is independent of
camera occlusion, lighting, and VLM judgment quality, and that directly answers the
reference thesis's call for "richer feedback signals for memory-driven recovery
mechanisms."

### 4.2 Architecture

| Component | File | Role |
|---|---|---|
| `OptiTrackConfig` | `roboclaw/embodied/spot/optitrack.py` | Frame names + thresholds, loaded from the robot manifest; `ready` only once both frames are actually populated. |
| `GraspCoMotionVerifier` | `roboclaw/embodied/spot/optitrack.py` | Pure tf2-lookup + drift computation — the rigid co-motion check itself, independently testable without any ROS2 node. |
| `SpotService.verify_grasp_optitrack()` | `roboclaw/embodied/spot/service.py` | Wires the verifier to a live `tf2_ros` buffer, drives the carry-lift motion, reports a structured JSON result (status, drift, tolerance, failure category). |
| `SpotArmTool.full_grasp_pipeline` retry loop | `roboclaw/embodied/spot/tools.py` | On verification failure, resets the arm (open gripper, return home) and **restarts the whole pipeline from `segment_object`** — the object may have shifted — bounded by `max_pipeline_retries`. |
| `spot.optitrack` manifest block | `spot_manifest.json` (×2 copies) | `enabled`, `gripper_frame`, `object_frame`, `base_frame` (reserved), `position_tolerance_m`, `settle_time_s`, `lookup_timeout_s`, `max_pipeline_retries`. Blank frame names (the default) skip the feature silently — fully opt-in, zero behavioral change when unconfigured. |

### 4.3 Design decisions and their alternatives

Two decisions were made explicitly, weighing genuine trade-offs rather than defaulting
to the first workable option — this is presented here because it is the part of the
contribution most defensible as a *design contribution* in its own right, not just an
implementation detail:

**Verification signal.** Three candidate heuristics were considered: (a) an object
height threshold after lift, (b) a simple gripper–object distance threshold, and
(c) rigid co-motion of the relative transform. (a) requires a hand-tuned,
scene-specific table-height constant and breaks for angled grasps; (b) produces false
positives when an object is merely adjacent to the gripper without being held.
**Rigid co-motion (c) was selected** as the only one of the three that is invariant to
marker placement, object geometry, and scene geometry, at the cost of requiring an
actual commanded motion (the carry lift) to distinguish "held" from "merely nearby."

**Retry scope on verification failure.** Given a failed verification, the pipeline
could (a) attempt a narrow regrasp using the object's last-known pose, (b) restart
the entire four-phase pipeline from `segment_object`, or (c) not retry locally at all
and defer entirely to the reference thesis's one-shot task-level retry. **(b) was
selected**: a failed co-motion check gives no guarantee the object is still where
vision last placed it (it may have been displaced by the failed attempt itself), so
re-segmenting is the only option consistent with the ground-truth signal actually
available. This is a stronger, hardware-validated retry policy than either the
reference thesis's or RoboClaw's pre-existing task-level retry, both of which retry
blind to the object's actual physical state.

### 4.4 Complementarity, not replacement

This mechanism does not replace `spot_perception(verify_scene)` — it is an
independent modality operating on an orthogonal failure mode. Vision-based
verification can judge things motion capture cannot (is this the *correct* object;
was it placed in the *correct* location); motion capture can confirm things vision
cannot reliably see (a firm grip versus a grip about to slip, especially when the
gripper occludes the camera's own view of the contact point during the grasp). Using
both is expected to reduce the *common-mode failure* risk of relying on a single
perception channel for a safety-relevant judgment — this is itself a testable claim,
addressed in the methodology below.

---

## 5. Software Verification Performed (Distinct from Empirical Validation)

Before any hardware trial, it is important to separate **verification** ("was the
software built correctly?") from **validation** ("does it achieve its intended
purpose in the real world?") — a standard distinction in robotics engineering that is
worth stating explicitly in a thesis methods section. Only the former has been
completed so far; §6 proposes the latter.

Twenty-one automated checks were built across three independent layers:

1. **Tool-level retry logic** (`test_tools.py`, mocked `SpotService`) — 4 tests
   confirming the bounded-retry control flow in `full_grasp_pipeline` behaves
   correctly (disabled by default, confirms success, retries on failure, exhausts
   retries and reports final failure) without depending on the verifier's internals.
2. **Verifier logic against a simulated `/tf` feed** (`test_optitrack.py`) — 12 checks
   stubbing `rclpy`/`tf2_ros` so the *real* `verify_grasp_optitrack()` method executes
   (not a hand-written reimplementation), against a `MockTfBuffer`. This layer caught
   a genuine defect: calling the method while OptiTrack was unconfigured crashed with
   an unhandled `AttributeError` instead of the structured error every sibling
   precondition check in the codebase returns — fixed as a direct result of writing
   this test.
3. **Real-ROS2 integration** (`test_optitrack_ros.py`) — 5 checks against an actual
   `rclpy` node, a real `tf2_ros.Buffer`/`TransformListener`, and a
   `TransformBroadcaster` streaming synthetic gripper/object transforms at 50 Hz (the
   rate a real OptiTrack bridge would use). This layer surfaced a genuine `tf2`
   mechanic worth recording for the thesis's methodology section: a **single one-shot
   transform sample is provably insufficient** for a "latest" (`Time()`) lookup — tf2
   raises `ExtrapolationException`, since at least two samples are required to
   establish that a query is not extrapolating into the future. The verifier already
   handled this exception correctly; the finding validated that streaming
   continuously (as any real bridge does) is a *necessary condition* for this
   mechanism to function, not merely a performance nicety.

All three layers pass in the current implementation. None of them constitute
evidence that the mechanism improves real-world grasp-recovery outcomes — that
requires the physical-robot evaluation proposed next.

---

## 6. Proposed Scientific Evaluation Methodology

### 6.1 Research questions

#### Principal research question
- How can a Large Language Model (LLM)-based system serve as an interpretation and planning layer to enable a human operator to control a mobile manipulator robot via natural language commands, specifically for the execution of complex autonomous missions in real-world environments?

#### Secondary research questions
- RQ1 - **State of Art**: What are the current architectures, frameworks, and approaches proposed in recent literature for integrating LLMs into the human-robot interaction (HRI) of mobile manipulators, and what are the existing research gaps in this field?
- RQ2 - **System Achitecture**: How should a software architecture be structured to integrate an LLM with the intermediate control layers, ensuring the effective decomposition of high-level human commands into low-level executable tasks?
- RQ3 - **Natural language interface**: To what degree of precision and robustness can an LLM interpret natural language commands and translate them into actionable instructions for a robot during real-world missions?
- RQ4 - **Navigation and Planning**: To what extent are the LLM-generated instructions sufficient to support autonomous navigation and trajectory planning in real environments containing obstacles and spatial constraints?
- RQ5 - **Physical Manipulation**: How does the integration of an LLM into the human-robot control loop support physical manipulation tasks, and what is its impact on the performance of operations such as grasping and pick-and-place?
- RQ6 - **Experimental Validation**: What is the overall performance of the developed system in real-world scenarios, considering metrics such as mission success rates, response latency, manipulation precision, and the accuracy of command interpretation?

#### Criterias of inclusion
- IC1 - **Topic relevance**: Studies addressing LLMs as a control or planning layer for human-robot interaction in mobile manipulator platforms;
- IC2 - **Mobile manipulation plataform**: Studies involving mobile robotic platforms with navigation and/or manipulation capabilities;
- IC3 - **Human robot interaction**: Studies where a human operator actively issues commands or instructions to the robot via natural language.
- IC4 - **Pioneering works**: Studies presenting new architectures, frameworks, or experimental results in the field of LLM-based robot control.
#### Criterias of exclusion
- EC1 - **No LLM involvement**: Studies where the LLM is not a primary component of the human-robot control loop, including systems based solely on rule-based approaches, classical NLP, or non-generative AI;
- EC2 - **No robotics involvement**: Studies focused exclusively on virtual assistants, chatbots, dialogue systems with no robotic platform involved;
- EC3 - **No human control layer**: Studies focused exclusively on fully autonomous systems, where no human operator is present in the control chain;
- EC4 - **Irrelevant platform**: Studies involving robotic platforms without a mobile base, such as fixed industrial manipulators, aerial vehicles (UAVs), or underwater robots;
- EC5 - **Insufficient methodological detail**: Studies not presenting a satisfactory technical or experimental assessment;
- EC6 - **Duplicate publications**: Only the most complete and recent version was considered.

### 6.2 Independent variables

| Factor | Levels |
|---|---|
| Verification modality | none (tool-status only) · visual only (`verify_scene`) · OptiTrack only · combined |
| `position_tolerance_m` | swept, e.g. {0.01, 0.02, 0.03, 0.05, 0.08} m |
| Object class | rigid/compact · irregular/elongated · compliant or deformable (expected to violate the rigid-marker assumption — see §6.6) |
| Retry policy | none · regrasp-only · full pipeline restart (§4.3) |
| `max_pipeline_retries` | {0, 1, 2, 3} |

### 6.3 Dependent variables and metrics

In addition to the reference thesis's TSA / RTR / RSR / CFR / TSR (§2), this
contribution requires metrics specific to a *verification* mechanism, since RSR/CFR
alone conflate "did the agent retry" with "was the verification signal itself
correct":

| Metric | Definition | Purpose |
|---|---|---|
| Verification Accuracy | (TP + TN) / N trials | Overall correctness against ground truth |
| Verification Precision / Recall / F1 | standard | Class-balanced performance, since "grasp succeeded" and "grasp failed" are unlikely to be equally frequent |
| **False-Positive Grasp-Confirmation Rate** | FP / (FP + TN) | *Safety-critical*: the rate at which the system reports success while the object is not held |
| False-Negative Rate | FN / (FN + TP) | Cost metric: unnecessary retries triggered on an actually-successful grasp |
| Drift distribution (true-success vs. true-failure) | histogram / ROC-AUC of `drift_m` | Justifies (or revises) the chosen `position_tolerance_m` operating point |
| RSR<sub>OptiTrack</sub> vs. RSR<sub>baseline</sub> | as defined in §2, computed per condition | Directly answers RQ2 |
| Verification latency | wall-clock time added per grasp attempt by the lift + settle + lookup sequence | Answers the cost side of RQ2 |

### 6.4 Avoiding circularity in ground truth

A methodological point that must be made explicit: **the OptiTrack signal under test
cannot be used as its own ground truth.** Evaluating "is the OptiTrack verifier
correct?" using the OptiTrack verifier's own output is circular. Two independent
ground-truth protocols are proposed, either of which is standard in manipulation
benchmarking:

1. **Blinded human annotation.** A secondary, fixed external camera (not the hand
   camera the agent itself uses) records every trial. A human rater, blind to the
   system's own verdict, labels each trial success/failure after the fact.
2. **Physical instrumentation.** A load cell or a break-beam/weight-triggered switch
   under the object's resting position provides an independent, low-latency,
   non-visual ground-truth signal of whether the object left the surface — arguably
   the more rigorous option, since it is itself immune to the same failure modes
   (occlusion, lighting) as camera-based grading.

Either protocol should also be used to construct a **contingency table** against
which Verification Accuracy, Precision/Recall, and the false-positive/false-negative
rates above are computed.

### 6.5 Experimental design

- **Factorial design**: verification modality × object class, with tolerance and
  retry-policy as separate, dedicated sweep experiments (varying one factor while
  holding others at their default to keep the primary comparison interpretable).
- **Repetitions**: a fixed number of trials per condition (the reference thesis used
  small per-condition counts, e.g. 10 trials per model for its memory-distillation
  comparison — a similar order of magnitude is a reasonable starting point here,
  subject to a power analysis for the effect size of interest).
- **Trial order**: randomized/counterbalanced across conditions to control for
  time-of-day drift in the mocap volume (marker occlusion patterns, ambient IR
  interference) and for any learning/wear effects on the physical setup.
- **Controlled failure injection**: to obtain trials with a *known* ground-truth
  label without waiting for organic failures, deliberately induce failures with known
  causes — e.g., command an under-closed gripper aperture, offset the commanded grasp
  pose by a known amount, or use a pre-identified slippery object — mirroring the
  reference thesis's own approach of "deliberately induced failures" for its recovery
  experiments (§5.4.3).
- **Statistical analysis**: paired comparisons across verification-modality
  conditions applied to the *same* trials (e.g. McNemar's test for paired binary
  outcomes) are preferable to unpaired comparisons, since they control for
  trial-to-trial variation in grasp difficulty. For the tolerance sweep, a
  ROC/AUC analysis of drift-vs-ground-truth directly yields a principled operating
  point rather than an arbitrarily chosen one. Proportion-based metrics (RSR, CFR,
  TSR, the new verification-accuracy metrics) should be reported with bootstrap or
  Wilson-score confidence intervals given the necessarily modest sample sizes typical
  of physical robot trials.

### 6.6 Threats to validity

- **Single-rig generalization.** Results are specific to one Spot unit, one gripper,
  one mocap volume, and the marker placements used; replication on a second physical
  setup would strengthen external validity.
- **Rigid-attachment assumption.** The core mechanism assumes the object marker
  itself does not move relative to the object once grasped, and that the object does
  not deform. Compliant or articulated objects are a known threat and should be an
  explicit, separately reported condition (Object class factor, §6.2), not silently
  excluded.
- **Frame registration.** The OptiTrack world frame and the robot's own `map`/`odom`
  frame must be accurately co-registered (directly, or transitively via the tf tree);
  any static calibration error propagates into every drift measurement and should be
  characterized (e.g., by measuring drift on a marker pair known to be truly rigid
  and stationary, as a null-condition baseline).
- **Marker occlusion by the gripper/arm itself.** A structural risk specific to this
  approach — worth a dedicated condition in the experimental matrix rather than an
  assumption that it "usually doesn't happen."
- **Sample size.** Physical trials are expensive; the proposed design should be
  paired with an a priori power analysis for the minimum detectable effect size
  considered practically meaningful (e.g., a 10-point difference in Task Success
  Rate), rather than an arbitrary trial count.

---

## 7. Suggested Mapping onto a Thesis Chapter Structure

Following the reference thesis's own chapter organization as a template:

| Reference thesis chapter | Corresponding content here |
|---|---|
| Ch. 2 — Fundamentals / Research Gap | §2–§3 of this document: recap the reference architecture and state the "richer feedback signal" gap explicitly as the research gap this work fills |
| Ch. 3 — Conceptual Design | §4.1–§4.4: the rigid co-motion principle, and the two explicit design decisions with their rejected alternatives |
| Ch. 4 — Implementation | §4.2 (architecture table), plus the actual source under `roboclaw/embodied/spot/optitrack.py` and `service.py` |
| Ch. 5 — Evaluation Methodology / Experimental Procedure | §6 of this document in full |
| Ch. 6 — Results and Discussion | *(not yet run — §6 is the protocol to execute)* |
| Ch. 7 — Conclusion, Limitations, Future Work | §6.6 (threats to validity) as the Limitations section; candidate future work includes extending the same co-motion principle to place operations (not just grasps), and to multi-object disambiguation when several markers are visible simultaneously |

---

## 8. Summary of Contributions

1. Identified that neither tool-status booleans nor LLM-based visual verification
   provide an independent, physically grounded signal for grasp success — a gap
   explicitly named as future work in the reference thesis (§7.3) — and designed a
   motion-capture-based mechanism to fill it.
2. Selected **rigid co-motion** as the verification principle over two simpler
   alternatives (height threshold, distance threshold), and **full pipeline restart**
   as the retry policy over narrower regrasp-only retry, in both cases based on an
   explicit trade-off analysis rather than the first workable option (§4.3).
3. Designed and implemented the mechanism as a fully opt-in extension
   (`OptiTrackConfig.ready`), with zero behavioral change to the existing pipeline
   when unconfigured — a deliberate compatibility constraint, not an afterthought.
4. Built and executed a three-layer automated test strategy (mocked unit tests,
   tool-level retry-loop tests, and real-`rclpy`/`tf2_ros` integration tests), which
   caught and fixed one real defect and empirically confirmed a `tf2` semantics
   requirement (continuous streaming) relevant to any future mocap integration in
   this codebase.
5. Proposed a scientifically rigorous evaluation methodology (§6) extending the
   reference thesis's own metrics framework (TSA/RTR/RSR/CFR/TSR) with metrics
   specific to a verification mechanism (accuracy, precision/recall, false-positive
   grasp-confirmation rate, ROC-based threshold justification), and an explicit,
   non-circular ground-truth protocol — ready to execute as the empirical chapter of
   a thesis.

---

## 9. Positioning Within the Broader Literature Gap Analysis

Synthesizing the limitations that the surveyed literature reports about its own
predecessors (RQ1, §6.1) yields nine recurring open problems. This section audits
RoboClaw's actual implementation history — specifically the commits authored under
this contribution's Spot integration work — against each one, to state honestly
which are addressed, which are partially mitigated, and which remain open. This
kind of audit is itself part of the "rigorous validation" this document argues for:
claims of contribution should be checked against the code, not asserted from the
design intent alone.

| # | Gap | Status | Evidence |
|---|---|---|---|
| 1 | **Generalization / closed-vocabulary, closed-skill-set limits** — dependence on a pre-enumerated skill, object, or predicate library | **Partially addressed** — see `THESIS_SKILL_COMPOSITION.md` | `spot_skill` (`skill_library.py`, `skill_tool.py`) lets the agent define, name, and reuse compositions of the already-existing primitive actions at runtime, without a code change — bounded to the already-validated action set, deliberately short of full code generation (safety trade-off, see that document §3.3). Skills are now call-time parameterized (`{name}` placeholders resolved from `run_skill(params=...)`, §3.5 of that document), so one definition serves many concrete targets. The underlying *primitive* vocabulary itself is still fixed in code. |
| 2 | **Data and training cost** | **Untouched** | No commit in this contribution touches `data/curation/` or the LeRobot (`engine/`) training path. Addressed elsewhere in the repo, not by this work. |
| 3 | **Open-loop brittleness** | **Substantially addressed** | `failures.py` (9-category taxonomy), `AgentLoop._maybe_retry_failed_task` (task-level retry with failure-context reinjection), `SpotArmTool._attempt_grasp` (tool-level retry with return-to-home), `spot_perception(verify_scene)` + `verify_grasp_optitrack()` (two independent, non-boolean verification signals — visual and physical). Escalation after exhausted retries is prompt-instructed, not a structured/verifiable mechanism — a soft implementation of the human-in-the-loop step, not a closed item. |
| 4 | **Static-environment / static-map assumptions** | **Partially addressed** — see `THESIS_LOCATION_STALENESS.md` | `StalenessPolicy` (`location_staleness.py`) tracks a `last_verified_at` clock per saved location. `go_to_location` mechanically warns (not blocks) when a location hasn't been reconfirmed within a configured window, directing the agent to `spot_perception(verify_scene)` and a new `confirm_location` action. A new `check_scene` action (§4.1 of that document) adds a real visual signal — a stored reference photo vs. the current camera frame, LLM-judged — rather than relying on the time-based proxy alone. Advisory, not enforced — nothing prevents the agent from ignoring either signal (see that document §4). |
| 5 | **Embodiment scope skewed toward fixed-base/wheeled platforms** | **Directly addressed** | This contribution's entire platform target is Boston Dynamics Spot, a legged mobile manipulator — the gap the literature synthesis names as "of direct relevance to this thesis's target platform." |
| 6 | **Inference latency / edge compute cost** | **Not addressed; newly incurred, not yet measured** | No quantization or on-device optimization. `verify_grasp_optitrack()` adds real wall-clock cost (commanded lift + `settle_time_s` + tf lookup); §6.3's "Verification latency" metric is explicitly listed as unmeasured, not solved. |
| 7 | **Fragmentation between navigation and manipulation** | **Partially addressed, orchestration-level only** | The agent chains `spot_base` (Nav2) and `spot_arm` calls from a single natural-language request, bridging fragmentation at the LLM-planning layer. Underneath, navigation and manipulation remain separate services with no joint whole-body planning — masked, not architecturally resolved. |
| 8 | **Safety, verifiability, security** | **Partially addressed** — see `THESIS_SAFETY_GEOFENCE.md` | A mechanically-enforced navigation geofence (`safety_guard.py`) blocks out-of-bounds `navigate_to_pose` calls *and* relative base moves (`move_forward/backward/left/right`, §3.5 of that document — via a new `SpotService.get_current_pose()` and pure `project_local_displacement()`) inside `SpotService` itself — below the agent layer, not bypassable by prompt engineering — and is inherited automatically by `spot_location` and `spot_skill` compositions. Narrow scope: arm motion remains bounded only implicitly (cuRobo kinematics), and jailbreaking/network-layer security remain fully untouched (see that document §4). |
| 9 | **Rigorous real-world validation / genuinely agentic autonomy** | **Explicitly acknowledged as open** | §5 draws exactly this verification-vs-validation distinction: 21 automated tests all pass, but constitute no evidence the mechanism improves real-world outcomes. §6 is a *proposed*, not yet executed, methodology. |

**Reading of the table for the thesis narrative:** this contribution's commits
cluster almost entirely on gap 3 (closed-loop recovery) and, by platform choice,
gap 5 (legged mobile manipulation) — consistent with §2's framing of the
contribution as filling the reference thesis's "richer feedback signal" gap. Gaps
1, 8, and 4 were subsequently given bounded, partial mitigations
(`THESIS_SKILL_COMPOSITION.md`, `THESIS_SAFETY_GEOFENCE.md`,
`THESIS_LOCATION_STALENESS.md`), each of which was then revisited a second time to
close its own most concrete residual limitation — parameterized skills (§3.5 of
the skill-composition document), relative-motion geofence coverage (§3.5 of the
safety-geofence document), and visual scene-change detection (§4.1 of the
location-staleness document) — rather than treating "partially addressed" as a
final resting state. Gaps 1 and 8 compose with each other without either being
designed to (§3.4 of the safety-geofence document); gap 4's mitigation
deliberately does *not* follow the same hard-enforcement pattern as gap 8's, and
says so explicitly (§3.3 of the location-staleness document) — a useful contrast
for the thesis narrative: the "enforce at the lowest shared layer" principle from
gap 8 generalizes to *where* a check should live, but not to *whether* it should
block, which depends on whether blocking is actually the correct response to the
risk in question — reinforced by gap 8's own second pass, which deliberately
applies fail-*open* (config layer) and fail-*closed* (verification-availability
layer) in the same file for two situations that only look similar on the surface
(§3.5 of that document). Gap 7 (nav/manipulation fragmentation) was deliberately
left alone rather than given a superficial partial fix, since its residual gap —
no joint whole-body planning — is a research-scale redesign, not a boundable
module; naming that limit honestly is preferable to a partial mitigation that
would overstate what was closed. Gaps 2 and 6 are legitimately out of scope for
this chapter and should be named as such in Ch. 7 (Future Work) rather than left
silently unaddressed. Gap 9 is the
acknowledged next step — §6 is that protocol, not yet run.

---

## Implementation note

The software described in §4–§5 was implemented and tested through AI-assisted
pair-programming (Claude Code) under the author's direction: the motivating gap, the
choice of rigid co-motion over the alternatives in §4.3, and the choice of
full-pipeline-restart as the retry policy were the author's explicit design
decisions, made in response to structured trade-off questions; the resulting code,
tests, and this document's drafting were produced collaboratively. Disclose this
per your institution's AI-usage policy.

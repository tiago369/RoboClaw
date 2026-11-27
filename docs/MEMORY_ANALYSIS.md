# RoboClaw memory & recovery vs. the RWTH Aachen thesis design

Reference: `main.md` — Abhishek Deshmukh, *"Architectural Adaptation of Embodied
AI Frameworks with Episodic Memory and Recovery Mechanisms for Orchestrating
Robotic Task Sequences in Flexible Assembly Automation"* (RWTH Aachen Master
Thesis, supervised by Lucas Manassés Pinheiro de Souza). Note: the thesis
describes an **independent LangChain/ROS2-Humble/Isaac-Sim/Kinova-Gen3**
implementation, not RoboClaw itself — it is a design/evaluation reference,
not RoboClaw's own spec. The shared supervisor and topic (episodic memory +
recovery for embodied agents) is almost certainly why RoboClaw's own Spot
code exists, but the two codebases are not the same system.

## Summary verdict

**Episodic memory: NOT superior — better raw technology, broken plumbing.**
RoboClaw's storage layer (SQLite + real sentence-transformer embeddings) is
more sophisticated than the thesis's flat-JSON-file approach. But the actual
data path is broken in three places (below), so almost none of that
sophistication reaches the agent. The thesis's simpler design is fully wired
end-to-end (record → summarize → distill → inject); RoboClaw's fancier
design mostly isn't.

**Recovery: not comparable — RoboClaw doesn't actually have this yet.**
RoboClaw's `eap.py` ("EAP") is a well-built, tested mechanism, but it solves
a different problem: automating the reset-between-episodes step during
LeRobot **data-collection recording sessions**. The thesis's "recovery
mechanism" is about the **agent recovering from a failed user-requested
task** during live operation (retry the tool, retry the whole task, ask the
user when both fail). RoboClaw has no equivalent of that live-task recovery
loop at all — not a worse version of it, an absent one.

---

## Episodic memory: thesis design vs. implementation

| Thesis capability (main.md) | RoboClaw reality | Verdict |
|---|---|---|
| Episode Recorder captures every tool call, args, output, timestamps, final response per query (§4.3.1, L4207-4227) | `Episode` dataclass only stores `subtask`, `outcome`, `env_state`, `attempt` (`roboclaw/roboclaw_memory/roboclaw_memory/store.py:24-36`) — no tool-call sequence, no args/output trace, no final response text | Thinner schema |
| Episode Summarizer consolidates all sessions into `memory.json`: world_state, procedures (tool_sequence + avg duration), recent_episodes, stats, **prunes trivial episodes** (§3.5.2/§4.3.2, L3691-3705, L4239-4247) | `RoboClawMemory.consolidate()` computes comparable stats (success/fail/recovered counts, success_rate, problematic_subtasks) — **but is never called anywhere in production code** (verified: zero call sites outside tests) | Dead code |
| Memory Distiller: LLM reads consolidated memory (capped at 15 episodes), produces <300-word natural-language summary injected into system prompt at launch (§3.5.2/§4.3.2, L3717-3747, empirically justified: raw JSON caused "substantial information loss") | `ContextBuilder.build_system_prompt()` injects the **5 most recent raw episodes verbatim** via `Episode.to_context_string()` — a structured one-liner (`roboclaw/agent/context.py:42-48`) — no summarization, no distillation, no LLM pass | This is exactly the naive approach the thesis tested and rejected |
| Retrieval is relevance-based (semantic embeddings in RoboClaw's own case) | `EpisodeStore.search()` does real cosine-similarity search over `sentence-transformers/all-MiniLM-L6-v2` embeddings (`store.py:87-98`) — genuinely more capable than the thesis's approach (which has no vector search at all) — **but it's only reachable from `_SpotTool._retrieve()` (`roboclaw/embodied/spot/tools.py`), whose return value is discarded and never used** (see Critical Bug below). Context injection instead uses plain recency (`get_recent(limit=5)`, `context.py:43`) | Best capability in the codebase, wired to nothing |
| Memory retrieval kept fully offline from the real-time reasoning loop (§4.3.3, L4329-4333) | Matches in spirit — recency-based injection happens at prompt-build time, not mid-task | Comparable |
| Named-location memory for navigation (analogous to thesis's Nav2 pose management, §4.1.1) | `roboclaw/embodied/spot/location_memory.py` — simple, functional JSON store, saves/gets/deletes named `(x, y, yaw)` poses | Comparable, fine as-is |

### Critical bug found: retrieval result is discarded

`roboclaw/embodied/spot/tools.py`, `_SpotTool._retrieve()`:
```python
def _retrieve(self, action: str, kwargs: dict) -> None:
    if self._mem is None:
        return
    query = f"{action} {' '.join(str(v) for v in kwargs.values())}"
    self._mem.retrieve(query, top_k=3, as_context_string=True)   # <- return value unused
```
This is called at the top of every Spot tool's `execute()`. It runs a real
embedding search (paying the compute cost) and then throws the result away —
it's never appended to the tool's response, never logged, never surfaces to
the LLM. Semantically, this line does nothing except waste a DB + embedding
query on every single tool call. This is the single biggest gap between "the
tech exists" and "the tech works."

---

## Recovery mechanism: thesis design vs. implementation

| Thesis capability (main.md) | RoboClaw reality | Verdict |
|---|---|---|
| Every tool returns explicit `success: bool` + descriptive error (§3.6.1/§4.4.1) | Matches: every `SpotService` method returns `{"status": "ok"/"error", "error": "..."}` JSON | Comparable |
| 9 named failure taxonomies (planning, grasp, place, segmentation, image-capture, grasp-processing, timeout, out-of-bounds, task-incomplete) with tailored messages (§4.4.1, L4351-4374) | No taxonomy — each `SpotService` method has its own ad-hoc Portuguese error string, not categorized | Missing |
| Tool-level: system-prompt-instructed retry once, return to home pose before retry, abort after 2nd failure (§3.6.2/§4.4.2, L3827-3837, L4383-4395) | **No equivalent exists.** No system-prompt instruction found for this pattern (`roboclaw/agent/context.py` has no retry/home-pose policy text); no code-level retry wrapper around Spot tool calls | Absent |
| Task-level: external monitoring loop outside the LLM, detects a reported task failure, reinvokes the agent for the same query with failure context, one additional full attempt (§3.6.2/§4.4.2, L3809-3821, L4397-4403) | **No equivalent exists** anywhere in `agent/loop.py` or `cli/commands.py` | Absent |
| Human-in-the-loop escalation after 2 full-task failures: natural-language failure explanation, asks user to retry or move on, explicitly warns that retry must be state-aware (§3.6.2/§4.4.3, L4417-4445) | **No equivalent exists** | Absent |
| Visual/task-level verification beyond tool success (VLM checks the scene image to confirm the *task*, not just each tool, actually succeeded — §3.6.1, L3801-3807) | **No equivalent exists.** Spot's `SpotPerceptionTool.camera_status` only checks stream *availability*, not task outcome | Absent |
| `EAPController` / `eap.py`: retries a **reset policy** up to `max_reset_retries` times during LeRobot dataset recording, escalates to human after exhausting retries, logs each attempt into episodic memory (`roboclaw/embodied/service/session/eap.py`) | This is a real, solid, tested mechanism (`test_eap.py`) — but for a **different problem**: automating "reset the environment" between demo episodes while collecting training data, not recovering from a failed live agent task | Good code, wrong problem for this comparison |

### Design-consistency note

The thesis's own conclusion (§7.1, L5111-5127) is explicit: *"episodic memory
is not essential for recovery mechanisms... recovery should rely on
real-time execution feedback rather than historical recall; memory is more
suited to context enrichment than control logic; separating both components
into independent modules improves modularity and maintainability."*
RoboClaw's `EAPController._store_episode()` stores every reset attempt into
the *same* `RoboClawMemory` episode store used for Spot task episodes, with
no `kind`/`type` discriminator distinguishing "data-collection reset" from
"agent task attempt." If/when episodic retrieval is actually wired up (see
Critical Bug above), this will silently pollute task-relevant retrieval with
unrelated recording-session noise — worth fixing before the retrieval path
is fixed, not after.

---

## Things that need to be improved

Ordered by impact; each is independently actionable.

1. **Fix `_SpotTool._retrieve()` to actually use its result.** Either append
   the retrieved context string to the tool's own response so the LLM sees
   it, or remove the call entirely if it's genuinely not wanted — right now
   it silently burns an embedding query per tool call for zero effect.
   File: `roboclaw/embodied/spot/tools.py`.

2. **Build a live-agent task-failure recovery loop.** This doesn't exist at
   all today. Follow the thesis's proven, evaluated pattern: (a) system
   prompt instructs one retry per failed tool call with a return-to-home
   step first, abort after 2nd failure; (b) an external layer (in
   `AgentLoop`, not the LLM) detects a reported task failure and reinvokes
   the agent once more with failure context; (c) after both attempts fail,
   escalate to the user with a natural-language explanation instead of
   silently giving up or looping. This is the largest capability gap found.

3. **Replace raw episode dumping with real distillation.** Add an LLM
   summarization pass (even a cheap/fast model, per the thesis's own
   cost/latency comparison — `mistral-small-2603` came out best on their
   metrics) that consolidates episodes into a short natural-language summary
   before injection, instead of `ContextBuilder.build_system_prompt()`
   dumping 5 raw `to_context_string()` lines. The thesis's own empirical
   finding was that raw structured injection causes real information loss —
   RoboClaw is currently doing exactly what the
   
   y tested and moved away from.

4. **Wire up `RoboClawMemory.consolidate()` or delete it.** It computes
   real, useful aggregate stats (success_rate, problematic_subtasks) that
   are never surfaced anywhere. Either feed this into the distilled context
   (item 3) or remove the dead code.

5. **Use semantic search for context injection, not just recency.**
   `EpisodeStore.search()` (embedding cosine similarity) is strictly more
   capable than the thesis's approach and currently unused for anything
   real. Wire it into `ContextBuilder` so retrieval is query-aware, not just
   "last 5 episodes regardless of relevance" — or drop the
   `sentence-transformers` dependency if semantic retrieval isn't actually
   wanted, since right now it's paid for but not used.

6. **Add task-level outcome verification**, not just tool-level success
   booleans — e.g. a post-task camera-image check (the perception tooling
   already exists) reasoned over by the LLM, matching the thesis's
   visual-verification step. Prevents "every tool said success but the
   object actually slipped" failures from being reported as successes.

7. **Give Spot failure modes a real taxonomy** instead of ad-hoc per-method
   error strings — mirror the thesis's 9 named failure categories so the
   agent (and future recovery logic from item 2) can reason about failure
   type systematically rather than string-matching.

8. **Tag EAP-originated episodes distinctly from task episodes** in
   `RoboClawMemory` (e.g. an `episode_kind` field) before wiring up
   retrieval — otherwise fixing items 1 and 5 will surface recording-session
   reset noise as if it were task-relevant experience.

9. **Surface `EAPController.stats()` somewhere** (logs, dashboard, or
   consolidated memory) — it's computed but currently goes nowhere, same
   dead-metric pattern as item 4.

10. **Consider a lightweight recovery-effectiveness eval**, even informal —
    the thesis backs its design with real trial data (TSA/RTR/RSR/CFR/TSR
    metrics across dozens of induced-failure trials); RoboClaw has unit
    tests for EAP's happy/unhappy paths but nothing measuring how often a
    real recovery attempt actually succeeds in practice.

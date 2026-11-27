# RoboClaw Architecture Overview

RoboClaw is a general-purpose conversational AI agent framework (nanobot/OpenClaw
lineage — chat channels, tools, cron, memory, MCP) extended with a substantial
embodied-robotics subsystem (arm/hand teleop, calibration, dataset curation,
LeRobot-based training/inference, and Boston Dynamics Spot support via ROS2).
Python 3.12+, `uv`/hatchling packaged, FastAPI + SPA dashboard (`ui/`), and an
optional Node/TypeScript `bridge/` sidecar for chat-channel bridging (WhatsApp).

## 1. Entry points

`pyproject.toml` → `roboclaw = "roboclaw.cli.commands:app"` (Typer app).
`roboclaw/cli/commands.py` (~1200 lines) defines the CLI surface:

- `roboclaw agent` — interactive/one-shot chat with the agent (builds
  `AgentLoop` + `MessageBus` + provider directly, runs in-process).
- `roboclaw gateway` — runs channel listeners (Telegram/Slack/Discord/etc.)
  against the same `AgentLoop`.
- `roboclaw web start` — launches the FastAPI dashboard/API server
  (`roboclaw/http/server.py: main()`), serving both the embodied dashboard
  and chat.
- `roboclaw dev` — workspace reset/dev utilities (`cli/dev.py`).
- `roboclaw status`, `roboclaw onboard`, `roboclaw provider login`,
  `roboclaw channels login/status`, `roboclaw plugins list`.

Docker: `Dockerfile` builds on `ros:jazzy-ros-base`, installs the package plus
the `bridge/` Node service, entrypoint sources ROS2 and runs
`roboclaw "$@"` (default `CMD ["status"]`), exposing port 18790 — ROS2 is a
first-class runtime dependency, not optional.

## 2. Agent core

`roboclaw/agent/` is the real engine. `roboclaw/roboclaw_agent/` and
`roboclaw/roboclaw_bridge_spot/` are **empty directories** — likely leftover
scaffolding from a package rename/split; candidates for cleanup.

- `agent/loop.py` (`AgentLoop`) — the central loop. Consumes
  `InboundMessage` from `bus.queue.MessageBus`, builds a message list via
  `ContextBuilder` (`agent/context.py`), calls
  `provider.chat_with_retry(messages, tools, model)`, executes returned tool
  calls through `ToolRegistry`, loops until a final text response or
  `max_iterations` (default 40). Registers a large default toolset (file I/O,
  shell exec, web search/fetch, cron, spawn-subagent, MCP, and conditionally
  the embodied toolkit + Spot tools). Handles `/stop`, `/restart`, `/new`,
  `/help` slash commands, session persistence (`session/manager.py`),
  background memory consolidation (`agent/memory.py: MemoryConsolidator`),
  and episodic robotics memory (`roboclaw_memory`) for tool-call history.
- `agent/subagent.py` — `SubagentManager`, spawns nested agent instances (the
  `spawn` tool), cancellable per session.
- `agent/skills.py` — loads `SKILL.md` files (built-in + workspace) into
  context, same pattern as Claude Code skills.
- `agent/commands.py` (~1200 lines) — slash-command implementations used by
  the gateway/dashboard.
- `agent/tools/` — one file per tool (`filesystem.py`, `shell.py`, `web.py`,
  `message.py`, `cron.py`, `spawn.py`, `mcp.py`), subclassing
  `tools/base.py`, registered into `tools/registry.py`.

**Providers** (`roboclaw/providers/`): `factory.build_provider(config)` picks
based on config — `LiteLLMProvider` (default, covers most providers via
`litellm`), `OpenAICodexProvider`, `AzureOpenAIProvider`, `CustomProvider`
(generic OpenAI-compatible endpoint), plus `UnconfiguredProvider` placeholder.
`registry.py` maps provider names to specs (OAuth vs API-key vs local). Model
choice is fully provider-agnostic via LiteLLM, with hand-rolled providers for
special auth flows (Codex OAuth, Azure).

## 3. Embodied stack (robotics-specific layer)

The largest and newest part of the codebase.

- **`embodiment/`** — hardware abstraction: `arm/registry.py`,
  `hand/registry.py` + implementations (`revo2.py`, `inspire_rh56.py`,
  `modbus.py`), `hardware/probers/{feetech,dynamixel}.py` for auto-discovering
  servo buses, `hardware/discovery.py` + `hardware/scan.py` for USB/serial
  device scanning, `hardware/monitor.py` for live hardware health,
  `interface/{can,serial,video}.py` for transport layers, `catalog.py` /
  `doctor.py` / `lock.py` for embodiment registration and diagnostics.
  **`manifest/`** defines the declarative robot config: `state.py` (manifest
  schema/state machine), `binding.py` (binds manifest entries to live
  hardware/services), `guard.py` (safety checks before allowing actions),
  `spot_loader.py` (loads `spot_manifest.json`-style manifests). The
  `spot_manifest.json` files declare Spot's cameras (8 ROS2 image topics),
  dataset/policy storage roots, and Spot-specific config (cmd_vel/arm_pose/
  joint_state topics, arm joint names, and an **EAP — Error Auto-recovery
  Procedure** reset sequence executed after failures).
- **`spot/`** — `service.py`: `SpotService`, a lazy-initialized ROS2 node
  wrapping cmd_vel/arm-pose publishers and the `grasp_pipeline_interfaces`
  service clients (3D segmentation via Gemini+depth, ContactGraspNet, cuRobo
  motion planning, grasp execution) plus gripper open/close. `tools.py`
  exposes this as agent tools (`create_spot_tools`), registered into
  `AgentLoop` only when a `spot_service` is passed in. `location_memory.py`
  stores named locations for navigation.
- **`engine/`** — git submodule at `https://github.com/tiago369/lerobot.git`
  (branch `feature-spot-robot`, a fork of LeRobot), wired via
  `pyproject.toml` (`[tool.uv.sources] lerobot = {path =
  "roboclaw/embodied/engine", editable = true}`, dependency
  `lerobot[feetech,dynamixel,pi]`). Actual policy training/inference/dataset
  formats (LeRobotDataset) live here; RoboClaw orchestrates rather than
  reimplementing.
- **`service/`** — orchestration between CLI/HTTP routes and the
  embodiment/engine code: `session/{calibrate,record,teleop,replay,train,
  infer,setup,eap}.py` — one module per embodied workflow phase (calibration
  → teleoperation → data recording → curated training → policy inference),
  `verification/preflight.py` (pre-flight safety checks), `hub/`
  (transfer/progress — likely HuggingFace Hub push/pull for datasets and
  trained policies), `capabilities.py` (declares what the current embodiment
  supports).
- **`command/`** — `builder.py` builds shell/CLI invocations of the LeRobot
  engine scripts (record/calibrate/train), `headless_patch.py` patches for
  headless (no-display) execution, `wrapper.py` wraps subprocess calls.
- **`board/`** — a small pub/sub layer (`board.py`, `consumer.py`,
  `channels.py`) for streaming live hardware/session state to the dashboard,
  separate from the chat `bus/`.
- **`calibration/so101/`** — device-specific calibration (SO-101 is a
  low-cost arm in the LeRobot ecosystem), with `prober.py` and `auto.py` for
  automatic calibration.
- **`toolkit/tools.py`** — `create_embodied_tools(tty_handoff=...)`, the
  generic (non-Spot) embodied agent tools (calibrate, teleoperate, record,
  etc.), using a `tty.py`/`terminal.py` handoff mechanism so the CLI can cede
  the terminal to an interactive embodied subprocess and back.

## 4. Skills system

`roboclaw/skills/{weather,github,memory,tmux,cron,summarize,clawhub,
skill-creator,spot-fetch}/SKILL.md` — plain Markdown files with YAML
frontmatter (`name`, `description`, `homepage`,
`metadata.roboclaw.{emoji,requires.bins}`), the same shape as a Claude Code
skill: freeform instructions/examples in the body, loaded into the agent's
context by `agent/skills.py` and invoked by the model reading and following
them rather than through a rigid tool schema. `clawhub` and `skill-creator`
suggest a marketplace/authoring workflow for community skills; `spot-fetch`
is a Spot-specific skill layered on top of the native Spot tools.

## 5. Channels / bus / http / ui

- **`channels/`** — one adapter per chat platform (Telegram, Slack, Discord,
  Matrix, WeChat/WeCom, DingTalk, Feishu/Lark, QQ, Email, generic `web.py`,
  plus WhatsApp handled externally), implementing `channels/base.py`, wired
  by `channels/manager.py` + `channels/registry.py`. The `gateway` CLI
  command runs these listeners, translating platform messages into
  `bus.events.InboundMessage`.
- **`bus/`** — tiny: `queue.py: MessageBus` (asyncio queues for
  inbound/outbound), `events.py` (`InboundMessage`/`OutboundMessage`
  dataclasses). The internal decoupling layer between channels/HTTP and the
  `AgentLoop`, not a distributed broker.
- **`http/`** — FastAPI app (`server.py: create_app`/`main`), `routes/` has
  one module per dashboard feature: `hub.py`, `hardware.py`, `devices.py`,
  `calibrate.py`, `session.py`, `train.py`, `infer.py`, `replay.py`,
  `curation.py`, `datasets.py`, `explorer.py`, `recovery.py`, `policies.py`,
  `setup.py`, `network.py`, `chat_uploads.py`. The web server is the control
  plane for the whole embodied workflow (device discovery → calibration →
  teleop/record → curate → train → infer) plus chat.
- **`ui/`** — a domain-driven frontend
  (`src/domains/{hardware,control,auth,training,chat,curation,recovery,
  provider,session,settings,datasets,hub,logs}`, `src/app/shell`,
  `src/shared/{api,lib,styles,ui}`), matching the HTTP route breakdown 1:1 —
  the dashboard SPA consuming `http/routes/`.
- **`bridge/`** (TypeScript/Node, `bridge/src/{server,index,whatsapp}.ts`) —
  a separate sidecar process (built via `npm run build` in the Dockerfile)
  handling WhatsApp specifically, bridged into the Python process (see
  `roboclaw channels login` / `_get_bridge_dir` in `cli/commands.py`).

## 6. Memory

Two distinct memory systems:

- **Conversational memory**: `agent/memory.py: MemoryConsolidator` —
  periodically (token-threshold-based) summarizes/archives old session turns
  into long-term notes, keyed per session, integrated into `ContextBuilder`.
  Session raw history lives in `session/manager.py`. Templates in
  `templates/memory/`; `skills/memory/SKILL.md` documents how the agent
  should read/write persistent memory notes (a workspace file, not a DB).
- **Robotic episodic memory**: `roboclaw_memory/roboclaw_memory/
  {memory.py,store.py,embeddings.py}` — a separate package
  (`RoboClawMemory`), SQLite-backed (`episodes.db`) with embedding-based
  semantic search, tracking `Episode` records (subtask, outcome:
  success/failed/recovered, env_state, attempt count) per task. Used by
  `AgentLoop.episode_memory` and passed into `create_spot_tools` — lets the
  agent recall past attempt outcomes across Spot task retries, and feeds
  `consolidate()` success-rate stats. Entirely separate from the chat
  `MemoryConsolidator`; both instantiated in `AgentLoop.__init__`.

## 7. Data/training pipeline

`data/curation/` is a full annotation/QA pipeline for robot demonstration
datasets before training: `dtw.py` (dynamic time warping — aligning/comparing
episode trajectories), `clustering.py` (grouping similar episodes),
`validators.py` + `visual_validators.py` (frame-level QA), `canonical.py` /
`propagation.py` (label propagation across episodes), `features.py`,
`exports.py` (exporting curated subsets, presumably to LeRobotDataset format
for the `engine/` submodule), `service.py` (orchestrates the whole curation
workflow, backing `http/routes/curation.py`). `data/explorer/
{local.py,remote.py}` lets the dashboard browse datasets either on local disk
or a remote hub (`dual_source.py` abstracts the two) — the data layer behind
`ui/src/domains/{curation,datasets,hub}`. Training/inference are driven
through `embodied/service/session/{train,infer}.py`, which shell out to (or
import) the `engine/` (LeRobot) submodule.

## 8. Supporting modules

- `cron/` — `CronService` + croniter-based scheduled jobs, exposed as an
  agent tool (`agent/tools/cron.py`) and used by the `cron` skill.
- `heartbeat/` — background periodic self-check/keepalive service.
- `security/network.py` — network-level guardrails (e.g. SSRF protection for
  `WebFetchTool`).
- `session/manager.py` — `Session`/`SessionManager`, persists chat history to
  workspace disk, keyed by `channel:chat_id`.
- `config/` — `schema.py` (pydantic-settings `Config`), `loader.py`,
  `paths.py` (resolves `~/.roboclaw/...` paths, matching the framework/user
  asset split convention).
- `i18n/` — JSON translation strings (`setup.json`, `common.json`) for
  CLI/dashboard.

## 9. Tests

`tests/` uses pytest with `asyncio_mode = "auto"` and custom markers `pty`
(spawns real agent processes via `pexpect`) and `hardware` (skipped by
default, for physical-device tests). Coverage spans nearly every module
1:1 — channel plugins (one test per chat platform), providers,
curation/validators, embodied tools, hardware scan/monitor, calibration,
dashboard routes, session/memory consolidation, exec/web security.
`tests/conftest.py` + `integration/stub_llm.py` provide a stub LLM (also
reachable via `ROBOCLAW_STUB_LLM`/`ROBOCLAW_STUB` env vars) so agent-loop
tests don't need real API keys.

## 10. Docker/deployment

Single `Dockerfile` based on `ros:jazzy-ros-base` (ROS2 Jazzy +
`rmw_zenoh_cpp` middleware, required for Spot/hardware features), installs
the Python package with the `engine/` submodule pre-copied, builds the
`bridge/` Node service, exposes port 18790, defaults to `roboclaw status`.
`docker-compose.yml` wires this together with volume mounts for
`~/.roboclaw`. No k8s/multi-service orchestration — a single-container
personal/lab deployment.

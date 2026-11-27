"""Agent loop: the core processing engine."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from loguru import logger

from roboclaw.agent.context import ContextBuilder
from roboclaw.agent.memory import MemoryConsolidator
from roboclaw.agent.skills import BUILTIN_SKILLS_DIR
from roboclaw.agent.subagent import SubagentManager
from roboclaw.agent.tools.cron import CronTool
from roboclaw.agent.tools.filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from roboclaw.agent.tools.message import MessageTool
from roboclaw.agent.tools.registry import ToolRegistry
from roboclaw.agent.tools.shell import ExecTool
from roboclaw.agent.tools.spawn import SpawnTool
from roboclaw.agent.tools.web import WebFetchTool, WebSearchTool
from roboclaw.bus.events import InboundMessage, OutboundMessage
from roboclaw.bus.queue import MessageBus
from roboclaw.providers.base import LLMProvider
from roboclaw.session.manager import Session, SessionManager

if TYPE_CHECKING:
    from roboclaw.config.schema import ChannelsConfig, ExecToolConfig, WebSearchConfig
    from roboclaw.cron.service import CronService


class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Receives messages from the bus
    2. Builds context with history, memory, skills
    3. Calls the LLM
    4. Executes tool calls
    5. Sends responses back
    """

    _TOOL_RESULT_MAX_CHARS = 16_000
    _TASK_FAILED_MARKER = "[TASK_STATUS: FAILED]"
    # Uma chamada idêntica (mesma tool, mesmos argumentos) que já falhou este
    # número de vezes no turno não é executada de novo: o agente repetiu
    # move_to_observe 40x e relocalize em loop no S3 (2026-10-01) apesar da
    # regra "retry once" do prompt.
    _MAX_IDENTICAL_FAILURES = 2
    _FAILED_RESULT_PREFIXES = ("Erro", "Error", "Localização degradada")
    # Pedido de manipulação (ver _manipulation_left_undone).
    _MANIPULATION_REQUEST = re.compile(
        r"\b(pick|grab|take|lift|stack|place|put|hold|release|pega|pegue|levante|"
        r"empilh\w*|coloque|segure|solte)\b", re.IGNORECASE)

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        workspace: Path,
        model: str | None = None,
        max_iterations: int = 40,
        context_window_tokens: int = 65_536,
        web_search_config: WebSearchConfig | None = None,
        web_proxy: str | None = None,
        exec_config: ExecToolConfig | None = None,
        cron_service: CronService | None = None,
        restrict_to_workspace: bool = False,
        session_manager: SessionManager | None = None,
        mcp_servers: dict | None = None,
        channels_config: ChannelsConfig | None = None,
        tty_handoff: Any = None,
        embodied_service: Any = None,
        spot_service: Any = None,
    ):
        from roboclaw.config.schema import ExecToolConfig, WebSearchConfig

        self.bus = bus
        self.channels_config = channels_config
        self.tty_handoff = tty_handoff
        self.embodied_service = embodied_service
        self.spot_service = spot_service
        self.provider = provider
        self.workspace = workspace
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.context_window_tokens = context_window_tokens
        self.web_search_config = web_search_config or WebSearchConfig()
        self.web_proxy = web_proxy
        self.exec_config = exec_config or ExecToolConfig()
        self.cron_service = cron_service
        self.restrict_to_workspace = restrict_to_workspace

        self.context = ContextBuilder(workspace)
        self.sessions = session_manager or SessionManager(workspace)
        self.tools = ToolRegistry()
        self.subagents = SubagentManager(
            provider=provider,
            workspace=workspace,
            bus=bus,
            model=self.model,
            web_search_config=self.web_search_config,
            web_proxy=web_proxy,
            exec_config=self.exec_config,
            restrict_to_workspace=restrict_to_workspace,
        )

        self._running = False
        self._mcp_servers = mcp_servers or {}
        self._mcp_stack: AsyncExitStack | None = None
        self._mcp_connected = False
        self._mcp_connecting = False
        self._active_tasks: dict[str, list[asyncio.Task]] = {}  # session_key -> tasks
        self._background_tasks: list[asyncio.Task] = []
        self._processing_lock = asyncio.Lock()
        self.memory_consolidator = MemoryConsolidator(
            workspace=workspace,
            provider=provider,
            model=self.model,
            sessions=self.sessions,
            context_window_tokens=context_window_tokens,
            build_messages=self.context.build_messages,
            get_tool_definitions=self.tools.get_definitions,
        )
        # Memória episódica robótica (complementa MemoryConsolidator)
        from roboclaw.roboclaw_memory.roboclaw_memory.memory import RoboClawMemory
        self.episode_memory = RoboClawMemory(
            db_path=workspace / "memory" / "episodes.db",
        )
        self.context.set_episode_memory(self.episode_memory)
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        allowed_dir = self.workspace if self.restrict_to_workspace else None
        extra_read = [BUILTIN_SKILLS_DIR] if allowed_dir else None
        self.tools.register(ReadFileTool(workspace=self.workspace, allowed_dir=allowed_dir, extra_allowed_dirs=extra_read))
        for cls in (WriteFileTool, EditFileTool, ListDirTool):
            self.tools.register(cls(workspace=self.workspace, allowed_dir=allowed_dir))
        self.tools.register(ExecTool(
            working_dir=str(self.workspace),
            timeout=self.exec_config.timeout,
            restrict_to_workspace=self.restrict_to_workspace,
            path_append=self.exec_config.path_append,
        ))
        self.tools.register(WebSearchTool(config=self.web_search_config, proxy=self.web_proxy))
        self.tools.register(WebFetchTool(proxy=self.web_proxy))
        self.tools.register(MessageTool(send_callback=self.bus.publish_outbound))
        self.tools.register(SpawnTool(manager=self.subagents))
        if self.cron_service:
            self.tools.register(CronTool(self.cron_service))
        if not self.restrict_to_workspace and self.spot_service is None:
            from roboclaw.embodied.toolkit.tools import create_embodied_tools
            for tool in create_embodied_tools(tty_handoff=self.tty_handoff):
                tool.embodied_service = self.embodied_service
                self.tools.register(tool)

        if getattr(self, "spot_service", None) is not None:
            from roboclaw.embodied.embodiment.manifest.spot_loader import (
                load_nav_max_attempts, load_staleness_policy,
            )
            from roboclaw.embodied.spot.tools import create_spot_tools
            for tool in create_spot_tools(
                self.spot_service, self.episode_memory,
                staleness_policy=load_staleness_policy(),
                nav_max_attempts=load_nav_max_attempts(),
            ):
                self.tools.register(tool)

    def register_spot_tools(self, spot_service: Any) -> None:
        """
        Registra os tools do Spot após a inicialização do AgentLoop.

        Use quando o SpotService não está disponível no __init__
        (ex: conexão ROS2 lazy, hot-swap de serviço).

        Args:
            spot_service: instância de SpotService (ou mock para testes)
        """
        self.spot_service = spot_service
        from roboclaw.embodied.toolkit.tools import _TOOL_GROUPS
        for group_name in _TOOL_GROUPS:
            self.tools.unregister(group_name)

        from roboclaw.embodied.embodiment.manifest.spot_loader import (
            load_nav_max_attempts, load_staleness_policy,
        )
        from roboclaw.embodied.spot.tools import create_spot_tools
        for tool in create_spot_tools(
            spot_service, self.episode_memory,
            staleness_policy=load_staleness_policy(),
            nav_max_attempts=load_nav_max_attempts(),
        ):
            self.tools.register(tool)

    async def _connect_mcp(self) -> None:
        """Connect to configured MCP servers (one-time, lazy)."""
        if self._mcp_connected or self._mcp_connecting or not self._mcp_servers:
            return
        self._mcp_connecting = True
        from roboclaw.agent.tools.mcp import connect_mcp_servers
        try:
            self._mcp_stack = AsyncExitStack()
            await self._mcp_stack.__aenter__()
            await connect_mcp_servers(self._mcp_servers, self.tools, self._mcp_stack)
            self._mcp_connected = True
        except BaseException as e:
            logger.error("Failed to connect MCP servers (will retry next message): {}", e)
            if self._mcp_stack:
                try:
                    await self._mcp_stack.aclose()
                except Exception:
                    pass
                self._mcp_stack = None
        finally:
            self._mcp_connecting = False

    def _set_tool_context(self, channel: str, chat_id: str, message_id: str | None = None) -> None:
        """Update context for all tools that need routing info."""
        for name in ("message", "spawn", "cron"):
            if tool := self.tools.get(name):
                if hasattr(tool, "set_context"):
                    tool.set_context(channel, chat_id, *([message_id] if name == "message" else []))

    @staticmethod
    def _strip_think(text: str | None) -> str | None:
        """Remove <think>…</think> blocks that some models embed in content."""
        if not text:
            return None
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip() or None

    @staticmethod
    def _tool_hint(tool_calls: list) -> str:
        """Format tool calls as concise hint, e.g. 'web_search("query")'."""
        def _fmt(tc):
            args = (tc.arguments[0] if isinstance(tc.arguments, list) else tc.arguments) or {}
            val = next(iter(args.values()), None) if isinstance(args, dict) else None
            if not isinstance(val, str):
                return tc.name
            return f'{tc.name}("{val[:40]}…")' if len(val) > 40 else f'{tc.name}("{val}")'
        return ", ".join(_fmt(tc) for tc in tool_calls)

    async def _run_agent_loop(
        self,
        initial_messages: list[dict],
        on_progress: Callable[..., Awaitable[None]] | None = None,
    ) -> tuple[str | None, list[str], list[dict]]:
        """Run the agent iteration loop."""
        messages = initial_messages
        iteration = 0
        final_content = None
        tools_used: list[str] = []
        verification_nudged = False
        empty_nudged = False
        undone_nudged = False
        failed_calls: dict[str, int] = {}
        if self.spot_service is not None:
            # Gates por tarefa (ver SpotService.__init__): uma mensagem nova
            # do usuário é uma tarefa nova.
            self.spot_service.object_not_found = None
            self.spot_service.failed_grasp = None

        while iteration < self.max_iterations:
            iteration += 1

            tool_defs = self.tools.get_definitions()

            response = await self.provider.chat_with_retry(
                messages=messages,
                tools=tool_defs,
                model=self.model,
            )

            if response.has_tool_calls:
                if on_progress:
                    thought = self._strip_think(response.content)
                    if thought:
                        await on_progress(thought)
                    tool_hint = self._tool_hint(response.tool_calls)
                    tool_hint = self._strip_think(tool_hint)
                    await on_progress(tool_hint, tool_hint=True)

                tool_call_dicts = [
                    tc.to_openai_tool_call()
                    for tc in response.tool_calls
                ]
                messages = self.context.add_assistant_message(
                    messages, response.content, tool_call_dicts,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )

                for tool_call in response.tool_calls:
                    tools_used.append(tool_call.name)
                    self._flag_unverified_grasp_in_message(tool_call)
                    args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
                    logger.info("Tool call: {}({})", tool_call.name, args_str[:200])
                    result = await self._execute_guarded(tool_call, args_str, failed_calls)
                    messages = self.context.add_tool_result(
                        messages, tool_call.id, tool_call.name, result
                    )
            else:
                clean = self._strip_think(response.content)
                # Don't persist error responses to session history — they can
                # poison the context and cause permanent 400 loops (#1303).
                if response.finish_reason == "error":
                    logger.error("LLM returned error: {}", (clean or "")[:200])
                    final_content = clean or "Sorry, I encountered an error calling the AI model."
                    break
                if not clean and not empty_nudged:
                    # Resposta vazia sem tool call no meio de uma tarefa (trial 17:
                    # após as fotos de comparação do go_to_location, o modelo parou
                    # sem ir ao segundo destino). Um nudge em vez de encerrar.
                    empty_nudged = True
                    logger.warning("LLM returned empty response (finish_reason={}), nudging once",
                                   response.finish_reason)
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your last reply was empty. Continue the user's original "
                            "request: if steps remain (e.g. another destination), call "
                            "the next tool now; otherwise give your final answer."
                        ),
                    })
                    continue
                if not undone_nudged and not verification_nudged and self._manipulation_left_undone(
                        initial_messages, tools_used, clean):
                    # S3 trial 120 ("look at the table first, then pick up the red
                    # cube"): describe_scene, then "Ready to grasp it." and the turn
                    # ended without the grasp.
                    undone_nudged = True
                    logger.warning("Manipulation request answered without any spot_arm call, nudging once")
                    messages = self.context.add_assistant_message(
                        messages, clean, reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            "You have not called spot_arm in this task. If the request "
                            "still has physical steps to do, call the tool for the next "
                            "one now; if it cannot be done or needs clarification, give "
                            "your final answer."
                        ),
                    })
                    continue
                pending_grasp = (
                    self.spot_service.pending_grasp_verification
                    if self.spot_service is not None else None
                )
                if pending_grasp and not verification_nudged:
                    # A grasp/place succeeded on the hardware this turn but was
                    # never visually checked — force one more turn instead of
                    # trusting the model to remember to look on its own (see
                    # SpotService.pending_grasp_verification).
                    verification_nudged = True
                    messages = self.context.add_assistant_message(
                        messages, clean, reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Before responding: you executed a grasp/place action on "
                            f"'{pending_grasp}' but never called "
                            "spot_perception(action=verify_scene) to check the outcome. "
                            "Call it now and base your final answer on what you actually "
                            "see in the image — do not report success without looking."
                        ),
                    })
                    continue

                if pending_grasp:
                    # Nudged once and the model still didn't verify — don't let
                    # an unverified physical outcome reach the user unlabeled.
                    clean = self._append_unverified_grasp_caveat(clean, pending_grasp)
                    self.spot_service.pending_grasp_verification = None
                clean = self._append_failed_grasp_caveat(clean)

                messages = self.context.add_assistant_message(
                    messages, clean, reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                )
                final_content = clean
                break

        if final_content is None and iteration >= self.max_iterations:
            logger.warning("Max iterations ({}) reached", self.max_iterations)
            final_content = (
                f"I reached the maximum number of tool call iterations ({self.max_iterations}) "
                "without completing the task. You can try breaking the task into smaller steps."
            )
            # Running out of iterations doesn't undo a grasp/place that already
            # executed on the hardware — the physical outcome is still
            # unverified and still needs to be flagged, same as the normal
            # finalize path above.
            pending_grasp = (
                self.spot_service.pending_grasp_verification
                if self.spot_service is not None else None
            )
            if pending_grasp:
                final_content = self._append_unverified_grasp_caveat(final_content, pending_grasp)
                self.spot_service.pending_grasp_verification = None
            final_content = self._append_failed_grasp_caveat(final_content)

        return final_content, tools_used, messages

    async def _maybe_retry_failed_task(
        self,
        initial_messages: list[dict],
        final_content: str | None,
        on_progress: Callable[..., Awaitable[None]] | None,
    ) -> str | None:
        """External task-monitoring layer (thesis-style: main.md S3.6.2/S4.4.2).

        If the agent's final response reports a failed physical task (see the
        Embodied Task Failure & Recovery Policy in ContextBuilder), give it
        exactly one more full attempt with failure context before the user
        ever sees the failed attempt. This caps total task attempts at two,
        same as the reference design. Not called a second time, so a repeat
        failure on the retry is simply reported as-is.
        """
        if not final_content or self._TASK_FAILED_MARKER not in final_content:
            return self._strip_failure_marker(final_content)

        logger.info("Task failure reported by agent, retrying once with failure context")
        retry_messages = [*initial_messages, {
            "role": "user",
            "content": (
                "Your previous attempt at this task failed:\n\n"
                f"{self._strip_failure_marker(final_content)}\n\n"
                "This is your one additional full attempt at the SAME task. "
                "Return to a safe/home position first if applicable, then "
                "retry. If it fails again, stop, explain what happened, and "
                "ask how to proceed."
            ),
        }]
        retry_content, _, _ = await self._run_agent_loop(retry_messages, on_progress=on_progress)
        return self._strip_failure_marker(retry_content)

    @classmethod
    def _strip_failure_marker(cls, content: str | None) -> str | None:
        if not content:
            return content
        return content.replace(cls._TASK_FAILED_MARKER, "").rstrip()

    def _manipulation_left_undone(self, initial_messages: list[dict], tools_used: list[str],
                                  reply: str | None) -> bool:
        """Final answer to a pick/place/stack request with no spot_arm call in the
        turn that is neither a question (a clarification is a valid answer) nor a
        reported failure."""
        if self.spot_service is None or "spot_arm" in tools_used:
            return False
        if self.spot_service.pending_grasp_verification or self.spot_service.failed_grasp:
            return False  # a physical action already ran (and has its own gate)
        if not reply or reply.rstrip().endswith("?") or self._TASK_FAILED_MARKER in reply:
            return False
        request = next((m.get("content") for m in reversed(initial_messages)
                        if m.get("role") == "user"), "")
        if not isinstance(request, str):
            request = " ".join(b.get("text", "") for b in request if isinstance(b, dict))
        return bool(self._MANIPULATION_REQUEST.search(request))

    async def _execute_guarded(self, tool_call, args_str: str, failed_calls: dict[str, int]) -> Any:
        """Executa a tool call, exceto se a mesma chamada já falhou
        _MAX_IDENTICAL_FAILURES vezes neste turno."""
        key = f"{tool_call.name}:{json.dumps(tool_call.arguments, sort_keys=True, ensure_ascii=False)}"
        failures = failed_calls.get(key, 0)
        if failures >= self._MAX_IDENTICAL_FAILURES:
            logger.warning("Blocked repeated failing call: {}({})", tool_call.name, args_str[:200])
            return (
                f"Erro: esta mesma chamada ({tool_call.name} {args_str[:150]}) já falhou "
                f"{failures} vezes nesta tarefa e não foi executada de novo. Não a repita: "
                "mude a abordagem ou informe o usuário da falha, com o erro que ela devolveu."
            )
        result = await self.tools.execute(tool_call.name, tool_call.arguments)
        if self._is_failed_result(result):
            failed_calls[key] = failures + 1
        return result

    @classmethod
    def _is_failed_result(cls, result: Any) -> bool:
        if not isinstance(result, str):
            return False
        first_line = result.lstrip().split("\n", 1)[0]
        return first_line.startswith(cls._FAILED_RESULT_PREFIXES) or " falhou" in first_line

    def _append_failed_grasp_caveat(self, content: str | None) -> str | None:
        """Se o último close do turno não pegou nada e a resposta não marca a
        tarefa como falha, avisa — no trial S3 91 execute_grasp falhou e o
        agente respondeu que o gripper confirmou o objeto."""
        failed = self.spot_service.failed_grasp if self.spot_service is not None else None
        if not failed or self._TASK_FAILED_MARKER in (content or ""):
            return content
        self.spot_service.failed_grasp = None
        return (content or "") + (
            f"\n\n[Aviso automático: a última manipulação de '{failed}' NÃO foi concluída "
            "(gripper sem o objeto, ou objeto que não ficou sobre o alvo). Trate a tarefa "
            "como não concluída.]"
        )

    def _flag_unverified_grasp_in_message(self, tool_call) -> None:
        """The 'message' tool sends to the user immediately on execute() — it
        doesn't wait for the turn to finish, so a grasp/place completed
        earlier in the same turn can get announced as done before the final-
        response gate in `_run_agent_loop` ever runs (caught live during the
        2026-09-07 replay test: the model sent "Trouxe o copo azul!" via
        `message` right after an unverified full_grasp_pipeline). Mutate the
        outgoing content in place so the caveat rides along with whatever
        gets sent — same backstop as the final-response path, just earlier.
        """
        if tool_call.name != "message" or self.spot_service is None:
            return
        pending = self.spot_service.pending_grasp_verification
        if not pending:
            return
        args = tool_call.arguments
        if isinstance(args, dict) and isinstance(args.get("content"), str):
            args["content"] = self._append_unverified_grasp_caveat(args["content"], pending)

    @staticmethod
    def _append_unverified_grasp_caveat(content: str | None, object_name: str) -> str:
        """Mechanically flag a physical-outcome claim the model never looked
        at — a code-level backstop for when the verification nudge (see
        `_run_agent_loop`) is itself ignored, so the user is never silently
        told a grasp/place succeeded on hardware-status alone."""
        caveat = (
            f"\n\n[Aviso automático: a ação sobre '{object_name}' foi executada "
            "no hardware mas não foi confirmada visualmente (verify_scene não "
            "foi chamado). Trate este resultado como não verificado.]"
        )
        return (content or "") + caveat

    async def run(self) -> None:
        """Run the agent loop, dispatching messages as tasks to stay responsive to /stop."""
        self._running = True
        await self._connect_mcp()
        logger.info("Agent loop started")

        while self._running:
            try:
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.warning("Error consuming inbound message: {}, continuing...", e)
                continue

            cmd = msg.content.strip().lower()
            if cmd == "/stop":
                await self._handle_stop(msg)
            elif cmd == "/restart":
                await self._handle_restart(msg)
            else:
                task = asyncio.create_task(self._dispatch(msg))
                self._active_tasks.setdefault(msg.session_key, []).append(task)
                task.add_done_callback(lambda t, k=msg.session_key: self._active_tasks.get(k, []) and self._active_tasks[k].remove(t) if t in self._active_tasks.get(k, []) else None)

    async def _handle_stop(self, msg: InboundMessage) -> None:
        """Cancel all active tasks and subagents for the session."""
        tasks = self._active_tasks.pop(msg.session_key, [])
        cancelled = sum(1 for t in tasks if not t.done() and t.cancel())
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        sub_cancelled = await self.subagents.cancel_by_session(msg.session_key)
        total = cancelled + sub_cancelled
        content = f"Stopped {total} task(s)." if total else "No active task to stop."
        await self.bus.publish_outbound(OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=content,
        ))

    async def _handle_restart(self, msg: InboundMessage) -> None:
        """Restart the process in-place via os.execv."""
        await self.bus.publish_outbound(OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content="Restarting...",
        ))

        async def _do_restart():
            await asyncio.sleep(1)
            # Use -m roboclaw instead of sys.argv[0] for Windows compatibility
            # (sys.argv[0] may be just "roboclaw" without full path on Windows)
            os.execv(sys.executable, [sys.executable, "-m", "roboclaw"] + sys.argv[1:])

        asyncio.create_task(_do_restart())

    async def _dispatch(self, msg: InboundMessage) -> None:
        """Process a message under the global lock."""
        async with self._processing_lock:
            try:
                response = await self._process_message(msg)
                if response is not None:
                    await self.bus.publish_outbound(response)
                elif msg.channel == "cli":
                    await self.bus.publish_outbound(OutboundMessage(
                        channel=msg.channel, chat_id=msg.chat_id,
                        content="", metadata=msg.metadata or {},
                    ))
            except asyncio.CancelledError:
                logger.info("Task cancelled for session {}", msg.session_key)
                raise
            except Exception:
                logger.exception("Error processing message for session {}", msg.session_key)
                await self.bus.publish_outbound(OutboundMessage(
                    channel=msg.channel, chat_id=msg.chat_id,
                    content="Sorry, I encountered an error.",
                ))

    async def close_mcp(self) -> None:
        """Drain pending background archives, then close MCP connections."""
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()
        if self._mcp_stack:
            try:
                await self._mcp_stack.aclose()
            except (RuntimeError, BaseExceptionGroup):
                pass  # MCP SDK cancel scope cleanup is noisy but harmless
            self._mcp_stack = None

    def _schedule_background(self, coro) -> None:
        """Schedule a coroutine as a tracked background task (drained on shutdown)."""
        task = asyncio.create_task(coro)
        self._background_tasks.append(task)
        task.add_done_callback(self._background_tasks.remove)

    def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info("Agent loop stopping")

    async def _process_message(
        self,
        msg: InboundMessage,
        session_key: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> OutboundMessage | None:
        """Process a single inbound message and return the response."""
        # System messages: parse origin from chat_id ("channel:chat_id")
        if msg.channel == "system":
            channel, chat_id = (msg.chat_id.split(":", 1) if ":" in msg.chat_id
                                else ("cli", msg.chat_id))
            logger.info("Processing system message from {}", msg.sender_id)
            key = f"{channel}:{chat_id}"
            session = self.sessions.get_or_create(key)
            await self.memory_consolidator.maybe_consolidate_by_tokens(session)
            self._set_tool_context(channel, chat_id, msg.metadata.get("message_id"))
            history = session.get_history(max_messages=0)
            messages = self.context.build_messages(
                history=history,
                current_message=msg.content, channel=channel, chat_id=chat_id,
            )
            final_content, _, all_msgs = await self._run_agent_loop(messages)
            final_content = await self._maybe_retry_failed_task(messages, final_content, None)
            self._save_turn(session, all_msgs, 1 + len(history))
            self.sessions.save(session)
            self._schedule_background(self.memory_consolidator.maybe_consolidate_by_tokens(session))
            self._schedule_background(self.episode_memory.maybe_distill(self.provider, self.model))
            return OutboundMessage(channel=channel, chat_id=chat_id,
                                  content=final_content or "Background task completed.")

        preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
        logger.info("Processing message from {}:{}: {}", msg.channel, msg.sender_id, preview)

        key = session_key or msg.session_key
        session = self.sessions.get_or_create(key)

        # Slash commands
        cmd = msg.content.strip().lower()
        if cmd == "/new":
            snapshot = session.messages[session.last_consolidated:]
            session.clear()
            self.sessions.save(session)
            self.sessions.invalidate(session.key)

            if snapshot:
                self._schedule_background(self.memory_consolidator.archive_messages(snapshot))

            return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id,
                                  content="New session started.")
        if cmd == "/help":
            lines = [
                "🤖 RoboClaw commands:",
                "/new — Start a new conversation",
                "/stop — Stop the current task",
                "/restart — Restart the bot",
                "/help — Show available commands",
            ]
            return OutboundMessage(
                channel=msg.channel, chat_id=msg.chat_id, content="\n".join(lines),
            )
        await self.memory_consolidator.maybe_consolidate_by_tokens(session)

        self._set_tool_context(msg.channel, msg.chat_id, msg.metadata.get("message_id"))
        if message_tool := self.tools.get("message"):
            if isinstance(message_tool, MessageTool):
                message_tool.start_turn()

        history = session.get_history(max_messages=0)
        initial_messages = self.context.build_messages(
            history=history,
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel, chat_id=msg.chat_id,
        )

        async def _bus_progress(content: str, *, tool_hint: bool = False) -> None:
            meta = dict(msg.metadata or {})
            meta["_progress"] = True
            meta["_tool_hint"] = tool_hint
            await self.bus.publish_outbound(OutboundMessage(
                channel=msg.channel, chat_id=msg.chat_id, content=content, metadata=meta,
            ))

        final_content, _, all_msgs = await self._run_agent_loop(
            initial_messages, on_progress=on_progress or _bus_progress,
        )
        final_content = await self._maybe_retry_failed_task(
            initial_messages, final_content, on_progress or _bus_progress,
        )

        if final_content is None:
            final_content = "I've completed processing but have no response to give."

        self._save_turn(session, all_msgs, 1 + len(history))
        self.sessions.save(session)
        self._schedule_background(self.memory_consolidator.maybe_consolidate_by_tokens(session))
        self._schedule_background(self.episode_memory.maybe_distill(self.provider, self.model))

        if (mt := self.tools.get("message")) and isinstance(mt, MessageTool) and mt._sent_in_turn:
            return None

        preview = final_content[:120] + "..." if len(final_content) > 120 else final_content
        logger.info("Response to {}:{}: {}", msg.channel, msg.sender_id, preview)
        return OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=final_content,
            metadata=msg.metadata or {},
        )

    def _save_turn(self, session: Session, messages: list[dict], skip: int) -> None:
        """Save new-turn messages into session, truncating large tool results."""
        from datetime import datetime
        for m in messages[skip:]:
            entry = dict(m)
            role, content = entry.get("role"), entry.get("content")
            if role == "assistant" and not content and not entry.get("tool_calls"):
                continue  # skip empty assistant messages — they poison session context
            if role == "tool":
                if isinstance(content, list):
                    # Multimodal tool result — strip images for session storage, keep text
                    text_parts = [b["text"] for b in content if b.get("type") == "text"]
                    entry["content"] = "\n".join(text_parts) or "[multimodal result]"
                elif isinstance(content, str) and len(content) > self._TOOL_RESULT_MAX_CHARS:
                    entry["content"] = content[:self._TOOL_RESULT_MAX_CHARS] + "\n... (truncated)"
            elif role == "user":
                if isinstance(content, str) and content.startswith(ContextBuilder._RUNTIME_CONTEXT_TAG):
                    # Strip the runtime-context prefix, keep only the user text.
                    parts = content.split("\n\n", 1)
                    if len(parts) > 1 and parts[1].strip():
                        entry["content"] = parts[1]
                    else:
                        continue
                if isinstance(content, list):
                    filtered = []
                    for c in content:
                        if c.get("type") == "text" and isinstance(c.get("text"), str) and c["text"].startswith(ContextBuilder._RUNTIME_CONTEXT_TAG):
                            continue  # Strip runtime context from multimodal messages
                        if (c.get("type") == "image_url"
                                and c.get("image_url", {}).get("url", "").startswith("data:image/")):
                            filtered.append({"type": "text", "text": "[image]"})
                        else:
                            filtered.append(c)
                    if not filtered:
                        continue
                    entry["content"] = filtered
            entry.setdefault("timestamp", datetime.now().isoformat())
            session.messages.append(entry)
        session.updated_at = datetime.now()

    async def process_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        """Process a message directly (for CLI or cron usage)."""
        await self._connect_mcp()
        msg = InboundMessage(channel=channel, sender_id="user", chat_id=chat_id, content=content)
        response = await self._process_message(msg, session_key=session_key, on_progress=on_progress)
        return response.content if response else ""

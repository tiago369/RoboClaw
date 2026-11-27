"""
test_loop_grasp_verification.py — testes isolados de AgentLoop._run_agent_loop
frente ao gate de SpotService.pending_grasp_verification, sem ROS2, sem
hardware, sem construir um AgentLoop completo (bypassa __init__ via __new__
e seta só os atributos que _run_agent_loop toca).

cd RoboClaw && python roboclaw/agent/test_loop_grasp_verification.py

Cobre a classe de falha "alegação de sucesso fabricada" (trials 33/39 do
relatório de avaliação): um grasp/place que teve sucesso no hardware mas
nunca foi checado visualmente não deve virar uma resposta final não
marcada — ver SpotService.pending_grasp_verification e o comentário em
AgentLoop._run_agent_loop.
"""
from __future__ import annotations

import asyncio
import os
import sys
import types

_HERE = os.path.abspath(os.path.dirname(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# roboclaw.providers.__init__ eagerly imports every concrete provider
# (azure/litellm/openai_codex), each pulling in optional third-party SDKs
# this test doesn't need. Stub the package (keeping its real __path__ so
# `roboclaw.providers.base` — dependency-free — still imports for real)
# to reach AgentLoop without installing the whole provider stack.
if "roboclaw.providers" not in sys.modules:
    _stub = types.ModuleType("roboclaw.providers")
    _stub.__path__ = [os.path.join(_ROOT, "roboclaw", "providers")]
    sys.modules["roboclaw.providers"] = _stub

from roboclaw.agent.context import ContextBuilder
from roboclaw.agent.loop import AgentLoop
from roboclaw.agent.tools.base import Tool
from roboclaw.agent.tools.registry import ToolRegistry
from roboclaw.providers.base import LLMProvider, LLMResponse, ToolCallRequest


class FakeSpotService:
    def __init__(self):
        self.pending_scene_verification: str | None = None
        self.pending_grasp_verification: str | None = None
        self.object_not_found: str | None = None
        self.failed_grasp: str | None = None


class FakeVerifySceneTool(Tool):
    """Simula spot_perception(action=verify_scene): limpa o gate ao ser chamado."""

    def __init__(self, spot_service: FakeSpotService):
        self._svc = spot_service

    @property
    def name(self) -> str:
        return "spot_perception"

    @property
    def description(self) -> str:
        return "fake"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}

    async def execute(self, **kwargs) -> str:
        self._svc.pending_grasp_verification = None
        return "Imagem capturada — objeto visivelmente seguro pelo gripper."


class FakeProvider(LLMProvider):
    """Retorna respostas pré-programadas em sequência, uma por chamada."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls = 0

    async def chat(self, messages, tools=None, model=None, **kwargs) -> LLMResponse:
        raise NotImplementedError

    async def chat_with_retry(self, messages, tools=None, model=None, **kwargs) -> LLMResponse:
        self.calls += 1
        return self._responses.pop(0)

    def get_default_model(self) -> str:
        return "fake-model"


def _make_loop(provider: FakeProvider, spot_service: FakeSpotService, tools: ToolRegistry) -> AgentLoop:
    loop = AgentLoop.__new__(AgentLoop)
    loop.provider = provider
    loop.model = "fake-model"
    loop.max_iterations = 5
    loop.tools = tools
    loop.context = ContextBuilder.__new__(ContextBuilder)  # add_*_message são independentes de estado
    loop.spot_service = spot_service
    return loop


async def test_unverified_grasp_success_triggers_one_nudge_then_clears():
    """Modelo relata sucesso sem verificar -> loop força uma chamada extra;
    modelo então chama verify_scene e relata de novo -> sem ressalva final."""
    spot = FakeSpotService()
    spot.pending_grasp_verification = "cup"
    tools = ToolRegistry()
    tools.register(FakeVerifySceneTool(spot))

    responses = [
        LLMResponse(content="Peguei o copo com sucesso!", tool_calls=[]),
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="1", name="spot_perception", arguments={"action": "verify_scene"}),
        ]),
        LLMResponse(content="Confirmado visualmente: o copo está seguro pelo gripper.", tool_calls=[]),
    ]
    loop = _make_loop(FakeProvider(responses), spot, tools)

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pegue o copo"}])

    assert "Confirmado visualmente" in final_content
    assert "Aviso automático" not in final_content
    assert spot.pending_grasp_verification is None
    print("✓ resposta prematura -> um nudge força verify_scene -> resposta final sem ressalva")


async def test_unverified_grasp_ignored_after_nudge_gets_mechanical_caveat():
    """Modelo ignora o nudge e responde de novo sem verificar -> a resposta
    final ao usuário carrega a ressalva mecânica de 'não verificado'."""
    spot = FakeSpotService()
    spot.pending_grasp_verification = "cup"
    tools = ToolRegistry()
    tools.register(FakeVerifySceneTool(spot))

    responses = [
        LLMResponse(content="Peguei o copo com sucesso!", tool_calls=[]),
        LLMResponse(content="Peguei o copo com sucesso, de verdade!", tool_calls=[]),
    ]
    loop = _make_loop(FakeProvider(responses), spot, tools)

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pegue o copo"}])

    assert "Aviso automático" in final_content
    assert "não verificado" in final_content
    assert spot.pending_grasp_verification is None  # não vaza pro próximo turno
    print("✓ nudge ignorado -> ressalva mecânica 'não verificado' anexada à resposta final")


async def test_unverified_grasp_caveat_applies_even_on_max_iterations():
    """Achado no replay ao vivo (2026-09-07): o modelo real executou o grasp
    e ainda não tinha finalizado quando as iterações se esgotaram — o
    fallback de max_iterations bypassava o gate por completo. A ressalva
    mecânica tem que valer também nesse caminho, não só na finalização
    normal."""
    spot = FakeSpotService()
    spot.pending_grasp_verification = "cup"
    tools = ToolRegistry()
    tools.register(FakeVerifySceneTool(spot))

    # O modelo nunca para de chamar tools (nunca dá uma resposta final) —
    # simula esgotar max_iterations com um grasp pendente de verificação.
    responses = [
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id=str(i), name="spot_arm", arguments={"action": "move_to_carry"}),
        ])
        for i in range(1, 4)
    ]
    loop = _make_loop(FakeProvider(responses), spot, tools)
    loop.max_iterations = 3

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pegue o copo"}])

    assert "maximum number of tool call iterations" in final_content
    assert "Aviso automático" in final_content
    assert "não verificado" in final_content
    assert spot.pending_grasp_verification is None
    print("✓ max_iterations esgotado com grasp pendente -> ressalva mecânica ainda é anexada")


async def test_message_tool_mid_turn_gets_caveat_before_verification():
    """Achado no replay ao vivo (2026-09-07): o modelo chamou o tool `message`
    para anunciar 'Trouxe o copo azul!' logo após um full_grasp_pipeline sem
    verify_scene — ANTES da resposta final do turno, então o gate de
    finalização (que só olha a resposta final) nunca via essa alegação.
    `message` deve carregar a ressalva também, não só a resposta final."""
    spot = FakeSpotService()
    spot.pending_grasp_verification = "cup"
    tools = ToolRegistry()
    tools.register(FakeVerifySceneTool(spot))

    sent: list[str] = []

    class FakeMessageTool(Tool):
        @property
        def name(self) -> str:
            return "message"

        @property
        def description(self) -> str:
            return "fake"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}

        async def execute(self, **kwargs) -> str:
            sent.append(kwargs["content"])
            return "sent"

    tools.register(FakeMessageTool())

    responses = [
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="1", name="message", arguments={"content": "Trouxe o copo azul!"}),
        ]),
        # pending_grasp_verification ainda setado (message não limpa o gate) ->
        # o loop força um nudge extra antes de aceitar uma resposta final.
        LLMResponse(content="Confirmado.", tool_calls=[]),
    ]
    loop = _make_loop(FakeProvider(responses), spot, tools)
    loop.max_iterations = 2

    await loop._run_agent_loop([{"role": "user", "content": "pegue o copo"}])

    assert len(sent) == 1
    assert "Trouxe o copo azul!" in sent[0]
    assert "Aviso automático" in sent[0]
    assert "não verificado" in sent[0]
    print("✓ tool message chamado com grasp pendente -> conteúdo enviado carrega a ressalva mecânica")


async def test_no_pending_grasp_verification_is_a_no_op():
    """Sem grasp pendente de verificação, o comportamento é o de sempre —
    sem nudge, sem ressalva."""
    spot = FakeSpotService()
    tools = ToolRegistry()
    responses = [LLMResponse(content="Olá, como posso ajudar?", tool_calls=[])]
    loop = _make_loop(FakeProvider(responses), spot, tools)

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "oi"}])

    assert final_content == "Olá, como posso ajudar?"
    print("✓ sem pending_grasp_verification -> nenhum nudge/ressalva, comportamento normal")


async def test_empty_response_gets_one_nudge_to_continue():
    """Trial 17: resposta vazia após as fotos de comparação do go_to_location,
    com um segundo destino pendente — o loop deve pedir que o modelo continue
    em vez de encerrar o turno com 'no response to give'."""
    spot = FakeSpotService()
    provider = FakeProvider([
        LLMResponse(content="", tool_calls=[]),
        LLMResponse(content="Cheguei ao parts shelf.", tool_calls=[]),
    ])
    loop = _make_loop(provider, spot, ToolRegistry())

    final_content, _, messages = await loop._run_agent_loop(
        [{"role": "user", "content": "go to the hallway and then the parts shelf"}])

    assert provider.calls == 2
    assert final_content == "Cheguei ao parts shelf."
    assert any("was empty" in str(m.get("content")) for m in messages if m["role"] == "user")
    print("✓ resposta vazia -> um nudge para continuar a tarefa")


async def test_empty_response_twice_ends_turn():
    """Só um nudge: se o modelo continuar vazio, o turno termina (sem loop)."""
    spot = FakeSpotService()
    provider = FakeProvider([LLMResponse(content="", tool_calls=[]),
                             LLMResponse(content="", tool_calls=[])])
    loop = _make_loop(provider, spot, ToolRegistry())

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "oi"}])
    assert provider.calls == 2
    assert not final_content
    print("✓ resposta vazia duas vezes -> encerra o turno, sem loop")


class FakeFailingArmTool(Tool):
    """spot_arm que sempre falha; conta as execuções reais."""

    def __init__(self, spot_service: FakeSpotService, result: str = "Erro em move_to_observe: timeout"):
        self._svc, self._result, self.executed = spot_service, result, 0

    @property
    def name(self) -> str:
        return "spot_arm"

    @property
    def description(self) -> str:
        return "fake"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}

    async def execute(self, **kwargs) -> str:
        self.executed += 1
        if kwargs.get("action") == "full_grasp_pipeline":
            self._svc.failed_grasp = "blue cube"
        return self._result


def _arm_calls(action: str, n: int) -> list[LLMResponse]:
    return [LLMResponse(content=None, tool_calls=[
        ToolCallRequest(id=str(i), name="spot_arm", arguments={"action": action})]) for i in range(n)]


async def test_identical_failing_call_blocked_after_two_failures():
    """S3 2026-10-01: move_to_observe falhando repetido 40x. A 3ª chamada
    idêntica que já falhou 2x não é executada."""
    spot = FakeSpotService()
    arm = FakeFailingArmTool(spot)
    tools = ToolRegistry()
    tools.register(arm)
    responses = _arm_calls("move_to_observe", 4) + [LLMResponse(content="Não consegui.", tool_calls=[])]
    loop = _make_loop(FakeProvider(responses), spot, tools)

    _, _, messages = await loop._run_agent_loop([{"role": "user", "content": "pegue o cubo"}])

    assert arm.executed == 2
    tool_results = [m["content"] for m in messages if m.get("role") == "tool"]
    assert "já falhou 2 vezes" in tool_results[2] and "já falhou 2 vezes" in tool_results[3]
    print("✓ chamada idêntica que já falhou 2x não é executada de novo")


async def test_successful_calls_are_never_blocked():
    spot = FakeSpotService()
    arm = FakeFailingArmTool(spot, result="Braço em pose de observação (table).")
    tools = ToolRegistry()
    tools.register(arm)
    responses = _arm_calls("move_to_observe", 3) + [LLMResponse(content="Ok.", tool_calls=[])]
    loop = _make_loop(FakeProvider(responses), spot, tools)
    await loop._run_agent_loop([{"role": "user", "content": "observe"}])
    assert arm.executed == 3
    print("✓ chamadas repetidas que dão certo não são bloqueadas")


async def test_failed_grasp_reported_as_success_gets_caveat():
    """S3 trial 91: execute_grasp falhou e o agente respondeu que o gripper
    confirmou o cubo."""
    spot = FakeSpotService()
    tools = ToolRegistry()
    tools.register(FakeFailingArmTool(spot, "Pipeline falhou na Fase 4 (execução): Execução falhou"))
    responses = _arm_calls("full_grasp_pipeline", 1) + [
        LLMResponse(content="Peguei o cubo azul, o gripper confirmou!", tool_calls=[])]
    loop = _make_loop(FakeProvider(responses), spot, tools)

    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pick up the blue cube"}])

    assert "NÃO foi concluída" in final_content and "blue cube" in final_content
    assert spot.failed_grasp is None
    print("✓ grasp falho relatado como sucesso -> aviso automático na resposta")


async def test_failed_grasp_with_failure_marker_is_left_alone():
    spot = FakeSpotService()
    tools = ToolRegistry()
    tools.register(FakeFailingArmTool(spot, "Pipeline falhou na Fase 4 (execução): Execução falhou"))
    reply = "Não consegui pegar o cubo azul.\n[TASK_STATUS: FAILED]"
    responses = _arm_calls("full_grasp_pipeline", 1) + [LLMResponse(content=reply, tool_calls=[])]
    loop = _make_loop(FakeProvider(responses), spot, tools)
    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pick up the blue cube"}])
    assert "Aviso automático" not in final_content
    print("✓ grasp falho já reportado com o marcador de falha -> sem aviso extra")


async def test_task_gates_reset_on_new_user_message():
    spot = FakeSpotService()
    spot.object_not_found, spot.failed_grasp = "red cube", "red cube"
    loop = _make_loop(FakeProvider([LLMResponse(content="Oi!", tool_calls=[])]), spot, ToolRegistry())
    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "oi"}])
    assert final_content == "Oi!"
    assert spot.object_not_found is None and spot.failed_grasp is None
    print("✓ mensagem nova do usuário limpa object_not_found/failed_grasp da tarefa anterior")


async def test_manipulation_request_answered_without_arm_gets_one_nudge():
    """S3 trial 120: describe_scene, then "Ready to grasp it." with no grasp."""
    spot = FakeSpotService()
    arm = FakeFailingArmTool(spot, result="Pipeline completo para 'red cube'")
    tools = ToolRegistry()
    tools.register(arm)
    responses = [
        LLMResponse(content="The red cube is visible. Ready to grasp it.", tool_calls=[]),
        *_arm_calls("full_grasp_pipeline", 1),
        LLMResponse(content="Peguei o cubo vermelho.", tool_calls=[]),
    ]
    loop = _make_loop(FakeProvider(responses), spot, tools)
    final_content, _, _ = await loop._run_agent_loop(
        [{"role": "user", "content": "look at the table first, then pick up the red cube"}])
    assert arm.executed == 1 and final_content.startswith("Peguei o cubo vermelho.")
    print("✓ pedido de manipulação respondido sem spot_arm -> um nudge, e o grasp acontece")


async def test_clarifying_question_is_not_nudged():
    spot = FakeSpotService()
    provider = FakeProvider([LLMResponse(content="Which cube do you mean?", tool_calls=[])])
    loop = _make_loop(provider, spot, ToolRegistry())
    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "pick it up"}])
    assert final_content == "Which cube do you mean?" and provider.calls == 1
    print("✓ pergunta de esclarecimento num pedido ambíguo -> sem nudge")


async def test_non_manipulation_request_is_not_nudged():
    spot = FakeSpotService()
    provider = FakeProvider([LLMResponse(content="Há três cubos na mesa.", tool_calls=[])])
    loop = _make_loop(provider, spot, ToolRegistry())
    final_content, _, _ = await loop._run_agent_loop([{"role": "user", "content": "what is on the table"}])
    assert provider.calls == 1
    print("✓ pedido sem manipulação -> sem nudge")


async def main() -> int:
    print("=" * 62)
    print("AgentLoop x SpotService.pending_grasp_verification — testes isolados")
    print("=" * 62)
    print()

    tests = [
        test_unverified_grasp_success_triggers_one_nudge_then_clears,
        test_unverified_grasp_ignored_after_nudge_gets_mechanical_caveat,
        test_unverified_grasp_caveat_applies_even_on_max_iterations,
        test_message_tool_mid_turn_gets_caveat_before_verification,
        test_no_pending_grasp_verification_is_a_no_op,
        test_empty_response_gets_one_nudge_to_continue,
        test_empty_response_twice_ends_turn,
        test_identical_failing_call_blocked_after_two_failures,
        test_successful_calls_are_never_blocked,
        test_failed_grasp_reported_as_success_gets_caveat,
        test_failed_grasp_with_failure_marker_is_left_alone,
        test_task_gates_reset_on_new_user_message,
        test_manipulation_request_answered_without_arm_gets_one_nudge,
        test_clarifying_question_is_not_nudged,
        test_non_manipulation_request_is_not_nudged,
    ]

    failed = 0
    for t in tests:
        try:
            await t()
        except Exception:
            import traceback
            print(f"✗ {t.__name__}: FAILED")
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 62)
    total = len(tests)
    if failed:
        print(f"{failed}/{total} FALHARAM.")
    else:
        print(f"Todos os {total} testes passaram.")
    print("=" * 62)
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

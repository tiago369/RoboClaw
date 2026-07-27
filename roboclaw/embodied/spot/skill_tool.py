"""
skill_tool.py
=============
SpotSkillTool — compõe ações primitivas já existentes (spot_base, spot_arm,
spot_perception, spot_location) em novas skills nomeadas e reutilizáveis,
em tempo de execução, sem alteração de código.

Isso abre o vocabulário de skills do agente (hoje fixo em quatro grupos de
ações pré-enumeradas — ver tools.py) sem reintroduzir o problema de
segurança/verificabilidade de geração de código livre: uma skill é sempre
uma sequência de passos {tool, action, kwargs}, e cada passo é validado
contra o `_valid_actions` já existente do tool alvo antes de ser salvo — o
mesmo mecanismo de validação que cada tool já usa para chamadas diretas do
LLM. Nenhum código novo é executado; apenas os tools já existentes são
chamados na ordem definida.

Integração: SpotSkillTool não reimplementa despacho — ele segura instâncias
já criadas dos outros quatro tools e chama `tool.execute(...)` diretamente,
reusando toda a lógica de validação, memória e formatação que cada um já
tem.

Parametrização: um valor de kwargs no formato exato "{nome}" é um espaço
reservado, substituído pelo `params` fornecido em run_skill — permite que
uma mesma skill definida uma vez ("ir e pegar {object_name}") seja
reutilizada para objetos/lugares diferentes em cada chamada, em vez de cada
composição precisar ser redefinida do zero para cada alvo concreto.
"""
from __future__ import annotations

import json
import re
from typing import Any

from roboclaw.embodied.spot.skill_library import SkillLibrary, SkillStep
from roboclaw.embodied.spot.tools import SpotTool

_SKILL_ACTIONS = ["define_skill", "run_skill", "list_skills", "delete_skill"]

_PARAM_RE = re.compile(r"^\{(\w+)\}$")


def _required_params(steps: list[dict]) -> set[str]:
    """Nomes de parâmetros referenciados por algum passo (valores no
    formato exato "{nome}"). Pura — não depende de tools nem de params
    de fato fornecidos, só inspeciona a definição da skill."""
    names: set[str] = set()
    for step in steps:
        for value in step.get("kwargs", {}).values():
            if isinstance(value, str):
                m = _PARAM_RE.match(value)
                if m:
                    names.add(m.group(1))
    return names


def _resolve_kwargs(kwargs: dict, params: dict) -> dict:
    """Substitui valores "{nome}" pelo correspondente em `params`. Valores
    que não casam o padrão exato passam intactos — parametrização é opt-in
    por valor, não por passo inteiro."""
    resolved = {}
    for key, value in kwargs.items():
        if isinstance(value, str):
            m = _PARAM_RE.match(value)
            if m:
                resolved[key] = params[m.group(1)]
                continue
        resolved[key] = value
    return resolved


class SpotSkillTool(SpotTool):
    """
    Define e executa skills compostas de ações já existentes dos outros
    tools do Spot.

    Ações:
      define_skill  — registra uma skill nomeada: name, steps (lista de
                       {tool, action, kwargs}), description opcional. Um
                       valor de kwargs "{nome}" vira um parâmetro da skill,
                       preenchido em run_skill. Cada passo é validado
                       contra as ações conhecidas do tool alvo antes de
                       salvar.
      run_skill     — executa uma skill salva, passo a passo, na ordem
                       definida, com params (opcional) para preencher os
                       espaços reservados dos passos. Falha antes de
                       executar qualquer passo se faltar algum parâmetro
                       exigido. Para no primeiro passo que falhar.
      list_skills   — lista as skills conhecidas, seus passos e os
                       parâmetros que cada uma exige.
      delete_skill  — remove uma skill salva.
    """

    _valid_actions = _SKILL_ACTIONS

    def __init__(
        self,
        spot_service: Any,
        skill_library: SkillLibrary,
        tool_registry: dict[str, SpotTool],
        episode_memory: Any = None,
    ) -> None:
        super().__init__(spot_service, episode_memory)
        self._lib = skill_library
        self._tools = tool_registry

    @property
    def name(self) -> str:
        return "spot_skill"

    @property
    def description(self) -> str:
        return (
            "Define e executa skills novas compostas de ações já existentes "
            "dos outros tools do Spot (spot_base, spot_arm, spot_perception, "
            "spot_location). Use define_skill quando uma tarefa útil não tem "
            "um tool dedicado, mas pode ser montada encadeando ações que já "
            "existem — a skill fica salva e reutilizável pelo nome depois. "
            "Um valor de kwargs no formato \"{nome}\" vira um parâmetro "
            "preenchido em run_skill via params, para reusar a mesma skill "
            "com alvos diferentes (ex: 'ir e pegar {object_name}'). "
            "Use run_skill para executar uma skill salva, list_skills para "
            "ver as disponíveis (com os parâmetros que cada uma exige), "
            "delete_skill para remover."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string", "enum": _SKILL_ACTIONS,
                    "description": "Ação de gerenciamento/execução de skill.",
                },
                "name": {
                    "type": "string",
                    "description": "Nome da skill. Obrigatório para todas as ações exceto list_skills.",
                },
                "steps": {
                    "type": "array",
                    "description": (
                        "Sequência de passos da skill, executados em ordem. "
                        "Obrigatório para define_skill."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "enum": ["spot_base", "spot_arm", "spot_perception", "spot_location"],
                                "description": "Tool que executa este passo.",
                            },
                            "action": {
                                "type": "string",
                                "description": "Ação desse tool a chamar (deve ser uma ação válida do tool).",
                            },
                            "kwargs": {
                                "type": "object",
                                "description": "Argumentos extras da ação (ex: distance_m, object_name).",
                            },
                        },
                        "required": ["tool", "action"],
                        "additionalProperties": False,
                    },
                },
                "description": {
                    "type": "string",
                    "description": "Descrição opcional da skill (para define_skill).",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Para run_skill: valores para os espaços reservados "
                        "\"{nome}\" usados pelos passos da skill. Veja os "
                        "parâmetros exigidos por uma skill em list_skills."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _execute_action(self, action: str, kwargs: dict) -> str:
        if action == "define_skill":
            return self._define_skill(kwargs)
        if action == "run_skill":
            return await self._run_skill(kwargs)
        if action == "list_skills":
            return self._list_skills()
        if action == "delete_skill":
            return self._delete_skill(kwargs)
        return f"Erro: ação '{action}' não tratada."

    # ------------------------------------------------------------------
    # define_skill
    # ------------------------------------------------------------------

    def _define_skill(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: define_skill requer name."
        steps_raw = kwargs.get("steps") or []
        if not steps_raw:
            return "Erro: define_skill requer steps (lista não vazia)."

        errors = self._validate_steps(steps_raw)
        if errors:
            return "Erro ao definir skill: " + "; ".join(errors)

        steps = [SkillStep.from_dict(s) for s in steps_raw]
        self._lib.save(name, steps, kwargs.get("description", ""))
        return f"Skill '{name}' definida com {len(steps)} passo(s)."

    def _validate_steps(self, steps_raw: list) -> list[str]:
        """Valida tool+action de cada passo contra os tools já registrados —
        garante que uma skill só pode compor ações que o agente já poderia
        chamar diretamente, sem abrir espaço para ações inventadas."""
        errors = []
        for i, step in enumerate(steps_raw, start=1):
            tool_name = step.get("tool")
            action = step.get("action")
            tool = self._tools.get(tool_name)
            if tool is None:
                errors.append(f"passo {i}: tool '{tool_name}' desconhecido")
            elif action not in tool._valid_actions:
                errors.append(f"passo {i}: ação '{action}' inválida para '{tool_name}'")
        return errors

    # ------------------------------------------------------------------
    # run_skill
    # ------------------------------------------------------------------

    async def _run_skill(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: run_skill requer name."
        skill = self._lib.get(name)
        if skill is None:
            return f"Skill '{name}' não encontrada. Use list_skills para ver as disponíveis."

        params = kwargs.get("params") or {}
        required = _required_params(skill["steps"])
        missing = required - params.keys()
        if missing:
            return (
                f"Erro: skill '{name}' requer o(s) parâmetro(s) "
                f"{', '.join(sorted(missing))}, não fornecido(s) em params. "
                "Nenhum passo foi executado."
            )

        log = []
        for i, step in enumerate(skill["steps"], start=1):
            tool = self._tools[step["tool"]]
            resolved_kwargs = _resolve_kwargs(step["kwargs"], params)
            result = await tool.execute(action=step["action"], **resolved_kwargs)
            rendered = result if isinstance(result, str) else "[resultado multimodal]"
            log.append(f"  {i}. {step['tool']}.{step['action']}: {rendered}")
            if isinstance(result, str) and result.startswith(("Erro", "Error")):
                return f"Skill '{name}' interrompida no passo {i}:\n" + "\n".join(log)

        self._store("run_skill", json.dumps({"status": "ok"}), {"skill_name": name})
        return f"Skill '{name}' executada com sucesso:\n" + "\n".join(log)

    # ------------------------------------------------------------------
    # list_skills / delete_skill
    # ------------------------------------------------------------------

    def _list_skills(self) -> str:
        skills = self._lib.list_all()
        if not skills:
            return "Nenhuma skill definida ainda. Use define_skill para criar uma."
        lines = ["Skills conhecidas:"]
        for s in skills:
            desc = f" — {s['description']}" if s.get("description") else ""
            steps_str = " → ".join(f"{st['tool']}.{st['action']}" for st in s["steps"])
            params = sorted(_required_params(s["steps"]))
            params_str = f" (params: {', '.join(params)})" if params else ""
            lines.append(f"  • '{s['name']}'{params_str}{desc}: {steps_str}")
        return "\n".join(lines)

    def _delete_skill(self, kwargs: dict) -> str:
        name = kwargs.get("name", "")
        if not name:
            return "Erro: delete_skill requer name."
        if self._lib.delete(name):
            return f"Skill '{name}' removida."
        return f"Skill '{name}' não encontrada."

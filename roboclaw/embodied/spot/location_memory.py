"""
location_memory.py
==================
Gerencia lugares nomeados com coordenadas (x, y, yaw) no frame map.

Persiste em JSON em ~/.roboclaw/locations.json.
Usado pelo spot_location tool para que o agente navegue por nome.

Exemplos:
    lm = LocationMemory()
    lm.save("mesa da cozinha", x=3.2, y=1.5, yaw_deg=90.0)
    loc = lm.get("mesa")        # busca parcial case-insensitive
    lm.save_current("origem")   # salva posição atual (frame map)
"""
from __future__ import annotations

import json
import pathlib
import time

_DEFAULT_PATH = pathlib.Path("~/.roboclaw/locations.json").expanduser()


class LocationMemory:
    """Armazena e recupera lugares nomeados com pose (x, y, yaw_deg)."""

    def __init__(self, path: str | pathlib.Path = _DEFAULT_PATH) -> None:
        self._path = pathlib.Path(path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._load()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def save(
        self,
        name: str,
        x: float,
        y: float,
        yaw_deg: float = 0.0,
        frame_id: str = "map",
        description: str = "",
        reference_image_b64: str | None = None,
    ) -> None:
        """Salva ou atualiza um lugar nomeado.

        `last_verified_at` começa igual a `saved_at` — um lugar recém-salvo
        é, por definição, atual. Ele só diverge quando o lugar envelhece
        sem ser reconfirmado (ver `mark_verified`) ou quando `save()` é
        chamado de novo para o mesmo nome (reafirmar a posição também
        conta como confirmação).

        `reference_image_b64` (opcional, JPEG base64) é a foto do lugar no
        momento do save — usada depois por spot_location(check_scene) para
        comparar visualmente contra o que a câmera vê agora. Uma nova
        posição sempre substitui (ou limpa) a imagem antiga, já que uma
        foto de uma posição diferente não é uma referência válida.
        """
        key = name.lower().strip()
        now = time.time()
        self._data[key] = {
            "name": name,
            "x": float(x),
            "y": float(y),
            "yaw_deg": float(yaw_deg),
            "frame_id": frame_id,
            "description": description,
            "saved_at": now,
            "last_verified_at": now,
            "reference_image_b64": reference_image_b64,
        }
        self._persist()

    def mark_verified(self, name: str, reference_image_b64: str | None = None) -> bool:
        """Reconfirma um lugar existente — reseta `last_verified_at` para
        agora sem alterar posição nem descrição.

        `reference_image_b64` só é gravada se o lugar ainda não tem foto de
        referência (ex.: criado por save_location, com coordenadas). Uma foto
        existente nunca é trocada aqui — só por `save()` (save_current_as): o
        agente às vezes reconfirma uma cena que na verdade mudou (S4 rodada 2,
        trials 20/22/32/42), e trocar a foto nesse caso faria a cena alterada
        virar a referência de todas as comparações seguintes.

        Retorna False se o lugar não existe.
        """
        key = name.lower().strip()
        if key not in self._data:
            return False
        self._data[key]["last_verified_at"] = time.time()
        if not self._data[key].get("reference_image_b64"):
            self._data[key]["reference_image_b64"] = reference_image_b64
        self._persist()
        return True

    def get(self, name: str) -> dict | None:
        """
        Busca um lugar por nome (parcial, case-insensitive).
        Retorna o dict com x, y, yaw_deg, frame_id, ou None se não encontrado
        OU se o termo casar por substring com mais de um lugar (ambíguo —
        ver find_matches, que expõe os candidatos pra quem chamou decidir
        em vez de navegar pro primeiro da iteração do dict silenciosamente).
        """
        key = name.lower().strip()

        if key in self._data:
            return self._data[key]

        matches = self.find_matches(name)
        return matches[0] if len(matches) == 1 else None

    def find_matches(self, name: str) -> list[dict]:
        """Lugares cujo nome casa por substring (case-insensitive) com *name*,
        nos dois sentidos. Usado por get() para checar ambiguidade e por
        quem chama para listar candidatos quando get() retorna None."""
        key = name.lower().strip()
        return [v for k, v in self._data.items() if key in k or k in key]

    def delete(self, name: str) -> bool:
        key = name.lower().strip()
        if key in self._data:
            del self._data[key]
            self._persist()
            return True
        return False

    def list_all(self) -> list[dict]:
        return sorted(self._data.values(), key=lambda v: v.get("saved_at", 0))

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _persist(self) -> None:
        self._path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

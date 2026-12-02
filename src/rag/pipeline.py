"""Etapa 3 · Arquitectura de recuperación aumentada (RAG).

Prueba: pytest tests/test_etapa3_rag.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .vector_store import Resultado

RESPUESTA_SIN_CONTEXTO = "No encuentro esa información en los documentos de la empresa."

PLANTILLA_PROMPT = """Eres un asistente útil y preciso. Responde la pregunta usando ÚNICAMENTE la información proporcionada en el contexto.
Cita la fuente entre corchetes al final de cada afirmación (por ejemplo: [fuente]).
Si la respuesta no está en el contexto, responde exactamente: "{sin_contexto}"

<contexto>
{contexto}
</contexto>

Pregunta: {pregunta}
Respuesta:"""


@dataclass
class RespuestaRAG:
    pregunta: str
    texto: str
    fuentes: list[str] = field(default_factory=list)
    resultados: list[Resultado] = field(default_factory=list)
    prompt: str = ""


def formatear_contexto(resultados: list[Resultado]) -> str:
    bloques = []
    for idx, res in enumerate(resultados, start=1):
        fuente = res.metadata.get("fuente", res.id)
        bloques.append(f"[{idx}] (fuente: {fuente})\n{res.texto}")
    return "\n".join(bloques)


def construir_prompt(pregunta: str, resultados: list[Resultado]) -> str:
    return PLANTILLA_PROMPT.format(
        sin_contexto=RESPUESTA_SIN_CONTEXTO,
        contexto=formatear_contexto(resultados),
        pregunta=pregunta,
    )


class PipelineRAG:
    def __init__(self, store, llm, k: int = 4, umbral: float = 0.25) -> None:
        self.store, self.llm, self.k, self.umbral = store, llm, k, umbral

    def recuperar(self, pregunta: str, filtro: dict | None = None) -> list[Resultado]:
        candidatos = self.store.buscar(pregunta, k=self.k, filtro=filtro)
        return [r for r in candidatos if r.score >= self.umbral]

    def responder(self, pregunta: str, filtro: dict | None = None) -> RespuestaRAG:
        relevantes = self.recuperar(pregunta, filtro=filtro)
        if not relevantes:
            return RespuestaRAG(
                pregunta=pregunta,
                texto=RESPUESTA_SIN_CONTEXTO,
                fuentes=[],
                resultados=[],
                prompt="",
            )
        prompt = construir_prompt(pregunta, relevantes)
        respuesta_txt = self.llm.generar(prompt)
        fuentes = list(dict.fromkeys(r.metadata.get("fuente", r.id) for r in relevantes))
        return RespuestaRAG(
            pregunta=pregunta,
            texto=respuesta_txt,
            fuentes=fuentes,
            resultados=relevantes,
            prompt=prompt,
        )


def indexar_documentos(store, documentos) -> int:
    docs = list(documentos)
    if not docs:
        return 0
    ids = [d.fuente for d in docs]
    textos = [d.texto for d in docs]
    metadatas = [dict(d.metadata) for d in docs]
    store.agregar(ids, textos, metadatas)
    return len(docs)


def indexar_fragmentos(store, documentos, tamano: int = 600, solapamiento: int = 100) -> int:
    from .chunking import fragmentar_documentos

    fragmentos = fragmentar_documentos(documentos, tamano=tamano, solapamiento=solapamiento)
    if not fragmentos:
        return 0
    store.agregar(
        [f.id for f in fragmentos],
        [f.texto for f in fragmentos],
        [dict(f.metadata) for f in fragmentos],
    )
    return len(fragmentos)

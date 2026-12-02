"""Etapa 5 · Caso organizacional: asistentes para Andina Logística.

Prueba: pytest tests/test_etapa5_caso.py
"""
from __future__ import annotations

from .config import get_config
from .documentos import cargar_documentos
from .embeddings import get_embedder
from .llm import get_llm
from .pipeline import RESPUESTA_SIN_CONTEXTO, PipelineRAG, RespuestaRAG, indexar_fragmentos
from .vector_store import ChromaVectorStore

AREAS = {
    "rrhh": "Talento Humano",
    "ti": "Tecnología",
    "finanzas": "Finanzas",
    "clientes": "Servicio al cliente",
}

PERFILES_VALIDOS = {"interno", "clientes"}


def crear_indice(store=None, reindexar: bool = False):
    cfg = get_config()
    if store is None:
        store = ChromaVectorStore(get_embedder(), cfg.chroma_dir, cfg.coleccion)
    if reindexar:
        store.reiniciar()
    if store.contar() == 0:
        documentos = cargar_documentos(cfg.docs_dir)
        indexar_fragmentos(store, documentos, cfg.chunk_size, cfg.chunk_overlap)
    return store


class Asistente:
    def __init__(self, store, llm=None, perfil: str = "interno") -> None:
        if perfil not in PERFILES_VALIDOS:
            raise ValueError(f"Perfil desconocido: {perfil!r}. Use {sorted(PERFILES_VALIDOS)}")
        cfg = get_config()
        self.store = store
        self.perfil = perfil
        self.llm = llm if llm is not None else get_llm()
        self._pipeline = PipelineRAG(
            store=store,
            llm=self.llm,
            k=cfg.top_k,
            umbral=cfg.umbral_similitud,
        )

    def responder(self, pregunta: str, area: str | None = None) -> RespuestaRAG:
        if self.perfil == "clientes":
            if area is not None and area != "clientes":
                return RespuestaRAG(pregunta=pregunta, texto=RESPUESTA_SIN_CONTEXTO)
            filtro = {"area": "clientes"}
        else:
            filtro = {"area": area} if area else None
        return self._pipeline.responder(pregunta, filtro=filtro)

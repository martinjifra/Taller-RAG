"""Etapa 2 · Bases de datos vectoriales y búsqueda por similitud.

Prueba: pytest tests/test_etapa2_vectores.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chromadb
import numpy as np

from .embeddings import similitud_coseno


@dataclass
class Resultado:
    id: str
    texto: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0  # similitud coseno: 1 = idéntico, 0 = nada en común


class MemoryVectorStore:
    """Almacén vectorial en memoria con búsqueda exacta (NumPy)."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._ids: list[str] = []
        self._textos: list[str] = []
        self._metadatas: list[dict] = []
        self._vectores: list[np.ndarray] = []
        self._indice_por_id: dict[str, int] = {}

    def agregar(self, ids: list[str], textos: list[str], metadatas: list[dict] | None = None) -> None:
        if not ids:
            return
        metas = metadatas if metadatas is not None else [{} for _ in ids]
        vectores = self.embedder.embed_many(textos)
        for idx, doc_id in enumerate(ids):
            meta = dict(metas[idx]) if metas[idx] else {}
            vec = vectores[idx]
            if doc_id in self._indice_por_id:
                pos = self._indice_por_id[doc_id]
                self._textos[pos] = textos[idx]
                self._metadatas[pos] = meta
                self._vectores[pos] = vec
            else:
                self._indice_por_id[doc_id] = len(self._ids)
                self._ids.append(doc_id)
                self._textos.append(textos[idx])
                self._metadatas.append(meta)
                self._vectores.append(vec)

    def contar(self) -> int:
        return len(self._ids)

    def buscar(self, consulta: str, k: int = 4, filtro: dict | None = None) -> list[Resultado]:
        if not self._ids or k <= 0:
            return []
        v_consulta = self.embedder.embed(consulta)
        candidatos: list[Resultado] = []
        for i, doc_id in enumerate(self._ids):
            meta = self._metadatas[i]
            if filtro and not all(meta.get(clave) == valor for clave, valor in filtro.items()):
                continue
            score = similitud_coseno(v_consulta, self._vectores[i])
            candidatos.append(
                Resultado(id=doc_id, texto=self._textos[i], metadata=dict(meta), score=score)
            )
        candidatos.sort(key=lambda r: r.score, reverse=True)
        return candidatos[:k]


class ChromaVectorStore:
    """Almacén vectorial persistente con ChromaDB."""

    def __init__(self, embedder, ruta: str, coleccion: str = "andina") -> None:
        self.embedder = embedder
        self._ruta = ruta
        self._nombre = coleccion
        self._client = chromadb.PersistentClient(path=ruta)
        self._coleccion = self._obtener_o_crear()

    def _obtener_o_crear(self):
        return self._client.get_or_create_collection(
            name=self._nombre,
            metadata={"hnsw:space": "cosine"},
        )

    def reiniciar(self) -> None:
        self._client.delete_collection(self._nombre)
        self._coleccion = self._obtener_o_crear()

    def agregar(self, ids: list[str], textos: list[str], metadatas: list[dict] | None = None) -> None:
        if not ids:
            return
        embeddings = self.embedder.embed_many(textos).tolist()
        kwargs: dict = {
            "ids": list(ids),
            "documents": list(textos),
            "embeddings": embeddings,
        }
        if metadatas is not None:
            metas_limpias = [dict(m) if m else {"_vacio": True} for m in metadatas]
            kwargs["metadatas"] = metas_limpias
        self._coleccion.upsert(**kwargs)

    def contar(self) -> int:
        return self._coleccion.count()

    def buscar(self, consulta: str, k: int = 4, filtro: dict | None = None) -> list[Resultado]:
        total = self.contar()
        if total == 0 or k <= 0:
            return []
        v_consulta = self.embedder.embed(consulta).tolist()
        kwargs: dict = {
            "query_embeddings": [v_consulta],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if filtro:
            if len(filtro) == 1:
                clave, valor = next(iter(filtro.items()))
                kwargs["where"] = {clave: valor}
            else:
                kwargs["where"] = {"$and": [{c: v} for c, v in filtro.items()]}

        res = self._coleccion.query(**kwargs)
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        resultados: list[Resultado] = []
        for doc_id, doc_txt, meta, dist in zip(ids, docs, metas, dists):
            meta_limpia = dict(meta) if meta else {}
            meta_limpia.pop("_vacio", None)
            score = float(1.0 - dist)
            resultados.append(
                Resultado(id=doc_id, texto=doc_txt, metadata=meta_limpia, score=score)
            )
        return resultados

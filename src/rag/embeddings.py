"""Etapa 1 · Representación vectorial de texto.

Un *embedding* convierte un texto en un vector de números de tamaño fijo.
Textos con significado parecido quedan cerca en ese espacio, y "cerca" se
mide con la similitud coseno.

Prueba: pytest tests/test_etapa1_embeddings.py
"""
from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np

from .config import get_config

STOPWORDS: set[str] = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuales", "cuando", "cuanto", "cuantos", "cuanta", "cuantas",
    "de", "del", "desde", "donde", "durante", "e", "el", "ella", "ellas", "ellos",
    "en", "entre", "era", "erais", "eran", "eras", "eres", "es", "esa", "esas",
    "ese", "eso", "esos", "esta", "estaba", "estaban", "estado", "estais", "estamos",
    "estan", "estar", "estas", "este", "esto", "estos", "estoy", "fue", "fueron",
    "fui", "fuimos", "ha", "habia", "habian", "habra", "han", "has", "hasta", "hay",
    "he", "hemos", "hube", "hubo", "la", "las", "le", "les", "lo", "los", "mas",
    "me", "mi", "mis", "mucho", "muchos", "muy", "nada", "ni", "no", "nos",
    "nosotras", "nosotros", "nuestra", "nuestras", "nuestro", "nuestros", "o",
    "os", "otra", "otras", "otro", "otros", "para", "pero", "poco", "por", "porque",
    "que", "quien", "quienes", "se", "sea", "sean", "segun", "ser", "sera", "si",
    "sido", "sin", "sobre", "sois", "somos", "son", "soy", "su", "sus", "suya",
    "suyas", "suyo", "suyos", "tambien", "tanto", "te", "tendremos", "tendra",
    "teneis", "tenemos", "tener", "tengo", "ti", "tiene", "tienen", "tienes",
    "todo", "todos", "tu", "tus", "tuya", "tuyas", "tuyo", "tuyos", "un", "una",
    "uno", "unos", "vosotras", "vosotros", "vuestra", "vuestras", "vuestro",
    "vuestros", "y", "ya", "yo",
}


def normalizar(texto: str) -> str:
    """Pasa a minúsculas y quita tildes: 'Vacación' -> 'vacacion'."""
    descompuesto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")


def tokenizar(texto: str) -> list[str]:
    """Palabras normalizadas, sin stopwords, recortadas a 5 letras."""
    palabras = re.findall(r"[a-z0-9]+", normalizar(texto))
    return [p[:5] for p in palabras if p not in STOPWORDS and len(p) > 1]


class HashEmbedder:
    """Embedding didáctico: bolsa de palabras proyectada con hashing."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texto: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenizar(texto):
            idx = zlib.crc32(token.encode("utf-8")) % self.dim
            vector[idx] += 1.0
        norma = float(np.linalg.norm(vector))
        if norma > 0:
            vector /= norma
        return vector

    def embed_many(self, textos: list[str]) -> np.ndarray:
        if not textos:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in textos])


class SentenceTransformerEmbedder:
    """Embedding neuronal con un modelo multilingüe de sentence-transformers."""

    def __init__(self, modelo: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.modelo_nombre = modelo
        self._model = SentenceTransformer(modelo)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texto: str) -> np.ndarray:
        vec = self._model.encode(texto, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def embed_many(self, textos: list[str]) -> np.ndarray:
        if not textos:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(textos, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(backend: str | None = None):
    """Crea el embedder según la configuración (EMBEDDING_BACKEND)."""
    cfg = get_config()
    seleccion = (backend or cfg.embedding_backend).lower()
    if seleccion == "hash":
        return HashEmbedder()
    if seleccion == "local":
        return SentenceTransformerEmbedder(cfg.embedding_model)
    raise ValueError(f"Backend de embedding no soportado: {seleccion}")


def similitud_coseno(a: np.ndarray, b: np.ndarray) -> float:
    """cos(θ) = (a · b) / (|a| |b|)."""
    norma_a = float(np.linalg.norm(a))
    norma_b = float(np.linalg.norm(b))
    if norma_a == 0.0 or norma_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norma_a * norma_b))


def mas_similares(consulta: str, textos: list[str], embedder, k: int = 3) -> list[tuple[int, float]]:
    """Los k textos más parecidos a la consulta como (índice, similitud)."""
    if not textos or k <= 0:
        return []
    v_consulta = embedder.embed(consulta)
    matriz = embedder.embed_many(textos)
    resultados = [
        (i, similitud_coseno(v_consulta, matriz[i]))
        for i in range(len(textos))
    ]
    resultados.sort(key=lambda par: par[1], reverse=True)
    return resultados[:k]

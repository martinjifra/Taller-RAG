"""Carga de las fuentes de datos propias de la organización (etapas 3 y 4)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pypdf import PdfReader

EXTENSIONES = {".md", ".txt", ".pdf"}


@dataclass
class Documento:
    fuente: str          # nombre del archivo, se usa para citar
    texto: str           # contenido sin el front matter
    metadata: dict = field(default_factory=dict)


def separar_front_matter(contenido: str) -> tuple[dict, str]:
    """Separa el bloque '--- clave: valor ---' del resto del texto."""
    texto_norm = contenido.replace("\r\n", "\n")
    if not texto_norm.startswith("---\n"):
        return {}, texto_norm.strip()
    partes = texto_norm.split("\n---\n", 1)
    if len(partes) < 2:
        return {}, texto_norm.strip()
    bloque_yaml = partes[0][4:]
    cuerpo = partes[1].strip()
    meta = yaml.safe_load(bloque_yaml) or {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, cuerpo


def leer_pdf(ruta: Path) -> str:
    """Extrae el texto de un PDF página por página."""
    reader = PdfReader(str(ruta))
    paginas = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in paginas if p)


def leer_archivo(ruta: Path) -> str:
    if ruta.suffix.lower() == ".pdf":
        return leer_pdf(ruta)
    return ruta.read_text(encoding="utf-8")


def cargar_documentos(carpeta: str | Path) -> list[Documento]:
    """Lee todos los archivos soportados de la carpeta, en orden alfabético."""
    base = Path(carpeta)
    documentos: list[Documento] = []
    for ruta in sorted(base.iterdir()):
        if not ruta.is_file() or ruta.suffix.lower() not in EXTENSIONES:
            continue
        crudo = leer_archivo(ruta)
        meta, texto = separar_front_matter(crudo)
        meta_doc = dict(meta)
        meta_doc["fuente"] = ruta.name
        documentos.append(Documento(fuente=ruta.name, texto=texto, metadata=meta_doc))
    return documentos

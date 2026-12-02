"""Etapa 4 · Preparación y segmentación de documentos (chunking).

Prueba: pytest tests/test_etapa4_segmentacion.py
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Fragmento:
    id: str
    texto: str
    metadata: dict = field(default_factory=dict)


def limpiar_texto(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    lineas = [re.sub(r"[ \t]+", " ", linea).strip() for linea in texto.split("\n")]
    unido = "\n".join(lineas)
    unido = re.sub(r"\n{3,}", "\n\n", unido)
    return unido.strip()


def dividir_por_secciones(texto: str) -> list[tuple[str, str]]:
    secciones: list[tuple[str, str]] = []
    seccion_actual = ""
    buffer: list[str] = []

    for linea in texto.splitlines():
        strip_l = linea.strip()
        if strip_l.startswith("# ") and not strip_l.startswith("## "):
            # Encabezado de nivel 1 (título del documento): cierra buffer previo si existe
            cuerpo = limpiar_texto("\n".join(buffer))
            if cuerpo:
                secciones.append((seccion_actual, cuerpo))
            buffer = []
            seccion_actual = ""
        elif strip_l.startswith("## "):
            cuerpo = limpiar_texto("\n".join(buffer))
            if cuerpo or seccion_actual:
                secciones.append((seccion_actual, cuerpo))
            seccion_actual = strip_l[3:].strip()
            buffer = []
        else:
            buffer.append(linea)

    cuerpo = limpiar_texto("\n".join(buffer))
    if cuerpo or seccion_actual:
        secciones.append((seccion_actual, cuerpo))

    return secciones if secciones else [("", limpiar_texto(texto))]


def dividir_por_caracteres(texto: str, tamano: int, solapamiento: int) -> list[str]:
    if tamano <= 0 or solapamiento < 0 or solapamiento >= tamano:
        raise ValueError("Se requiere tamano > 0 y 0 <= solapamiento < tamano")

    limpio = limpiar_texto(texto)
    if not limpio:
        return []
    if len(limpio) <= tamano:
        return [limpio]

    trozos: list[str] = []
    inicio = 0
    n = len(limpio)

    while inicio < n:
        # Ajustar inicio para no arrancar en medio de una palabra tras retroceder
        if inicio > 0 and not limpio[inicio - 1].isspace():
            sig_espacio = limpio.find(" ", inicio)
            if sig_espacio != -1 and sig_espacio < inicio + tamano // 2:
                inicio = sig_espacio + 1
        while inicio < n and limpio[inicio].isspace():
            inicio += 1
        if inicio >= n:
            break

        fin = min(inicio + tamano, n)
        if fin < n and not limpio[fin].isspace():
            corte = limpio.rfind(" ", inicio, fin)
            if corte > inicio:
                fin = corte

        trozo = limpio[inicio:fin].strip()
        if trozo:
            trozos.append(trozo)
        if fin >= n:
            break

        nuevo_inicio = max(inicio + 1, fin - solapamiento)
        inicio = nuevo_inicio

    return trozos


def _extraer_titulo(texto: str, metadata: dict) -> str:
    if metadata.get("titulo"):
        return str(metadata["titulo"]).strip()
    for linea in texto.splitlines():
        s = linea.strip()
        if s.startswith("# ") and not s.startswith("## "):
            return s[2:].strip()
    return ""


def fragmentar_documento(documento, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    titulo = _extraer_titulo(documento.texto, documento.metadata)
    secciones = dividir_por_secciones(documento.texto)
    fragmentos: list[Fragmento] = []
    contador = 0

    for seccion, cuerpo in secciones:
        if not cuerpo:
            continue
        if titulo and seccion:
            prefijo = f"{titulo} > {seccion}\n"
        elif seccion:
            prefijo = f"{seccion}\n"
        elif titulo:
            prefijo = f"{titulo}\n"
        else:
            prefijo = ""

        espacio_cuerpo = max(80, tamano - len(prefijo))
        solap_cuerpo = min(solapamiento, espacio_cuerpo // 2)
        trozos = dividir_por_caracteres(cuerpo, tamano=espacio_cuerpo, solapamiento=solap_cuerpo)

        for trozo in trozos:
            texto_final = f"{prefijo}{trozo}"[:tamano].strip()
            meta = dict(documento.metadata)
            meta["fuente"] = documento.fuente
            if seccion:
                meta["seccion"] = seccion
            fragmentos.append(
                Fragmento(
                    id=f"{documento.fuente}#chunk-{contador}",
                    texto=texto_final,
                    metadata=meta,
                )
            )
            contador += 1

    return fragmentos


def fragmentar_documentos(documentos, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    todos: list[Fragmento] = []
    for doc in documentos:
        todos.extend(fragmentar_documento(doc, tamano=tamano, solapamiento=solapamiento))
    return todos

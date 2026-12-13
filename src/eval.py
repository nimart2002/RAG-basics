"""Evaluación cuantitativa del sistema RAG.

Ejecuta todas las preguntas de queries/preguntas_eval.json contra el
sistema y compara la fuente obtenida con la fuente_esperada (o comprueba
que el sistema se abstiene cuando fuente_esperada es null, es decir,
cuando la pregunta está fuera de corpus a propósito).

Permite comparar configuraciones (p. ej. distintos valores de TOP_K)
pasando un --top-k distinto en cada ejecución desde main.py.
"""

import json
import time

from config import BASE_DIR, QUERIES_DIR
from src.generate import responder

PREGUNTAS_FILE = QUERIES_DIR / "preguntas_eval.json"
RESULTADOS_FILE = BASE_DIR / "entregables" / "resultados_evaluacion.md"


def cargar_preguntas() -> list[dict]:
    with open(PREGUNTAS_FILE, encoding="utf-8") as f:
        return json.load(f)["preguntas"]


def evaluar_pregunta(pregunta: dict, coleccion, top_k: int) -> dict:
    esperada = pregunta["fuente_esperada"]

    inicio = time.perf_counter()
    resultado = responder(pregunta["texto"], coleccion=coleccion, top_k=top_k)
    tiempo_s = time.perf_counter() - inicio

    abstuvo = resultado["error"] is not None
    if esperada is None:
        acierto = abstuvo  # correcto si se abstiene en una pregunta fuera de corpus
    else:
        acierto = (not abstuvo) and (esperada in resultado["fuentes"])

    return {
        "id": pregunta["id"],
        "texto": pregunta["texto"],
        "fuente_esperada": esperada,
        "fuentes_obtenidas": resultado["fuentes"],
        "abstuvo": abstuvo,
        "acierto": acierto,
        "tiempo_s": round(tiempo_s, 3),
    }


def ejecutar_evaluacion(coleccion, top_k: int) -> list[dict]:
    preguntas = cargar_preguntas()
    return [evaluar_pregunta(p, coleccion, top_k) for p in preguntas]


def calcular_resumen(resultados: list[dict]) -> dict:
    total = len(resultados)
    aciertos = sum(r["acierto"] for r in resultados)

    in_corpus = [r for r in resultados if r["fuente_esperada"] is not None]
    fuera_corpus = [r for r in resultados if r["fuente_esperada"] is None]

    tiempo_medio = (sum(r["tiempo_s"] for r in resultados) / total) if total else 0.0

    return {
        "total": total,
        "aciertos": aciertos,
        "precision_global": (aciertos / total) if total else 0.0,
        "precision_in_corpus": (
            sum(r["acierto"] for r in in_corpus) / len(in_corpus)
        ) if in_corpus else None,
        "precision_abstencion": (
            sum(r["acierto"] for r in fuera_corpus) / len(fuera_corpus)
        ) if fuera_corpus else None,
        "tiempo_medio_s": round(tiempo_medio, 3),
    }


def _pct(valor) -> str:
    return f"{valor:.0%}" if valor is not None else "N/A"


def formatear_tabla_markdown(resultados: list[dict], stats: dict, top_k: int) -> str:
    lineas = [
        f"# Resultados de evaluación (TOP_K={top_k})",
        "",
        f"- Preguntas totales: {stats['total']}",
        f"- Aciertos: {stats['aciertos']} ({_pct(stats['precision_global'])})",
        f"- Precisión en preguntas del corpus: {_pct(stats['precision_in_corpus'])}",
        f"- Precisión en abstención (preguntas fuera de corpus): {_pct(stats['precision_abstencion'])}",
        f"- Tiempo medio por consulta: {stats['tiempo_medio_s']}s",
        "",
        "| ID | Pregunta | Esperada | Obtenidas | Acierto | Tiempo (s) |",
        "|---|---|---|---|---|---|",
    ]
    for r in resultados:
        esperada = r["fuente_esperada"] or "(abstención)"
        obtenidas = ", ".join(r["fuentes_obtenidas"]) or "(ninguna)"
        marca = "OK" if r["acierto"] else "FALLO"
        texto_corto = r["texto"][:60] + ("..." if len(r["texto"]) > 60 else "")
        lineas.append(
            f"| {r['id']} | {texto_corto} | {esperada} | {obtenidas} | {marca} | {r['tiempo_s']} |"
        )
    return "\n".join(lineas)
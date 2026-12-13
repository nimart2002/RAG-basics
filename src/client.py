"""Cliente compartido de la API de Gemini.

Un único cliente para todo el proyecto (embeddings y generación lo
comparten), en vez de que cada módulo cree el suyo por separado.
"""

import time

from google import genai
from google.genai import errors

from config import GEMINI_API_KEY

_client: genai.Client | None = None

MAX_REINTENTOS = 3
ESPERA_BASE_S = 20
CODIGOS_RECUPERABLES = (429, 503)


def get_client() -> genai.Client:
    """Cliente Gemini perezoso: se crea una sola vez en todo el proceso."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "Falta GEMINI_API_KEY. Copia .env.example a .env y rellénala."
            )
        _client = genai.Client()
    return _client


def llamar_con_reintentos(func, *args, **kwargs):
    """Ejecuta una llamada a la API de Gemini reintentando ante errores
    transitorios (límite de cuota 429, servicio sobrecargado 503), en vez de
    dejar que interrumpan la aplicación de forma abrupta. Cualquier otro
    error (p. ej. una clave inválida) se propaga de inmediato.
    """
    for intento in range(MAX_REINTENTOS):
        try:
            return func(*args, **kwargs)
        except errors.APIError as error:
            codigo = getattr(error, "status_code", None) or getattr(error, "code", None)
            ultimo_intento = intento == MAX_REINTENTOS - 1
            if codigo not in CODIGOS_RECUPERABLES or ultimo_intento:
                raise
            espera = ESPERA_BASE_S * (intento + 1)
            print(
                f"  Límite o sobrecarga de la API (código {codigo}). "
                f"Esperando {espera}s (intento {intento + 1}/{MAX_REINTENTOS})..."
            )
            time.sleep(espera)
"""
Síntese de voz (Text-to-Speech) com gTTS, gerada em memória (io.BytesIO).
Acessibilidade: pessoas com baixa alfabetização podem OUVIR as explicações.
"""
from __future__ import annotations

import io
import re
from typing import Optional

try:
    from gtts import gTTS
    GTTS_DISPONIVEL = True
except Exception:  # noqa: BLE001
    gTTS = None
    GTTS_DISPONIVEL = False

LIMITE_CARACTERES = 1500


def preparar_texto_fala(texto: str) -> str:
    """Troca símbolos por palavras para a leitura em voz alta ficar natural."""
    t = texto or ""
    t = re.sub(r"R\$\s*(\d[\d\.]*),(\d{2})", r"\1 reais e \2 centavos", t)
    t = re.sub(r"R\$\s*(\d[\d\.]*)", r"\1 reais", t)
    t = t.replace(" e 00 centavos", "")
    t = re.sub(r"(\d+(?:,\d+)?)\s*%", r"\1 por cento", t)
    t = t.replace("×", " vezes ").replace("÷", " dividido por ").replace(" − ", " menos ")
    t = re.sub(r"[*#_`>\[\]{}]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > LIMITE_CARACTERES:
        t = t[:LIMITE_CARACTERES].rsplit(" ", 1)[0] + "."
    return t


def gerar_audio(texto: str, lento: bool = False) -> Optional[bytes]:
    """
    Converte texto em MP3 (bytes) usando gTTS em português do Brasil.
    Retorna None se não houver texto, pacote ou internet.
    """
    if not GTTS_DISPONIVEL:
        return None
    fala = preparar_texto_fala(texto)
    if not fala:
        return None
    try:
        buffer = io.BytesIO()
        gTTS(text=fala, lang="pt", tld="com.br", slow=lento).write_to_fp(buffer)
        buffer.seek(0)
        return buffer.getvalue()
    except Exception:  # noqa: BLE001 - sem internet ou serviço fora do ar
        return None

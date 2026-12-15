"""
Serviço de inferência do Machine Learning clássico (scikit-learn).

- Carrega os modelos .joblib treinados por ml/train_models.py
- Auto-boot: se os arquivos não existirem, dispara o treino em uma thread
  em background (start_background_training) e aguarda (ensure_models).
- Expõe funções simples para a interface:
    classificar_complexidade(texto)  -> termômetro de dificuldade
    recomendar_acao(...)             -> decisão pedagógica adaptativa
"""
from __future__ import annotations

import json
import threading
from typing import Dict, Optional

import numpy as np
import joblib

from ml.features import (FEATURE_NAMES, explicar_dificuldade, extract_text_features,
                         features_to_vector)
from ml.train_models import (ADAPTIVE_FEATURES, ADAPTIVE_MODEL_PATH, COMPLEXITY_MODEL_PATH,
                             METRICS_PATH, train_all)

# Nome amigável de cada classe de complexidade (termômetro)
COMPLEXIDADE_INFO = {
    "simples": {"nome": "Leitura Simples", "cor": "#C8E6C9"},
    "atencao": {"nome": "Atenção", "cor": "#F5E6A8"},
    "complexo": {"nome": "Burocrático-Complexo", "cor": "#F4C7C3"},
}

NIVEL_NOME = {1: "Básico", 2: "Intermediário", 3: "Avançado"}

ACAO_INFO = {
    "reforco_basico": {"nome": "Reforço"},
    "manter_nivel": {"nome": "Manter nível"},
    "avancar_nivel": {"nome": "Avançar"},
}

_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
_erro_treino: Optional[str] = None


def modelos_existem() -> bool:
    return COMPLEXITY_MODEL_PATH.exists() and ADAPTIVE_MODEL_PATH.exists()


def _treinar_seguro() -> None:
    global _erro_treino
    try:
        train_all(verbose=True)
        _erro_treino = None
    except Exception as exc:  # noqa: BLE001 - queremos registrar qualquer falha
        _erro_treino = f"{type(exc).__name__}: {exc}"


def start_background_training(force: bool = False) -> Optional[threading.Thread]:
    """Inicia o treino em background se os modelos não existem (ou se force=True)."""
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return _thread
        if modelos_existem() and not force:
            return None
        _thread = threading.Thread(target=_treinar_seguro, name="trilha-tche-train", daemon=True)
        _thread.start()
        return _thread


def ensure_models(timeout: float = 300) -> bool:
    """Garante que os modelos existem (treina em background e espera, se preciso)."""
    if modelos_existem():
        return True
    t = start_background_training()
    if t is not None:
        t.join(timeout=timeout)
    return modelos_existem()


def ultimo_erro_treino() -> Optional[str]:
    return _erro_treino


def _versao_compativel() -> bool:
    """Modelos .joblib só são confiáveis na mesma versão do scikit-learn usada no treino."""
    try:
        import sklearn
        meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return meta.get("sklearn_version") == sklearn.__version__
    except Exception:  # noqa: BLE001
        return False


def carregar_modelos() -> Dict[str, dict]:
    """
    Carrega os dois pacotes .joblib ({'model', 'feature_names', 'classes'}).
    Se a versão do scikit-learn mudou ou o arquivo estiver corrompido, retreina (leva segundos).
    """
    ensure_models()
    if not _versao_compativel():
        train_all(verbose=False)
    try:
        return {
            "complexidade": joblib.load(COMPLEXITY_MODEL_PATH),
            "adaptativo": joblib.load(ADAPTIVE_MODEL_PATH),
        }
    except Exception:  # noqa: BLE001
        train_all(verbose=False)
        return {
            "complexidade": joblib.load(COMPLEXITY_MODEL_PATH),
            "adaptativo": joblib.load(ADAPTIVE_MODEL_PATH),
        }


def carregar_metricas() -> Optional[dict]:
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Modelo 1: complexidade do texto
# ---------------------------------------------------------------------------
def classificar_complexidade(texto: str, modelos: Dict[str, dict]) -> dict:
    """
    Retorna:
      {
        "classe": "complexo",
        "nome": "Burocrático-Complexo", "cor": "#F4C7C3",
        "probabilidades": {"simples": 0.05, "atencao": 0.15, "complexo": 0.80},
        "features": {...},
        "motivos": ["Frases longas ...", ...]
      }
    """
    pacote = modelos["complexidade"]
    modelo = pacote["model"]
    feats = extract_text_features(texto)
    X = np.array([features_to_vector(feats)])
    probas = modelo.predict_proba(X)[0]
    classes = [str(c) for c in modelo.classes_]
    prob_dict = {c: round(float(p), 4) for c, p in zip(classes, probas)}
    classe = classes[int(np.argmax(probas))]
    info = COMPLEXIDADE_INFO.get(classe, {"nome": classe, "cor": "#FFFFFF"})
    return {
        "classe": classe,
        **info,
        "probabilidades": {c: prob_dict.get(c, 0.0) for c in COMPLEXIDADE_INFO},
        "features": feats,
        "motivos": explicar_dificuldade(texto, feats),
    }


# ---------------------------------------------------------------------------
# Modelo 2: recomendação adaptativa
# ---------------------------------------------------------------------------
def recomendar_acao(taxa_acerto: float, tempo_medio: float, nivel_atual: int,
                    sequencia_acertos: int, modelos: Dict[str, dict]) -> dict:
    """
    Avalia o vetor [taxa_acerto, tempo_medio, nivel_atual, sequencia_acertos]
    e devolve a ação pedagógica + o próximo nível sugerido.
    """
    pacote = modelos["adaptativo"]
    modelo = pacote["model"]
    vetor = [float(taxa_acerto), float(tempo_medio), float(nivel_atual), float(sequencia_acertos)]
    probas = modelo.predict_proba(np.array([vetor]))[0]
    classes = [str(c) for c in modelo.classes_]
    acao = classes[int(np.argmax(probas))]

    if acao == "avancar_nivel":
        proximo = min(3, nivel_atual + 1)
    elif acao == "reforco_basico":
        proximo = max(1, nivel_atual - 1)
    else:
        proximo = nivel_atual

    return {
        "acao": acao,
        "probabilidades": {c: round(float(p), 4) for c, p in zip(classes, probas)},
        "vetor": dict(zip(ADAPTIVE_FEATURES, vetor)),
        "nivel_atual": nivel_atual,
        "proximo_nivel": proximo,
        "mensagem": mensagem_badge(acao, nivel_atual, proximo),
    }


def mensagem_badge(acao: str, nivel_atual: int, proximo: int) -> str:
    nome = NIVEL_NOME.get(proximo, str(proximo))
    if acao == "avancar_nivel" and proximo > nivel_atual:
        return f"IA Adaptativa: subindo para o nível {nome} com base no seu ritmo!"
    if acao == "avancar_nivel":
        return f"IA Adaptativa: você já está no nível mais alto ({nome}). Siga firme!"
    if acao == "reforco_basico" and proximo < nivel_atual:
        return f"IA Adaptativa: vamos reforçar a base no nível {nome}, sem pressa."
    if acao == "reforco_basico":
        return f"IA Adaptativa: vamos praticar mais um pouco no nível {nome}, no seu tempo."
    return f"IA Adaptativa: mantendo o nível {nome}. Você está no caminho certo!"


__all__ = [
    "COMPLEXIDADE_INFO", "NIVEL_NOME", "ACAO_INFO", "FEATURE_NAMES",
    "modelos_existem", "start_background_training", "ensure_models", "carregar_modelos",
    "carregar_metricas", "classificar_complexidade", "recomendar_acao", "ultimo_erro_treino",
]

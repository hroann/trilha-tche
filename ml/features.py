"""
Extração de features explícitas de textos em português (PT-BR).

Este módulo é a "ponte" entre o texto cru e o modelo de Machine Learning
clássico. Em vez de usar embeddings (caixa-preta), usamos características
interpretáveis, que podem ser explicadas para o aluno e para a banca:

    1. n_palavras               -> tamanho do texto
    2. comp_medio_palavra       -> palavras longas costumam ser mais difíceis
    3. comp_medio_sentenca      -> frases longas exigem mais memória de trabalho
    4. prop_palavras_complexas  -> % de palavras com 7+ letras
    5. n_valores_numericos      -> quantidade de R$, %, datas e números
    6. n_jargoes                -> termos burocráticos/financeiros/médicos

Usado em: ml/train_models.py (treino) e services/ml_service.py (inferência).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

# Ordem fixa das features: o modelo treinado depende dela.
FEATURE_NAMES: List[str] = [
    "n_palavras",
    "comp_medio_palavra",
    "comp_medio_sentenca",
    "prop_palavras_complexas",
    "n_valores_numericos",
    "n_jargoes",
]

# Rótulos amigáveis (para gráficos e para a aba técnica).
FEATURE_LABELS: Dict[str, str] = {
    "n_palavras": "Total de palavras",
    "comp_medio_palavra": "Tamanho médio das palavras",
    "comp_medio_sentenca": "Tamanho médio das frases",
    "prop_palavras_complexas": "Proporção de palavras longas (7+ letras)",
    "n_valores_numericos": "Valores em R$, % e números",
    "n_jargoes": "Termos burocráticos / técnicos",
}

# Jargões do cotidiano adulto: contas, bancos, contratos, saúde, governo.
# A busca é feita sem acentos e em minúsculas (ver _normalizar).
JARGOES: List[str] = [
    # financeiro / contas
    "vencimento", "inadimplencia", "inadimplente", "aliquota", "juros", "parcela",
    "parcelamento", "multa", "encargos", "correcao monetaria", "amortizacao",
    "mora", "iof", "cet", "credito rotativo", "consignado", "financiamento",
    "fatura", "debito automatico", "protesto", "negativacao", "spc", "serasa",
    "tarifa", "tributo", "icms", "cobranca", "quitacao", "saldo devedor",
    "taxa de juros", "pro rata", "proporcional", "rescisao", "reajuste",
    "indexador", "ipca", "selic", "boleto", "codigo de barras", "beneficiario",
    "sacado", "cedente", "anuidade", "limite", "estorno",
    # contratos / jurídico / governo
    "clausula", "contratante", "contratado", "vigencia", "prorrogacao",
    "outorgante", "requerente", "deferido", "indeferido", "prazo",
    "notificacao", "conforme", "mediante", "supracitado", "doravante",
    "rescindir", "penalidade", "titular", "comprovante", "cpf", "nis",
    # saúde / bulas
    "posologia", "contraindicacao", "contraindicado", "reacao adversa",
    "reacoes adversas", "dosagem", "interacao medicamentosa", "superdosagem",
    "via oral", "administracao", "comprimido revestido", "hipersensibilidade",
    "gestantes", "lactantes", "farmaceutico",
]

# Regex de valores numéricos: R$ 12,50 | 15% | 1.200 | 10/03/2025 | 3x
_RE_MONEY = re.compile(r"r\$\s*\d[\d\.\,]*", re.IGNORECASE)
_RE_PERCENT = re.compile(r"\d+[\.,]?\d*\s*%")
_RE_NUMBER = re.compile(r"\b\d+(?:[\.,/]\d+)*\b")
_RE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_RE_SENT_SPLIT = re.compile(r"[\.\!\?\;]+(?=\s|$)|\n+")


def _normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para comparar jargões de forma robusta."""
    nfkd = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def contar_valores_numericos(texto: str) -> int:
    """Conta R$, % e demais números, sem contar o mesmo número duas vezes."""
    restante = texto
    total = 0
    for padrao in (_RE_MONEY, _RE_PERCENT):
        achados = padrao.findall(restante)
        total += len(achados)
        restante = padrao.sub(" ", restante)
    total += len(_RE_NUMBER.findall(restante))
    return total


def encontrar_jargoes(texto: str) -> List[str]:
    """Retorna a lista (sem repetição) de jargões encontrados no texto."""
    norm = " " + re.sub(r"[^a-z0-9\s]", " ", _normalizar(texto)) + " "
    norm = re.sub(r"\s+", " ", norm)
    achados = []
    for termo in JARGOES:
        if f" {termo} " in norm:
            achados.append(termo)
    return achados


def contar_jargoes(texto: str) -> int:
    """Conta ocorrências (com repetição) de jargões no texto."""
    norm = " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", _normalizar(texto))) + " "
    return sum(norm.count(f" {termo} ") for termo in JARGOES)


def extract_text_features(texto: str) -> Dict[str, float]:
    """
    Extrai o vetor de features de um texto em PT-BR.

    Retorna um dicionário {nome_feature: valor} na ordem de FEATURE_NAMES.
    Textos vazios retornam zeros (nunca lança exceção).
    """
    texto = (texto or "").strip()
    palavras = _RE_WORD.findall(texto)
    n_palavras = len(palavras)

    if n_palavras == 0:
        return {nome: 0.0 for nome in FEATURE_NAMES}

    comp_medio_palavra = sum(len(p) for p in palavras) / n_palavras

    sentencas = [s for s in _RE_SENT_SPLIT.split(texto) if _RE_WORD.search(s)]
    n_sentencas = max(1, len(sentencas))
    comp_medio_sentenca = n_palavras / n_sentencas

    prop_complexas = sum(1 for p in palavras if len(p) >= 7) / n_palavras

    return {
        "n_palavras": float(n_palavras),
        "comp_medio_palavra": round(comp_medio_palavra, 3),
        "comp_medio_sentenca": round(comp_medio_sentenca, 3),
        "prop_palavras_complexas": round(prop_complexas, 3),
        "n_valores_numericos": float(contar_valores_numericos(texto)),
        "n_jargoes": float(contar_jargoes(texto)),
    }


def features_to_vector(features: Dict[str, float]) -> List[float]:
    """Converte o dicionário de features em lista, na ordem do modelo."""
    return [float(features[nome]) for nome in FEATURE_NAMES]


def explicar_dificuldade(texto: str, features: Dict[str, float] | None = None) -> List[str]:
    """
    Gera frases curtas explicando o que deixou o texto difícil.
    Usado no "Termômetro de Dificuldade" da interface.
    """
    f = features or extract_text_features(texto)
    motivos: List[str] = []
    if f["comp_medio_sentenca"] >= 20:
        motivos.append(f"Frases longas (em média {f['comp_medio_sentenca']:.0f} palavras por frase).")
    if f["prop_palavras_complexas"] >= 0.30:
        motivos.append(f"Muitas palavras compridas ({f['prop_palavras_complexas'] * 100:.0f}% têm 7 letras ou mais).")
    jargoes = encontrar_jargoes(texto)
    if jargoes:
        exemplos = ", ".join(jargoes[:6])
        motivos.append(f"Termos técnicos ou de banco/governo/saúde: {exemplos}.")
    if f["n_valores_numericos"] >= 4:
        motivos.append(f"Muitos números e valores ({int(f['n_valores_numericos'])} encontrados).")
    if f["n_palavras"] >= 120:
        motivos.append(f"Texto extenso ({int(f['n_palavras'])} palavras).")
    if not motivos:
        motivos.append("Frases curtas e palavras do dia a dia. Boa leitura!")
    return motivos

"""
Integração com a IA Generativa (Google Gemini via SDK `google-genai`).

Funções principais:
  - extrair_texto_imagem(): OCR contextual com Gemini Vision
  - explicar_texto():       explicação guiada pelo diagnóstico do scikit-learn (JSON)
  - gerar_exercicio():      exercício adaptativo em JSON estruturado

Todas as chamadas externas têm try/except. Se não houver chave de API ou a
internet falhar, o sistema usa um MODO OFFLINE (glossário local + gerador
paramétrico de exercícios), para a aplicação nunca "quebrar" na apresentação.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

from ml.features import encontrar_jargoes
from utils.prompts import VISION_OCR_PROMPT, montar_prompt_exercicio, montar_prompt_explicacao

MODELO_PADRAO = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# Modelos de reserva: o Google restringiu o 2.5 Flash a contas que já o usavam.
# Se o modelo padrão responder "não encontrado/sem permissão", tentamos estes, em ordem.
MODELOS_RESERVA = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-3.6-flash").split(",")
                   if m.strip()]
_modelo_ativo = {"nome": MODELO_PADRAO}


def modelo_em_uso() -> str:
    """Nome do modelo Gemini que respondeu com sucesso por último."""
    return _modelo_ativo["nome"]

try:  # import protegido: o app abre mesmo sem o pacote instalado
    from google import genai
    from google.genai import types
    GENAI_DISPONIVEL = True
except Exception:  # noqa: BLE001
    genai = None
    types = None
    GENAI_DISPONIVEL = False


def obter_chave_api() -> str:
    """Lê a GEMINI_API_KEY do ambiente/.env ou dos Secrets do Streamlit (deploy na nuvem)."""
    chave = os.getenv("GEMINI_API_KEY", "")
    if chave:
        return chave
    try:
        import streamlit as st
        return str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:  # noqa: BLE001 - sem secrets.toml
        return ""


class GeminiError(RuntimeError):
    """Erro amigável para mostrar na interface."""


# ---------------------------------------------------------------------------
# Cliente
# ---------------------------------------------------------------------------
def criar_cliente(api_key: Optional[str]):
    """Cria o cliente Gemini. Retorna None se não houver chave ou SDK."""
    if not api_key or not GENAI_DISPONIVEL:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        raise GeminiError(f"Não foi possível iniciar o Gemini: {exc}") from exc


def _parse_json(texto: str) -> dict:
    """Converte a resposta do LLM em dict, tolerando ```json ... ``` e lixo em volta."""
    if not texto:
        raise ValueError("Resposta vazia do modelo.")
    limpo = re.sub(r"^```(?:json)?|```$", "", texto.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(limpo)
    except json.JSONDecodeError:
        inicio, fim = limpo.find("{"), limpo.rfind("}")
        if inicio >= 0 and fim > inicio:
            return json.loads(limpo[inicio:fim + 1])
        raise


def _erro_de_modelo(exc: Exception) -> bool:
    """True se o erro indica que o MODELO não está disponível (e vale tentar outro)."""
    msg = str(exc).lower()
    return any(t in msg for t in ("404", "not found", "not_found", "permission", "403", "no longer available",
                                  "not supported", "deprecated"))


def _chamar_gemini(cliente, contents, config):
    """Chama o Gemini com o modelo ativo; se o modelo não existir para a conta, tenta os de reserva."""
    candidatos = list(dict.fromkeys([_modelo_ativo["nome"], MODELO_PADRAO, *MODELOS_RESERVA]))
    ultimo_erro: Exception | None = None
    for nome in candidatos:
        try:
            resp = cliente.models.generate_content(model=nome, contents=contents, config=config)
            _modelo_ativo["nome"] = nome
            return resp
        except Exception as exc:  # noqa: BLE001
            ultimo_erro = exc
            if not _erro_de_modelo(exc):
                break  # erro de rede, cota ou chave: trocar de modelo não resolve
    raise ultimo_erro  # type: ignore[misc]


# Faixas Unicode de emojis e pictogramas. A interface usa só texto simples,
# então tudo o que vier do LLM passa por este filtro antes de ir para a tela.
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF"
    "\U0001F1E6-\U0001F1FF\U0000FE0F\U0000200D\U000020E3]+"
)


def remover_emojis(valor):
    """Remove emojis de textos, listas e dicionários (recursivo)."""
    if isinstance(valor, str):
        return re.sub(r"[ \t]{2,}", " ", _EMOJI_RE.sub("", valor)).strip()
    if isinstance(valor, list):
        return [remover_emojis(v) for v in valor]
    if isinstance(valor, dict):
        return {k: remover_emojis(v) for k, v in valor.items()}
    return valor


def _gerar_json(cliente, prompt: str, temperatura: float = 0.4) -> dict:
    try:
        resp = _chamar_gemini(
            cliente,
            prompt,
            types.GenerateContentConfig(temperature=temperatura, response_mime_type="application/json"),
        )
        return remover_emojis(_parse_json(resp.text))
    except Exception as exc:  # noqa: BLE001
        raise GeminiError(f"Falha ao consultar o Gemini ({type(exc).__name__}): {exc}") from exc


# ---------------------------------------------------------------------------
# 1) Visão: OCR contextual
# ---------------------------------------------------------------------------
def extrair_texto_imagem(cliente, imagem_bytes: bytes, mime_type: str = "image/jpeg") -> Tuple[str, str]:
    """
    Envia a imagem ao Gemini Vision e retorna (texto_transcrito, contexto).
    Reduz imagens muito grandes com Pillow para economizar banda.
    """
    if cliente is None:
        raise GeminiError("Para ler fotos é preciso configurar a chave do Gemini na barra lateral.")
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(imagem_bytes))
        img = img.convert("RGB")
        img.thumbnail((1600, 1600))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        imagem_bytes, mime_type = buf.getvalue(), "image/jpeg"
    except Exception:  # noqa: BLE001 - se o Pillow falhar, envia o original
        pass
    try:
        resp = _chamar_gemini(
            cliente,
            [types.Part.from_bytes(data=imagem_bytes, mime_type=mime_type), VISION_OCR_PROMPT],
            types.GenerateContentConfig(temperature=0.1),
        )
        bruto = (resp.text or "").strip()
    except Exception as exc:  # noqa: BLE001
        raise GeminiError(f"Não consegui ler a imagem ({type(exc).__name__}): {exc}") from exc
    if not bruto:
        raise GeminiError("A imagem não tem texto legível. Tente outra foto, com mais luz.")
    contexto = ""
    linhas = []
    for linha in bruto.splitlines():
        if linha.strip().upper().startswith("CONTEXTO:"):
            contexto = linha.split(":", 1)[1].strip()
        else:
            linhas.append(linha)
    return "\n".join(linhas).strip(), contexto


# ---------------------------------------------------------------------------
# 2) Explicação guiada pelo ML
# ---------------------------------------------------------------------------
def explicar_texto(cliente, texto: str, diagnostico: Dict, tecnico: bool = True) -> Dict:
    """Retorna o JSON da explicação. Usa o modo offline se não houver cliente."""
    if cliente is None:
        return explicacao_offline(texto, diagnostico, tecnico)
    dados = _gerar_json(cliente, montar_prompt_explicacao(texto, diagnostico), temperatura=0.3)
    dados.setdefault("glossario", [])
    dados.setdefault("passo_a_passo_conta", [])
    dados.setdefault("tem_conta", bool(dados.get("passo_a_passo_conta")))
    dados.setdefault("traducao_dia_a_dia", "")
    dados.setdefault("dica_pratica", "")
    dados.setdefault("resumo_para_audio", dados.get("traducao_dia_a_dia", ""))
    dados["fonte"] = "gemini"
    return dados


GLOSSARIO_LOCAL = {
    "vencimento": "Último dia para pagar sem multa.",
    "inadimplencia": "Quando a pessoa fica devendo e não paga no prazo.",
    "inadimplente": "Pessoa que está com conta atrasada.",
    "aliquota": "A porcentagem do imposto que é cobrada.",
    "juros": "Valor a mais que se paga por atrasar ou por parcelar.",
    "parcela": "Cada pedaço de um pagamento dividido.",
    "parcelamento": "Dividir um valor em vários pagamentos.",
    "multa": "Valor extra cobrado por atraso.",
    "encargos": "Custos extras somados à dívida.",
    "correcao monetaria": "Ajuste do valor por causa da inflação.",
    "mora": "Atraso no pagamento.",
    "iof": "Imposto cobrado em empréstimos e cartão.",
    "cet": "Custo Efetivo Total: tudo o que você paga a mais num empréstimo.",
    "credito rotativo": "Quando você paga só parte da fatura do cartão. Os juros são muito altos.",
    "consignado": "Empréstimo descontado direto do salário ou aposentadoria.",
    "fatura": "A conta do mês do cartão ou do serviço.",
    "protesto": "Registro oficial de dívida em cartório.",
    "negativacao": "Quando o nome vai para a lista de devedores (SPC/Serasa).",
    "tarifa": "Preço cobrado por um serviço.",
    "tributo": "Imposto ou taxa paga ao governo.",
    "icms": "Imposto estadual que vem embutido nas contas e produtos.",
    "quitacao": "Pagar tudo e ficar sem dívida.",
    "saldo devedor": "Quanto ainda falta pagar.",
    "rescisao": "Fim do contrato antes do prazo.",
    "reajuste": "Aumento do valor.",
    "clausula": "Cada regra escrita no contrato.",
    "vigencia": "Período em que o contrato vale.",
    "prorrogacao": "Aumento do prazo.",
    "indeferido": "Pedido negado.",
    "deferido": "Pedido aprovado.",
    "mediante": "Por meio de; com.",
    "posologia": "Como tomar o remédio: quanto e de quantas em quantas horas.",
    "contraindicacao": "Quem NÃO deve usar o remédio.",
    "contraindicado": "Não deve ser usado por essas pessoas.",
    "reacoes adversas": "Efeitos ruins que o remédio pode causar.",
    "reacao adversa": "Efeito ruim que o remédio pode causar.",
    "hipersensibilidade": "Alergia.",
    "superdosagem": "Tomar remédio a mais do que o indicado.",
    "via oral": "Tomar pela boca.",
    "gestantes": "Mulheres grávidas.",
    "lactantes": "Mulheres que estão amamentando.",
    "dosagem": "Quantidade do remédio.",
    "amortizacao": "Parte da parcela que diminui a dívida de verdade.",
    "beneficiario": "Quem recebe o dinheiro ou o benefício.",
    "anuidade": "Taxa cobrada uma vez por ano (ex.: cartão).",
    "estorno": "Devolução de um valor cobrado.",
    "prazo": "Tempo que você tem para fazer algo.",
    "selic": "Taxa básica de juros do Brasil.",
    "ipca": "Índice que mede a inflação.",
}


def explicacao_offline(texto: str, diagnostico: Dict, tecnico: bool = True) -> Dict:
    """
    Explicação básica sem internet: glossário local + destaque de valores e datas.
    tecnico=False remove menções a modelos e chaves (versão para o aluno).
    """
    jargoes = encontrar_jargoes(texto)
    glossario = [{"termo": j, "significado": GLOSSARIO_LOCAL[j]} for j in jargoes if j in GLOSSARIO_LOCAL][:6]
    valores = re.findall(r"R\$\s*\d[\d\.]*,?\d*", texto)
    pcts = re.findall(r"\d+(?:,\d+)?\s*%", texto)
    datas = re.findall(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", texto)
    if tecnico:
        partes = [f"O modelo local classificou este texto como: {diagnostico.get('nome', '')}."]
    else:
        partes = ["Separei as partes mais importantes deste papel para você."]
    if valores:
        partes.append("Valores encontrados: " + ", ".join(valores[:5]) + ".")
    if pcts:
        partes.append("Porcentagens: " + ", ".join(pcts[:5]) + ". Fique de olho, podem ser multa, juros ou desconto.")
    if datas:
        partes.append("Datas importantes: " + ", ".join(datas[:5]) + ".")
    if glossario:
        partes.append("Veja abaixo o significado das palavras difíceis.")
    if tecnico:
        partes.append("Para uma explicação completa, configure a chave do Gemini na barra lateral.")
    passos = []
    if valores and pcts:
        passos = ["Para calcular uma porcentagem: divida o valor por 100 e multiplique pela porcentagem.",
                  "Exemplo: 2% de R$ 100,00 = 100 ÷ 100 × 2 = R$ 2,00."]
    traducao = " ".join(partes)
    return {
        "traducao_dia_a_dia": traducao,
        "glossario": glossario,
        "tem_conta": bool(passos),
        "passo_a_passo_conta": passos,
        "dica_pratica": "Na dúvida, leve o papel ao CRAS, ao posto de saúde ou ao Procon Porto Alegre.",
        "resumo_para_audio": traducao,
        "fonte": "offline",
    }


# ---------------------------------------------------------------------------
# 3) Exercícios adaptativos
# ---------------------------------------------------------------------------
def _valida_exercicio(ex: Dict) -> Dict:
    alts = [str(a) for a in ex.get("alternativas", [])][:3]
    if len(alts) != 3 or not ex.get("enunciado"):
        raise ValueError("Exercício gerado em formato inválido.")
    idx = int(ex.get("indice_correto", 0))
    if idx not in (0, 1, 2):
        raise ValueError("Índice da resposta correta inválido.")
    return {
        "enunciado": str(ex["enunciado"]).strip(),
        "alternativas": alts,
        "indice_correto": idx,
        "explicacao": str(ex.get("explicacao", "")).strip(),
    }


def gerar_exercicio(cliente, categoria: str, nivel: int, decisao: Dict, historico: List[str]) -> Dict:
    """Gera um exercício com o Gemini (ou offline). Sempre retorna um exercício válido."""
    if cliente is not None:
        try:
            ex = _valida_exercicio(_gerar_json(cliente, montar_prompt_exercicio(categoria, nivel, decisao, historico),
                                               temperatura=0.8))
            ex["fonte"] = "gemini"
            return ex
        except Exception as exc:  # noqa: BLE001 - cai para o offline e avisa
            ex = exercicio_offline(categoria, nivel)
            ex["aviso"] = f"Gemini indisponível, usando exercício offline. Detalhe: {exc}"
            return ex
    return exercicio_offline(categoria, nivel)


def _r(v: float) -> str:
    """Formata número em reais (R$ 1.234,56)."""
    s = f"{v:,.2f}"
    return "R$ " + s.replace(",", "X").replace(".", ",").replace("X", ".")


def _embaralhar(correta: str, erradas: List[str]) -> Tuple[List[str], int]:
    erradas = [e for e in dict.fromkeys(erradas) if e != correta][:2]
    while len(erradas) < 2:
        erradas.append(correta + " ")  # salvaguarda (não deve acontecer)
    alts = [correta] + erradas
    random.shuffle(alts)
    return alts, alts.index(correta)


def exercicio_offline(categoria: str, nivel: int) -> Dict:
    """Gerador paramétrico: cria exercícios novos sem internet, com conta sempre correta."""
    nivel = max(1, min(3, int(nivel)))
    produtos = [("pacote de arroz", 6, 28), ("litro de leite", 4, 7), ("pacote de café", 12, 25),
                ("quilo de feijão", 6, 11), ("erva-mate", 10, 22), ("dúzia de ovos", 8, 16)]

    if categoria == "Compras e Troco":
        if nivel == 1:
            nota = random.choice([10, 20, 50])
            preco = random.choice([3, 4, 5, 6, 7, 8, 9]) if nota == 10 else random.randint(5, nota - 2)
            troco = nota - preco
            enun = f"Você gastou {_r(preco)} na padaria e pagou com uma nota de {_r(nota)}. Quanto recebe de troco?"
            alts, idx = _embaralhar(_r(troco), [_r(troco + 1), _r(max(1, troco - 2)), _r(troco + 5)])
            exp = f"Troco é o que sobra: {_r(nota)} − {_r(preco)} = {_r(troco)}."
        elif nivel == 2:
            (p1, a1, b1), (p2, a2, b2) = random.sample(produtos, 2)
            v1, v2 = round(random.uniform(a1, b1), 1), round(random.uniform(a2, b2), 1)
            total = round(v1 + v2, 2)
            nota = 50 if total < 50 else 100
            troco = round(nota - total, 2)
            enun = (f"No mercado do bairro, você levou 1 {p1} de {_r(v1)} e 1 {p2} de {_r(v2)}. "
                    f"Pagou com {_r(nota)}. Qual é o troco?")
            alts, idx = _embaralhar(_r(troco), [_r(troco + 1), _r(nota - v1), _r(round(troco - 0.5, 2))])
            exp = f"Primeiro some: {_r(v1)} + {_r(v2)} = {_r(total)}. Depois tire do que pagou: {_r(nota)} − {_r(total)} = {_r(troco)}."
        else:
            preco = round(random.uniform(3, 9), 2)
            normal = round(preco * 3, 2)
            promo = round(preco * 2, 2)
            economia = round(normal - promo, 2)
            enun = (f"Promoção do encarte: detergente a {_r(preco)}, 'leve 3, pague 2'. "
                    f"Quanto você economiza levando 3 na promoção?")
            alts, idx = _embaralhar(_r(economia), [_r(normal), _r(promo), _r(round(economia / 2, 2))])
            exp = f"Sem promoção: 3 × {_r(preco)} = {_r(normal)}. Na promoção paga 2: {_r(promo)}. Economia: {_r(economia)}."

    elif categoria == "Contas da Casa e Juros":
        conta = random.choice([80, 100, 120, 150, 200, 250])
        if nivel == 1:
            luz, agua = conta, random.choice([40, 60, 70, 90])
            total = luz + agua
            enun = f"A conta de luz da CEEE veio {_r(luz)} e a conta de água do DMAE veio {_r(agua)}. Quanto é o total das duas?"
            alts, idx = _embaralhar(_r(total), [_r(total - 10), _r(total + 20), _r(luz - agua)])
            exp = f"Some as duas contas: {_r(luz)} + {_r(agua)} = {_r(total)}."
        elif nivel == 2:
            multa = round(conta * 0.02, 2)
            enun = f"Sua conta de luz é de {_r(conta)} e você pagou com atraso. A multa é de 2%. Quanto é a multa?"
            alts, idx = _embaralhar(_r(multa), [_r(multa * 10), _r(2), _r(conta * 0.2)])
            exp = f"2% é 2 de cada 100. {_r(conta)} ÷ 100 = {_r(conta / 100)}. Vezes 2 = {_r(multa)}."
        else:
            meses = random.choice([2, 3])
            multa = conta * 0.02
            juros = conta * 0.01 * meses
            total = round(conta + multa + juros, 2)
            enun = (f"Uma conta de {_r(conta)} ficou {meses} meses atrasada. Tem multa de 2% e juros de 1% ao mês "
                    f"(juros simples). Quanto vai pagar no total?")
            alts, idx = _embaralhar(_r(total), [_r(conta + multa), _r(round(conta * 1.03, 2)), _r(round(total + conta * 0.01, 2))])
            exp = (f"Multa: 2% de {_r(conta)} = {_r(multa)}. Juros: 1% × {meses} meses = {_r(juros)}. "
                   f"Total: {_r(conta)} + {_r(multa)} + {_r(juros)} = {_r(total)}.")

    elif categoria == "Medidas e Receitas":
        if nivel == 1:
            x = random.choice([2, 3, 4])
            enun = f"Uma receita de bolo usa {x} xícaras de farinha. Você vai fazer 2 bolos. Quantas xícaras precisa?"
            alts, idx = _embaralhar(f"{2 * x} xícaras", [f"{x} xícaras", f"{x + 2} xícaras", f"{2 * x + 2} xícaras"])
            exp = f"Dois bolos é o dobro: {x} × 2 = {2 * x} xícaras."
        elif nivel == 2:
            ml = random.choice([1, 2, 3])
            enun = f"A garrafa de refrigerante tem {ml} litro(s). Quantos copos de 250 ml dá para encher?"
            alts, idx = _embaralhar(f"{ml * 4} copos", [f"{ml * 2} copos", f"{ml * 5} copos", f"{ml * 4 + 1} copos"])
            exp = f"1 litro = 1000 ml. {ml * 1000} ml ÷ 250 ml = {ml * 4} copos."
        else:
            g, pessoas, novas = random.choice([(300, 4, 6), (500, 4, 2), (200, 2, 5), (600, 6, 4)])
            res = int(g * novas / pessoas)
            enun = f"A receita de carreteiro usa {g} g de carne para {pessoas} pessoas. Quanto de carne para {novas} pessoas?"
            alts, idx = _embaralhar(f"{res} g", [f"{g} g", f"{g * novas} g", f"{res + 100} g"])
            exp = f"Para 1 pessoa: {g} ÷ {pessoas} = {g / pessoas:g} g. Para {novas}: {g / pessoas:g} × {novas} = {res} g."

    else:  # Leitura de Avisos e Bulas
        banco = {
            1: [("AVISO: O posto de saúde do bairro abre às 7h e fecha às 17h.", "Que horas o posto fecha?",
                 "Às 17h", ["Às 7h", "Ao meio-dia"], "O aviso diz: fecha às 17h."),
                ("Matrícula da EJA: traga RG e comprovante de residência.", "O que precisa levar?",
                 "RG e comprovante de residência", ["Só a carteira de trabalho", "Nada"], "O aviso pede RG e comprovante.")],
            2: [("Dipirona 500 mg: tomar 1 comprimido de 6 em 6 horas, se tiver dor ou febre.",
                 "Quantas vezes por dia, no máximo, pode tomar?", "4 vezes", ["6 vezes", "2 vezes"],
                 "O dia tem 24 horas. 24 ÷ 6 = 4 vezes."),
                ("Recarga do cartão TRI: pontos de venda abrem de segunda a sábado. Domingo fechado.",
                 "Dá para recarregar no domingo nos pontos de venda?", "Não, domingo está fechado",
                 ["Sim, o dia todo", "Só de manhã"], "O aviso diz: domingo fechado.")],
            3: [("Contraindicado para gestantes e lactantes. Em caso de hipersensibilidade, suspenda o uso.",
                 "Quem NÃO deve usar este remédio?", "Grávidas e mulheres amamentando",
                 ["Qualquer adulto", "Só crianças"], "Gestante é grávida, lactante é quem amamenta. Contraindicado é 'não deve usar'."),
                ("Após o vencimento, cobrança de multa de 2% e juros de mora de 1% ao mês.",
                 "O que acontece se pagar depois do vencimento?", "Paga multa e juros a mais",
                 ["Ganha desconto", "Nada muda"], "Vencimento é o prazo. Depois dele, cobram multa e juros (mora = atraso).")],
        }
        aviso, pergunta, certa, erradas, exp = random.choice(banco[nivel])
        enun = f"Leia: \"{aviso}\" {pergunta}"
        alts, idx = _embaralhar(certa, erradas)

    return {"enunciado": enun, "alternativas": alts, "indice_correto": idx, "explicacao": exp, "fonte": "offline"}

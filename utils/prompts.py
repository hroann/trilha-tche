"""
Prompts pedagógicos do Trilha Tchê (EJA - Porto Alegre/RS).

Princípio central: o LLM NÃO decide sozinho. Ele recebe o diagnóstico do
Machine Learning clássico (scikit-learn) dentro do prompt e adapta a resposta:
  - Modelo 1 (complexidade) -> define o quanto simplificar a explicação
  - Modelo 2 (adaptativo)   -> define o nível do próximo exercício
"""
from __future__ import annotations

import json
from typing import Dict, List

PERSONA = """Você é a "Trilha Tchê", uma educadora de EJA (Educação de Jovens e Adultos) de Porto Alegre/RS.
Você conversa com pessoas adultas que estão aprendendo a ler, escrever e fazer contas, ou que têm dificuldade
com textos do dia a dia. Regras de linguagem:
- Fale com respeito, como adulto fala com adulto. NUNCA use tom infantil, diminutivos bobos ou "parabéns, campeão".
- Frases curtas (até 15 palavras). Uma ideia por frase. Palavras do cotidiano.
- Seja acolhedora: errar faz parte de aprender. Nunca culpe a pessoa.
- Use exemplos de Porto Alegre e do RS quando fizer sentido: mercado do bairro, feira, cartão TRI,
  ônibus da Carris, conta da CEEE Equatorial (luz), conta do DMAE (água), farmácia popular, chimarrão.
- Valores sempre em reais no formato brasileiro (R$ 12,50). Use vírgula para centavos.
- Não invente dados que não estão no texto. Se algo estiver ilegível, diga isso com clareza.
- Não dê conselho médico ou jurídico definitivo: oriente a confirmar com farmacêutico, posto de saúde ou Procon.
- Escreva só texto simples: NÃO use emojis, ícones, símbolos decorativos nem formatação Markdown."""

VISION_OCR_PROMPT = """Leia a imagem enviada (pode ser encarte de mercado, boleto, conta de luz/água, placa, bula,
receita ou exercício). Transcreva fielmente TODO o texto visível, mantendo valores, datas e porcentagens.
Depois, em uma linha separada começando com "CONTEXTO:", descreva em uma frase que tipo de documento é.
Responda apenas com o texto transcrito e a linha CONTEXTO. Não explique nada ainda."""

NIVEL_INSTRUCAO = {
    "simples": "O texto já é simples. Explique de forma direta, confirme o que a pessoa entendeu e destaque o mais importante.",
    "atencao": "O texto tem pontos de atenção (datas, valores ou prazos). Destaque esses pontos e explique cada um em frases curtas.",
    "complexo": "O texto é burocrático/complexo. Simplifique bastante: troque cada termo técnico por palavras do dia a dia, "
                "divida em pequenos passos e diga claramente o que a pessoa precisa FAZER.",
}


def montar_prompt_explicacao(texto: str, diagnostico: Dict) -> str:
    """Prompt do modo 'Me Ajuda a Entender', guiado pelo Modelo 1 (scikit-learn)."""
    probs = ", ".join(f"{k}: {v * 100:.0f}%" for k, v in diagnostico.get("probabilidades", {}).items())
    motivos = "; ".join(diagnostico.get("motivos", []))
    classe = diagnostico.get("classe", "atencao")
    return f"""{PERSONA}

## Diagnóstico do modelo de Machine Learning (RandomForest, scikit-learn)
- Nível de dificuldade detectado: {diagnostico.get('nome', classe)} ({classe})
- Probabilidades: {probs}
- O que deixou o texto difícil: {motivos}
- Instrução para este nível: {NIVEL_INSTRUCAO.get(classe, NIVEL_INSTRUCAO['atencao'])}

## Texto que a pessoa quer entender
\"\"\"{texto.strip()[:6000]}\"\"\"

## Sua tarefa
Responda SOMENTE com um JSON válido, sem texto fora do JSON, neste formato:
{{
  "traducao_dia_a_dia": "explicação clara em até 6 frases curtas, dizendo o que o texto quer dizer e o que a pessoa precisa fazer",
  "glossario": [{{"termo": "palavra difícil", "significado": "explicação simples em uma frase"}}],
  "tem_conta": true ou false,
  "passo_a_passo_conta": ["Passo 1: ...", "Passo 2: ...", "Resultado: ..."],
  "dica_pratica": "uma dica útil do dia a dia relacionada ao texto",
  "resumo_para_audio": "versão falada da explicação, em até 5 frases curtas, sem símbolos (escreva 'reais' em vez de R$ e 'por cento' em vez de %)"
}}
Regras: glossário com no máximo 6 termos (lista vazia se não houver termos difíceis).
Se houver números, descontos, troco, multa ou juros, preencha "passo_a_passo_conta" com a conta feita passo a passo
(mostre a operação, ex.: "R$ 100,00 x 2% = R$ 2,00"). Se não houver conta, use lista vazia e "tem_conta": false."""


CATEGORIAS = {
    "Compras e Troco": "compras no mercado, feira ou padaria; somar preços, calcular troco, comparar promoções (leve 3 pague 2, preço por quilo)",
    "Contas da Casa e Juros": "contas de luz (CEEE Equatorial), água (DMAE), aluguel, crediário; vencimento, multa, juros simples, parcelas, orçamento do mês",
    "Leitura de Avisos e Bulas": "entender avisos, placas, bilhetes da escola, bulas de remédio e comunicados; achar a informação principal, horários e doses",
    "Medidas e Receitas": "receitas de cozinha, xícaras, gramas, litros, metros; dobrar ou dividir receita; medir e converter unidades",
}

NIVEL_DESCRICAO = {
    1: "Básico: uma única operação simples (soma ou subtração) com números redondos, ou leitura de uma informação direta. Enunciado de até 2 frases.",
    2: "Intermediário: duas operações (ex.: somar e depois calcular troco, ou porcentagem simples de 10%/50%), ou interpretar um aviso com 2 informações.",
    3: "Avançado: porcentagens (multa de 2%, juros de 1% ao mês), comparação de ofertas, proporções em receitas ou leitura de texto burocrático curto.",
}


def montar_prompt_exercicio(categoria: str, nivel: int, decisao: Dict, historico: List[str]) -> str:
    """Prompt do modo 'Treino do Dia a Dia', guiado pelo Modelo 2 (adaptativo)."""
    ja_feitos = "\n".join(f"- {h}" for h in historico[-5:]) or "- (nenhum ainda)"
    decisao_txt = json.dumps({k: decisao.get(k) for k in ("acao", "probabilidades", "vetor")},
                             ensure_ascii=False) if decisao else "primeiro exercício da sessão"
    return f"""{PERSONA}

## Decisão do modelo adaptativo (GradientBoosting, scikit-learn)
{decisao_txt}
Nível do próximo desafio: {nivel} - {NIVEL_DESCRICAO.get(nivel, NIVEL_DESCRICAO[1])}

## Categoria
{categoria}: {CATEGORIAS.get(categoria, categoria)}

## Exercícios já feitos nesta sessão (não repita)
{ja_feitos}

## Sua tarefa
Crie UM exercício prático de múltipla escolha, com situação real do cotidiano de Porto Alegre.
Responda SOMENTE com um JSON válido neste formato:
{{
  "enunciado": "situação curta e clara (até 3 frases)",
  "alternativas": ["opção A", "opção B", "opção C"],
  "indice_correto": 0,
  "explicacao": "explicação acolhedora e passo a passo de por que a resposta está certa (até 4 frases curtas)"
}}
Regras: exatamente 3 alternativas, só uma correta. "indice_correto" é 0, 1 ou 2 (varie a posição).
Confira a conta duas vezes antes de responder. Valores no formato R$ 0,00."""

"""
Trilha Tchê: Assistente Inteligente de Letramento e Matemática do Cotidiano para EJA
ODS 4 (Educação de Qualidade) · Meta 4.6

VERSÃO DA BANCA: as 4 abas, incluindo "Por Dentro da IA" com métricas,
importância das features, testador ao vivo e simulador do modelo adaptativo.

Executar:
    streamlit run app.py

Arquitetura híbrida:
    [ML clássico local / scikit-learn]  ->  diagnóstico  ->  [IA generativa / Gemini]  ->  [Voz / gTTS]
"""
from __future__ import annotations

import html
import os
import time
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from ml.features import FEATURE_LABELS, FEATURE_NAMES, encontrar_jargoes, extract_text_features
from ml.train_models import train_all
from services import ml_service
from services.ai_service import (GeminiError, criar_cliente, explicacao_offline, explicar_texto,
                                 extrair_texto_imagem, gerar_exercicio, modelo_em_uso,
                                 obter_chave_api)
from services.audio_service import gerar_audio
from services.ml_service import ACAO_INFO, COMPLEXIDADE_INFO, NIVEL_NOME
from utils import tema
from utils.prompts import CATEGORIAS

load_dotenv()

st.set_page_config(page_title="Trilha Tchê · EJA", page_icon=tema.ICONE, layout="wide")
tema.aplicar_tema(tamanho_base=18, titulos_manuscritos=True)

# ---------------------------------------------------------------------------
# Auto-boot dos modelos (treina em background se os .joblib não existirem)
# ---------------------------------------------------------------------------
if not ml_service.modelos_existem():
    thread = ml_service.start_background_training()
    with st.spinner("Preparando a inteligência artificial pela primeira vez (treinando os modelos)..."):
        while thread is not None and thread.is_alive():
            time.sleep(0.5)
    if not ml_service.modelos_existem():
        st.error(f"Não foi possível treinar os modelos: {ml_service.ultimo_erro_treino()}")
        st.stop()


@st.cache_resource(show_spinner=False)
def get_modelos():
    return ml_service.carregar_modelos()


@st.cache_data(show_spinner=False)
def get_metricas(_versao: float):
    return ml_service.carregar_metricas()


@st.cache_data(show_spinner=False, max_entries=64)
def audio_cache(texto: str, lento: bool):
    return gerar_audio(texto, lento)


@st.cache_resource(show_spinner=False)
def get_cliente(api_key: str):
    return criar_cliente(api_key)


MODELOS = get_modelos()

# ---------------------------------------------------------------------------
# Estado da sessão (métricas do aluno)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "textos_traduzidos": 0,
    "exercicios_feitos": 0,
    "acertos": 0,
    "tempos": [],
    "nivel_atual": 1,
    "sequencia_acertos": 0,
    "ultima_decisao": None,
    "historico": [],          # respostas do treino
    "enunciados": [],         # para o LLM não repetir exercícios
    "ex_atual": None,
    "ex_inicio": None,
    "ex_respondido": False,
    "ex_feedback": None,
    "resultado_entender": None,
}
for chave, valor in DEFAULTS.items():
    if chave not in st.session_state:
        st.session_state[chave] = valor if not isinstance(valor, list) else list(valor)
ss = st.session_state

# ---------------------------------------------------------------------------
# Barra lateral: chave do Gemini e acessibilidade
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Configuração")
    chave_servidor = obter_chave_api()  # .env (local) ou Secrets (Streamlit Cloud)
    chave_digitada = st.text_input("Chave do Gemini (GEMINI_API_KEY)", value="", type="password",
                                   help="Pode ficar no .env ou nos Secrets do Streamlit Cloud. "
                                        "Sem chave, o app funciona em modo offline.")
    if chave_servidor and not chave_digitada:
        st.caption("Usando a chave configurada no servidor.")
    # a chave do servidor nunca é enviada ao navegador; só a digitada aparece no campo
    api_key = chave_digitada or chave_servidor
    cliente = None
    try:
        cliente = get_cliente(api_key) if api_key else None
    except GeminiError as exc:
        st.error(str(exc))
    if cliente:
        st.success(f"IA generativa ativa: {modelo_em_uso()}")
    else:
        st.warning("Modo offline: ML local e exercícios prontos. A leitura de fotos precisa da chave.")
    st.divider()
    audio_lento = st.toggle("Áudio mais devagar", value=False)
    st.caption(f"Nível atual do aluno: {NIVEL_NOME[ss.nivel_atual]}")
    if st.button("Recomeçar sessão", width="stretch"):
        for chave, valor in DEFAULTS.items():
            ss[chave] = valor if not isinstance(valor, list) else list(valor)
        st.rerun()


def tocar_audio(texto: str, rotulo: str = "Ouvir"):
    """Gera e exibe o player de áudio (gTTS em memória)."""
    if not texto:
        return
    st.markdown(f"**{rotulo}**")
    audio = audio_cache(texto, audio_lento)
    if audio:
        st.audio(audio, format="audio/mp3")
    else:
        st.caption("Áudio indisponível agora (o gTTS precisa de internet).")


def termometro(diag: dict):
    """Termômetro de Dificuldade do Texto (saída do RandomForest, com predict_proba)."""
    p = diag["probabilidades"]
    tema.secao(f"Termômetro de Dificuldade: {diag['nome']}")
    tema.termometro(diag["classe"], {c: i["nome"] for c, i in COMPLEXIDADE_INFO.items()},
                    detalhes={c: f"{p.get(c, 0) * 100:.0f}%" for c in COMPLEXIDADE_INFO})
    tema.cartao(cor="azul", titulo="Por que este nível?", itens=diag["motivos"])


# ---------------------------------------------------------------------------
# Cabeçalho e abas
# ---------------------------------------------------------------------------
tema.cabecalho("Trilha Tchê",
               "Assistente Inteligente de Letramento e Matemática do Cotidiano para EJA",
               sobretitulo="Projeto final · Inteligência Artificial aplicada às ODS")
tema.etiqueta("ODS 4 · Educação de Qualidade · Meta 4.6 · Porto Alegre / RS")
st.write("")

aba1, aba2, aba3, aba4 = st.tabs(["Me Ajuda a Entender", "Treino do Dia a Dia",
                                  "Minha Evolução", "Por Dentro da IA"])

EXEMPLOS = {
    "Conta de água (fictícia)": (
        "DMAE - Departamento Municipal de Água e Esgotos. Conta referente a 11/2026. Consumo: 12 m³. "
        "Valor total: R$ 148,70. Vencimento: 15/12/2026. O não pagamento até a data de vencimento implicará "
        "multa de 2% e juros de mora de 1% ao mês, calculados pro rata die, sem prejuízo da correção monetária."),
    "Bula de remédio": (
        "Posologia: administrar 1 comprimido revestido de 500 mg por via oral a cada 6 horas, não excedendo "
        "4 comprimidos em 24 horas. Contraindicações: hipersensibilidade aos componentes da fórmula, gestantes "
        "e lactantes sem orientação médica. Reações adversas: náuseas e tontura."),
    "Aviso do cartão TRI": (
        "Atenção, passageiro: a partir de 01/02/2027 a recarga mínima do cartão TRI será de R$ 10,00. "
        "Recarregue nos pontos de venda ou pelo aplicativo."),
    "Encarte do mercado": (
        "OFERTA DA SEMANA! Arroz 5 kg R$ 24,90. Feijão 1 kg R$ 7,49. Café 500 g R$ 18,90. "
        "Leve 3 pague 2 no detergente: R$ 2,99 cada."),
    "Contrato de crediário": (
        "O contratante declara estar ciente de que o parcelamento em 10 parcelas mensais de R$ 89,90 está sujeito "
        "a juros remuneratórios de 4,5% ao mês, IOF e demais encargos, sendo o CET de 69,6% ao ano. Em caso de "
        "inadimplência, o nome do titular poderá ser incluído nos órgãos de proteção ao crédito."),
}
SEM_EXEMPLO = "Nenhum, vou escrever"

# ===========================================================================
# ABA 1: Me Ajuda a Entender (Visão + ML clássico + LLM + Áudio)
# ===========================================================================
with aba1:
    col_entrada, col_saida = st.columns([5, 6], gap="large")
    with col_entrada:
        tema.secao("Mande um texto ou uma foto")
        modo = st.radio("Como você quer mandar?", ["Escrever ou colar texto", "Mandar foto"], horizontal=True)

        texto_digitado, imagem = "", None
        if modo == "Escrever ou colar texto":
            exemplo = st.selectbox("Exemplo pronto", [SEM_EXEMPLO] + list(EXEMPLOS.keys()))
            texto_digitado = st.text_area("Texto", value=EXEMPLOS.get(exemplo, ""), height=180,
                                          placeholder="Cole aqui o texto da conta, do aviso ou da bula")
        else:
            arquivo = st.file_uploader("Enviar foto", type=["png", "jpg", "jpeg", "webp"])
            foto = st.camera_input("Tirar foto") if st.toggle("Usar a câmera") else None
            imagem = foto or arquivo
            if imagem is not None:
                st.image(imagem, width=320)

        if st.button("Me ajuda a entender", type="primary", width="stretch"):
            texto_final, contexto = texto_digitado.strip(), ""
            erro = None
            if imagem is not None:
                with st.spinner("Lendo a foto com a IA de visão..."):
                    try:
                        texto_final, contexto = extrair_texto_imagem(cliente, imagem.getvalue(),
                                                                     getattr(imagem, "type", "image/jpeg"))
                    except GeminiError as exc:
                        erro = str(exc)
            if erro:
                st.error(erro)
            elif not texto_final:
                st.warning("Escreva um texto ou envie uma foto primeiro.")
            else:
                with st.spinner("Medindo a dificuldade (modelo local) e preparando a explicação..."):
                    diag = ml_service.classificar_complexidade(texto_final, MODELOS)
                    aviso = None
                    try:
                        explicacao = explicar_texto(cliente, texto_final, diag)
                    except GeminiError as exc:
                        aviso = f"A IA generativa falhou, mostrando a explicação offline. ({exc})"
                        explicacao = explicacao_offline(texto_final, diag)
                ss.resultado_entender = {"texto": texto_final, "contexto": contexto, "diag": diag,
                                         "exp": explicacao, "aviso": aviso}
                ss.textos_traduzidos += 1

        res = ss.resultado_entender
        if res:
            if res["contexto"]:
                st.caption(f"Documento identificado: {res['contexto']}")
            with st.expander("Texto lido", expanded=bool(res["contexto"])):
                st.write(res["texto"])

    with col_saida:
        res = ss.resultado_entender
        if not res:
            tema.cartao("Escolha um exemplo ou mande um texto. O modelo local mede a dificuldade e a IA "
                        "generativa explica em linguagem simples, com áudio.", cor="amarelo",
                        titulo="Como funciona")
        else:
            if res["aviso"]:
                st.warning(res["aviso"])
            termometro(res["diag"])

            exp = res["exp"]
            tema.secao("Tradução para o Dia a Dia")
            tema.cartao(exp.get("traducao_dia_a_dia", ""), cor="amarelo", grande=True)
            tocar_audio(exp.get("resumo_para_audio") or exp.get("traducao_dia_a_dia", ""), "Ouvir a explicação")

            tema.secao("Glossário Simples")
            if exp.get("glossario"):
                tema.cartao(cor="azul", itens=[f"{i.get('termo', '')}: {i.get('significado', '')}"
                                               for i in exp["glossario"]])
            else:
                tema.cartao("Nenhuma palavra difícil encontrada.", cor="azul")

            tema.secao("Passo a Passo da Conta")
            if exp.get("tem_conta") and exp.get("passo_a_passo_conta"):
                tema.cartao(cor="rosa", itens=exp["passo_a_passo_conta"], numerado=True)
            else:
                tema.cartao("Este texto não tem conta para fazer.", cor="rosa")

            if exp.get("dica_pratica"):
                tema.cartao(exp["dica_pratica"], cor="verde", titulo="Dica")
            st.caption(f"Explicação: {'Gemini' if exp.get('fonte') == 'gemini' else 'modo offline'}. "
                       f"Dificuldade: RandomForest (scikit-learn, local).")

# ===========================================================================
# ABA 2: Treino do Dia a Dia (ML adaptativo + gerador JSON)
# ===========================================================================


def novo_desafio(categoria: str):
    ex = gerar_exercicio(cliente, categoria, ss.nivel_atual, ss.ultima_decisao, ss.enunciados)
    ex["categoria"] = categoria
    ex["nivel"] = ss.nivel_atual
    ss.ex_atual = ex
    ss.ex_inicio = time.time()
    ss.ex_respondido = False
    ss.ex_feedback = None
    ss.enunciados.append(ex["enunciado"])


def responder(indice: int):
    ex = ss.ex_atual
    if ex is None or ss.ex_respondido:
        return
    tempo = round(time.time() - (ss.ex_inicio or time.time()), 1)
    acertou = indice == ex["indice_correto"]
    ss.exercicios_feitos += 1
    ss.acertos += int(acertou)
    ss.tempos.append(tempo)
    ss.sequencia_acertos = ss.sequencia_acertos + 1 if acertou else 0

    taxa = ss.acertos / ss.exercicios_feitos
    tempo_medio = sum(ss.tempos) / len(ss.tempos)
    decisao = ml_service.recomendar_acao(taxa, tempo_medio, ss.nivel_atual, ss.sequencia_acertos, MODELOS)

    ss.historico.append({
        "Nº": ss.exercicios_feitos,
        "Hora": datetime.now().strftime("%H:%M:%S"),
        "Categoria": ex["categoria"],
        "Nível": NIVEL_NOME[ex["nivel"]],
        "Acertou": "Sim" if acertou else "Não",
        "Tempo (s)": tempo,
        "Taxa de acerto": round(taxa, 3),
        "Decisão da IA": ACAO_INFO[decisao["acao"]]["nome"],
        "Próximo nível": NIVEL_NOME[decisao["proximo_nivel"]],
    })
    ss.nivel_atual = decisao["proximo_nivel"]
    ss.ultima_decisao = decisao
    ss.ex_respondido = True
    ss.ex_feedback = {"acertou": acertou, "escolha": indice, "tempo": tempo}


with aba2:
    tema.secao("Desafios do cotidiano")
    categoria = st.radio("Tema", list(CATEGORIAS.keys()), horizontal=True)

    if ss.ultima_decisao:
        tema.etiqueta(ss.ultima_decisao["mensagem"])
    else:
        tema.etiqueta(f"IA Adaptativa: começando no nível {NIVEL_NOME[ss.nivel_atual]}")
    st.write("")

    if ss.ex_atual is None or ss.ex_respondido:
        st.button("Começar desafio" if ss.ex_atual is None else "Próximo desafio", type="primary", width="stretch",
                  on_click=novo_desafio, args=(categoria,))

    ex = ss.ex_atual
    if ex:
        if ex.get("aviso"):
            st.caption(ex["aviso"])
        st.markdown(f"**{ex['categoria']} · nível {NIVEL_NOME[ex['nivel']]}**")
        tema.cartao(ex["enunciado"], cor="amarelo", grande=True)
        tocar_audio(ex["enunciado"], "Ouvir o desafio")

        letras = ["A", "B", "C"]
        cols = st.columns(3)
        for i, (col, alternativa) in enumerate(zip(cols, ex["alternativas"])):
            with col:
                st.button(f"{letras[i]}) {alternativa}", key=f"alt_{len(ss.enunciados)}_{i}", on_click=responder, width="stretch",
                          args=(i,), disabled=ss.ex_respondido)

        fb = ss.ex_feedback
        if ss.ex_respondido and fb:
            correta = ex["alternativas"][ex["indice_correto"]]
            if fb["acertou"]:
                tema.cartao(f"Resposta: {correta}. Você levou {fb['tempo']:.0f} segundos.", cor="verde",
                            titulo="Isso mesmo!")
            else:
                tema.cartao(f"A resposta certa é {correta}. Errar faz parte.", cor="rosa", titulo="Quase.")
            tema.cartao(ex["explicacao"], cor="azul", titulo="Explicação")
            tocar_audio(ex["explicacao"], "Ouvir a explicação")
            if ss.ultima_decisao:
                with st.expander("Ver a decisão do modelo adaptativo"):
                    st.json({"vetor_entrada": ss.ultima_decisao["vetor"],
                             "probabilidades": ss.ultima_decisao["probabilidades"]})

# ===========================================================================
# ABA 3: Minha Evolução
# ===========================================================================
with aba3:
    tema.secao("Minha evolução nesta sessão")
    feitos = ss.exercicios_feitos
    taxa = (ss.acertos / feitos) if feitos else 0.0
    tempo_medio = (sum(ss.tempos) / len(ss.tempos)) if ss.tempos else 0.0
    tema.indicadores([("Textos explicados", ss.textos_traduzidos), ("Exercícios feitos", feitos),
                      ("Taxa de acerto", f"{taxa * 100:.0f}%"), ("Tempo médio", f"{tempo_medio:.0f} s"),
                      ("Nível recomendado", NIVEL_NOME[ss.nivel_atual])])

    if ss.historico:
        df_hist = pd.DataFrame(ss.historico)
        if len(df_hist) >= 2:
            tema.secao("Taxa de acerto ao longo dos exercícios")
            grafico = (alt.Chart(df_hist.assign(Percentual=df_hist["Taxa de acerto"] * 100))
                       .mark_line(point=alt.OverlayMarkDef(size=90), color=tema.AMARELO, strokeWidth=3)
                       .encode(x=alt.X("Nº:O", title="Exercício", axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("Percentual:Q", title="Taxa de acerto (%)",
                                       scale=alt.Scale(domain=[0, 100])),
                               tooltip=["Nº", "Categoria", "Acertou", alt.Tooltip("Percentual:Q", format=".0f")])
                       .properties(height=260))
            st.altair_chart(grafico, width="stretch")
        with st.expander("Histórico de respostas e decisões da IA adaptativa"):
            st.dataframe(df_hist, hide_index=True, width="stretch")
    else:
        tema.cartao("Faça alguns desafios na aba Treino do Dia a Dia para ver a evolução aqui.", cor="azul")

# ===========================================================================
# ABA 4: Por Dentro da IA (banca avaliadora)
# ===========================================================================
ETAPAS = [
    ("azul", "Entrada", "Gemini Vision", "Lê fotos de contas, bulas e avisos."),
    ("amarelo", "Dados", "Features PT-BR", "Extrai 6 indicadores do texto."),
    ("verde", "Predição", "scikit-learn", "Mede a dificuldade e decide o nível."),
    ("rosa", "Geração", "Google Gemini", "Explica, monta o glossário e cria exercícios."),
    ("azul", "Produto", "Streamlit e gTTS", "Telas acessíveis e áudio."),
]

with aba4:
    tema.secao("Dados, ML clássico e IA generativa")
    colunas = st.columns(len(ETAPAS))
    for n, (col, (cor, sobre, titulo, texto)) in enumerate(zip(colunas, ETAPAS), 1):
        with col:
            tema.cartao_html(
                f"<div style='font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase'>"
                f"{n}. {html.escape(sobre)}</div>"
                f"<div class='tt-cartao-titulo' style='font-size:1.15rem;margin-top:.3rem'>{html.escape(titulo)}</div>"
                f"<div class='tt-etapa'>{html.escape(texto)}</div>", cor=cor)
    st.caption("O ML local diagnostica e decide. O resultado entra no prompt do Gemini, que explica e cria "
               "seguindo esse diagnóstico. O gTTS lê tudo em voz alta.")

    metricas = get_metricas(os.path.getmtime(ml_service.METRICS_PATH) if ml_service.METRICS_PATH.exists() else 0)
    if not metricas:
        st.warning("Arquivo ml/metrics.json não encontrado.")
    else:
        tema.secao("Métricas de desempenho e explicabilidade")
        nomes = {"complexidade": ("Modelo 1 · Complexidade", "RandomForest"),
                 "adaptativo": ("Modelo 2 · Adaptativo", "GradientBoosting")}

        def pct(v: float) -> str:
            return f"{v * 100:.1f}%".replace(".", ",")

        tema.tabela(["Modelo", "Algoritmo", "Acurácia (teste 25%)", "F1 macro", "Validação cruzada (5-fold)"],
                    [[nomes[k][0], nomes[k][1], pct(metricas[k]["accuracy"]), pct(metricas[k]["f1_macro"]),
                      f"{pct(metricas[k]['cv_accuracy_media'])} ± "
                      f"{metricas[k]['cv_accuracy_desvio'] * 100:.1f} p.p.".replace(".", ",", 1)]
                     for k in nomes], cor="creme")
        st.caption(f"Treinado em {metricas['gerado_em'].replace('T', ' ')} · scikit-learn "
                   f"{metricas['sklearn_version']} · seed {metricas['seed']} · "
                   f"{metricas['complexidade']['n_amostras']} textos e {metricas['adaptativo']['n_amostras']} "
                   f"perfis sintéticos balanceados")

        rotulos_m2 = {"taxa_acerto": "Taxa de acerto", "tempo_medio_resposta_seg": "Tempo médio de resposta",
                      "nivel_atual": "Nível atual", "sequencia_acertos": "Sequência de acertos"}
        col1, col2 = st.columns(2, gap="large")
        with col1:
            tema.barras("Importância das features no Modelo 1 (RandomForest)",
                        {FEATURE_LABELS.get(k, k): v
                         for k, v in metricas["complexidade"]["feature_importances"].items()}, tema.QUADRO)
        with col2:
            tema.barras("Importância das features no Modelo 2 (GradientBoosting)",
                        {rotulos_m2.get(k, k): v
                         for k, v in metricas["adaptativo"]["feature_importances"].items()}, "#2F5D7C")

        with st.expander("Relatório por classe e matriz de confusão"):
            for chave in nomes:
                m = metricas[chave]
                st.markdown(f"**{nomes[chave][0]}**")
                st.dataframe(pd.DataFrame(m["classification_report"]).T.round(3), width="stretch")
                cm = m["confusion_matrix"]
                st.caption("Matriz de confusão (linhas = real, colunas = previsto)")
                st.dataframe(pd.DataFrame(cm["matriz"], index=cm["labels"], columns=cm["labels"]),
                             width="stretch")

    tema.secao("Testador ao vivo · Modelo 1")
    texto_teste = st.text_area("Digite qualquer texto e veja o vetor de features e a previsão",
                               value="Após o vencimento, será cobrada multa de 2% e juros de mora de 1% ao mês.",
                               key="texto_teste")
    if texto_teste.strip():
        feats = extract_text_features(texto_teste)
        diag_t = ml_service.classificar_complexidade(texto_teste, MODELOS)
        ct1, ct2 = st.columns(2, gap="large")
        with ct1:
            st.markdown("Vetor de features (entrada do RandomForest)")
            st.dataframe(pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in FEATURE_NAMES],
                                       "Valor": [round(float(feats[f]), 3) for f in FEATURE_NAMES]}),
                         hide_index=True, width="stretch")
            jarg = encontrar_jargoes(texto_teste)
            st.caption("Jargões encontrados: " + (", ".join(jarg) if jarg else "nenhum"))
        with ct2:
            st.markdown(f"Previsão: **{diag_t['nome']}**")
            tema.termometro(diag_t["classe"], {c: i["nome"] for c, i in COMPLEXIDADE_INFO.items()},
                            detalhes={c: f"{v * 100:.0f}%" for c, v in diag_t["probabilidades"].items()})
            st.code("vetor = " + str([round(float(feats[f]), 3) for f in FEATURE_NAMES]) + "\npredict_proba = {\n"
                    + "\n".join(f"    '{c}': {v}," for c, v in diag_t["probabilidades"].items()) + "\n}",
                    language="python")

    tema.secao("Simulador · Modelo 2")
    s1, s2, s3, s4 = st.columns(4)
    sim_taxa = s1.slider("Taxa de acerto", 0.0, 1.0, 0.8, 0.05)
    sim_tempo = s2.slider("Tempo médio (s)", 3, 150, 30)
    sim_nivel = s3.select_slider("Nível atual", options=[1, 2, 3], value=1,
                                 format_func=lambda n: NIVEL_NOME[n])
    sim_seq = s4.slider("Sequência de acertos", 0, 10, 3)
    dec = ml_service.recomendar_acao(sim_taxa, sim_tempo, sim_nivel, sim_seq, MODELOS)
    tema.cartao(dec["mensagem"], cor="verde", titulo=f"Decisão: {ACAO_INFO[dec['acao']]['nome']} ({dec['acao']})")
    st.code(f"entrada = {list(dec['vetor'].values())}\npredict_proba = {dec['probabilidades']}", language="python")

    with st.expander("Opções avançadas"):
        if st.button("Retreinar os modelos agora", width="stretch"):
            with st.spinner("Gerando dataset sintético e treinando..."):
                try:
                    train_all(verbose=False)
                    get_modelos.clear()
                    get_metricas.clear()
                    st.success("Modelos retreinados com sucesso.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Falha no treino: {exc}")

tema.rodape("Trilha Tchê · Projeto acadêmico de IA aplicada ao ODS 4.6 · Dados de exemplo fictícios. "
            "Docente: Vitor Hugo · Alunos: Antônia, Eduarda, Hyziel e Priscila.")

"""
Trilha Tchê: VERSÃO DO ALUNO (uso no dia a dia)

Mesma inteligência artificial da versão da banca (app.py), mas sem nenhum dado
técnico na tela: sem probabilidades, sem nomes de modelos e sem campo de chave.
Visual de alto contraste, letras grandes, botões grandes, áudio em tudo e
nenhum emoji. É a versão pensada para os estudantes da EJA.

Executar localmente:
    streamlit run app_aluno.py
"""
from __future__ import annotations

import time

import streamlit as st
from dotenv import load_dotenv

from services import ml_service
from services.ai_service import (GeminiError, criar_cliente, explicacao_offline, explicar_texto,
                                 extrair_texto_imagem, gerar_exercicio, obter_chave_api)
from services.audio_service import gerar_audio
from services.ml_service import NIVEL_NOME
from utils import tema
from utils.prompts import CATEGORIAS

load_dotenv()

st.set_page_config(page_title="Trilha Tchê", page_icon=tema.ICONE, layout="centered",
                   initial_sidebar_state="collapsed")
tema.aplicar_tema(tamanho_base=20, titulos_manuscritos=False)

# Nível do texto em palavras do dia a dia (sem porcentagens)
NIVEL_TEXTO = {
    "simples": ("Texto tranquilo", "verde", "Este texto é de leitura fácil."),
    "atencao": ("Pede atenção", "amarelo", "Tem datas, valores ou prazos. Vale ler com cuidado."),
    "complexo": ("Texto difícil", "rosa", "Este papel usa palavras difíceis. Vamos explicar tudo com calma."),
}

EXEMPLOS = {
    "Conta de água": ("DMAE - Conta referente a 11/2026. Valor total: R$ 148,70. Vencimento: 15/12/2026. "
                      "O não pagamento até a data de vencimento implicará multa de 2% e juros de mora de 1% ao mês."),
    "Bula de remédio": ("Posologia: administrar 1 comprimido de 500 mg por via oral a cada 6 horas, não excedendo "
                        "4 comprimidos em 24 horas. Contraindicado para gestantes e lactantes."),
    "Aviso do cartão TRI": ("A partir de 01/02/2027 a recarga mínima do cartão TRI será de R$ 10,00. "
                            "Recarregue nos pontos de venda ou pelo aplicativo."),
    "Encarte do mercado": ("OFERTA DA SEMANA! Arroz 5 kg R$ 24,90. Feijão 1 kg R$ 7,49. "
                           "Leve 3 pague 2 no detergente: R$ 2,99 cada."),
}
SEM_EXEMPLO = "Não, vou escrever o meu"

# ---------------------------------------------------------------------------
# Inicialização (os modelos treinam sozinhos se ainda não existirem)
# ---------------------------------------------------------------------------
if not ml_service.modelos_existem():
    t = ml_service.start_background_training()
    with st.spinner("Preparando o Trilha Tchê. Só um instante."):
        while t is not None and t.is_alive():
            time.sleep(0.5)


@st.cache_resource(show_spinner=False)
def get_modelos():
    return ml_service.carregar_modelos()


@st.cache_resource(show_spinner=False)
def get_cliente(chave: str):
    try:
        return criar_cliente(chave) if chave else None
    except GeminiError:
        return None


@st.cache_data(show_spinner=False, max_entries=64)
def audio_cache(texto: str, lento: bool):
    return gerar_audio(texto, lento)


try:
    MODELOS = get_modelos()
except Exception:  # noqa: BLE001
    st.error("O Trilha Tchê não conseguiu abrir agora. Tente de novo em alguns minutos.")
    st.stop()

cliente = get_cliente(obter_chave_api())

ss = st.session_state
for chave, valor in {"textos": 0, "feitos": 0, "acertos": 0, "tempos": [], "nivel": 1, "seq": 0,
                     "decisao": None, "enunciados": [], "ex": None, "inicio": None,
                     "respondido": False, "fb": None, "resultado": None, "historico": []}.items():
    if chave not in ss:
        ss[chave] = list(valor) if isinstance(valor, list) else valor


def ouvir(texto: str, rotulo: str = "Ouvir"):
    """Player de áudio com um título escrito em cima."""
    if not texto:
        return
    st.markdown(f"**{rotulo}**")
    audio = audio_cache(texto, ss.get("lento", False))
    if audio:
        st.audio(audio, format="audio/mp3")
    else:
        st.caption("O áudio não está disponível agora.")


def mensagem_amigavel(msg: str) -> str:
    """Tira o prefixo técnico da mensagem do modelo adaptativo."""
    texto = msg.split(":", 1)[1].strip() if ":" in msg else msg
    return texto[:1].upper() + texto[1:]


# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
tema.cabecalho("Trilha Tchê", "Seu apoio para entender papéis, contas e números do dia a dia.",
               sobretitulo="Leitura e matemática do cotidiano")
st.toggle("Falar mais devagar", key="lento")

aba1, aba2, aba3 = st.tabs(["Entender um papel", "Treinar contas", "Meu progresso"])

# ===========================================================================
# 1) Entender um papel
# ===========================================================================
with aba1:
    tema.secao("Me ajuda a entender")
    opcoes = ["Escrever o texto", "Mandar uma foto"] if cliente is not None else ["Escrever o texto"]
    jeito = st.radio("Como você quer mandar?", opcoes, horizontal=True)

    texto, imagem = "", None
    if jeito == "Mandar uma foto":
        imagem = st.file_uploader("Escolha a foto do papel", type=["png", "jpg", "jpeg", "webp"])
        if st.toggle("Usar a câmera"):
            imagem = st.camera_input("Tirar foto") or imagem
        if imagem is not None:
            st.image(imagem, width=300)
    else:
        ex = st.selectbox("Quer usar um exemplo?", [SEM_EXEMPLO] + list(EXEMPLOS))
        texto = st.text_area("Escreva ou cole o texto aqui", value=EXEMPLOS.get(ex, ""), height=160)

    if st.button("Explicar para mim", type="primary", width="stretch"):
        conteudo, problema = texto.strip(), None
        if imagem is not None:
            with st.spinner("Lendo a sua foto..."):
                try:
                    conteudo, _ = extrair_texto_imagem(cliente, imagem.getvalue(),
                                                       getattr(imagem, "type", "image/jpeg"))
                except GeminiError:
                    problema = "Não consegui ler a foto. Tente de novo com mais luz e o papel bem reto."
        if problema:
            st.warning(problema)
        elif not conteudo:
            st.warning("Escreva um texto ou mande uma foto primeiro.")
        else:
            with st.spinner("Preparando a explicação..."):
                diag = ml_service.classificar_complexidade(conteudo, MODELOS)
                try:
                    exp = explicar_texto(cliente, conteudo, diag, tecnico=False)
                except GeminiError:
                    exp = explicacao_offline(conteudo, diag, tecnico=False)
            ss.resultado = {"texto": conteudo, "classe": diag["classe"], "exp": exp}
            ss.textos += 1

    r = ss.resultado
    if r:
        titulo, cor, frase = NIVEL_TEXTO.get(r["classe"], NIVEL_TEXTO["atencao"])
        tema.secao("Como é este texto")
        tema.termometro(r["classe"], {k: v[0] for k, v in NIVEL_TEXTO.items()})
        st.markdown(frase)

        exp = r["exp"]
        tema.secao("O que o texto quer dizer")
        tema.cartao(exp.get("traducao_dia_a_dia", ""), cor="amarelo", grande=True)
        ouvir(exp.get("resumo_para_audio") or exp.get("traducao_dia_a_dia", ""), "Ouvir a explicação")

        if exp.get("glossario"):
            tema.secao("Palavras difíceis")
            tema.cartao(cor="azul", itens=[f"{i.get('termo', '')}: {i.get('significado', '')}"
                                           for i in exp["glossario"]])
        if exp.get("tem_conta") and exp.get("passo_a_passo_conta"):
            tema.secao("A conta, passo a passo")
            tema.cartao(cor="rosa", itens=exp["passo_a_passo_conta"], numerado=True)
        if exp.get("dica_pratica"):
            tema.cartao(exp["dica_pratica"], cor="verde", titulo="Dica")
        with st.expander("Ver o texto que eu li"):
            st.write(r["texto"])

# ===========================================================================
# 2) Treinar contas
# ===========================================================================


def novo():
    ex = gerar_exercicio(cliente, ss.tema, ss.nivel, ss.decisao, ss.enunciados)
    ex["tema"], ex["nivel"] = ss.tema, ss.nivel
    ss.ex, ss.inicio, ss.respondido, ss.fb = ex, time.time(), False, None
    ss.enunciados.append(ex["enunciado"])


def responder(i: int):
    ex = ss.ex
    if ex is None or ss.respondido:
        return
    tempo = time.time() - (ss.inicio or time.time())
    certo = i == ex["indice_correto"]
    ss.feitos += 1
    ss.acertos += int(certo)
    ss.tempos.append(tempo)
    ss.seq = ss.seq + 1 if certo else 0
    dec = ml_service.recomendar_acao(ss.acertos / ss.feitos, sum(ss.tempos) / len(ss.tempos),
                                     ss.nivel, ss.seq, MODELOS)
    ss.historico.append({"Tema": ex["tema"], "Nível": NIVEL_NOME[ex["nivel"]],
                         "Resultado": "Acertou" if certo else "Treinou mais"})
    ss.nivel, ss.decisao = dec["proximo_nivel"], dec
    ss.respondido, ss.fb = True, certo


with aba2:
    tema.secao("Treinar contas do dia a dia")
    st.radio("Escolha o tema", list(CATEGORIAS), key="tema")
    if ss.decisao:
        tema.etiqueta(mensagem_amigavel(ss.decisao["mensagem"]))
    else:
        tema.etiqueta(f"Começando no nível {NIVEL_NOME[ss.nivel]}")
    st.write("")

    if ss.ex is None or ss.respondido:
        st.button("Começar" if ss.ex is None else "Próximo desafio", type="primary", on_click=novo,
                  width="stretch")

    ex = ss.ex
    if ex:
        tema.cartao(ex["enunciado"], cor="amarelo", grande=True)
        ouvir(ex["enunciado"], "Ouvir o desafio")
        st.markdown("**Escolha a resposta**")
        for i, alt in enumerate(ex["alternativas"]):
            st.button(f"{'ABC'[i]})  {alt}", key=f"r{len(ss.enunciados)}_{i}", on_click=responder, args=(i,), width="stretch",
                      disabled=ss.respondido)
        if ss.respondido:
            certa = ex["alternativas"][ex["indice_correto"]]
            if ss.fb:
                tema.cartao(f"A resposta é {certa}.", cor="verde", titulo="Isso mesmo!")
            else:
                tema.cartao(f"A resposta certa é {certa}. Errar faz parte de aprender.", cor="rosa",
                            titulo="Quase!")
            tema.cartao(ex["explicacao"], cor="azul", titulo="Como pensar")
            ouvir(ex["explicacao"], "Ouvir a explicação")

# ===========================================================================
# 3) Meu progresso
# ===========================================================================
with aba3:
    tema.secao("O quanto você já avançou hoje")
    c1, c2 = st.columns(2)
    c1.metric("Textos explicados", ss.textos)
    c2.metric("Desafios feitos", ss.feitos)
    c3, c4 = st.columns(2)
    c3.metric("Acertos", ss.acertos)
    c4.metric("Seu nível", NIVEL_NOME[ss.nivel])
    if ss.feitos:
        st.progress(ss.acertos / ss.feitos, text=f"Você acertou {ss.acertos} de {ss.feitos} desafios.")
        tema.cartao(cor="azul", titulo="Seus últimos desafios",
                    itens=[f"{h['Tema']}, nível {h['Nível']}: {h['Resultado']}"
                           for h in reversed(ss.historico[-8:])])
    else:
        tema.cartao("Faça um desafio na aba Treinar contas para ver o seu progresso aqui.", cor="azul")

    st.write("")
    if st.button("Começar de novo", width="stretch"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

tema.rodape("Trilha Tchê. Projeto educativo. Na dúvida sobre remédios ou contratos, "
            "confirme com o posto de saúde, a farmácia ou o Procon.")

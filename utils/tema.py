"""
Identidade visual do Trilha Tchê, inspirada na apresentação do projeto:
quadro-negro verde, cartões em tons pastel, títulos manuscritos e texto em Poppins.

Regras de acessibilidade aplicadas aqui (valem para as duas versões do app):
- Contraste alto: texto branco sobre o verde do quadro e texto escuro sobre os cartões
  pastel (todas as combinações passam do nível AA da WCAG).
- Letra grande, linhas espaçadas e botões altos, fáceis de tocar no celular.
- Contorno amarelo bem visível em tudo o que recebe foco pelo teclado.
- Nenhuma informação depende só da cor: todo nível vem escrito por extenso.
- Nenhum emoji ou ícone decorativo: só texto simples.
- A página é marcada como português (pt-BR) para os leitores de tela.
- Animações desligadas para quem pede "movimento reduzido" no sistema.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Iterable, Optional

import streamlit as st
import streamlit.components.v1 as components

ICONE = str(Path(__file__).resolve().parent.parent / "assets" / "icone.png")

# Cores retiradas da apresentação
QUADRO = "#1F432D"      # verde do quadro-negro (fundo)
QUADRO_CLARO = "#2E503C"
GIZ = "#FFFFFF"         # texto principal
AMARELO = "#F5E6A8"
AZUL = "#BFD9EA"
ROSA = "#F4C7C3"
VERDE = "#C8E6C9"
TINTA = "#1B2A21"       # texto escuro usado dentro dos cartões

CORES = {"amarelo": AMARELO, "azul": AZUL, "rosa": ROSA, "verde": VERDE}

FONTES = ("https://fonts.googleapis.com/css2?family=Kaushan+Script"
          "&family=Poppins:wght@400;600;700&display=swap")


def _css(tamanho_base: int, titulos_manuscritos: bool) -> str:
    fonte_titulo = "'Kaushan Script', cursive" if titulos_manuscritos else "'Poppins', sans-serif"
    peso_titulo = "400" if titulos_manuscritos else "700"
    tam_secao = "1.9rem" if titulos_manuscritos else "1.45rem"
    return f"""
<style>
@import url('{FONTES}');

html, body, [data-testid="stAppViewContainer"] {{ font-size: {tamanho_base}px; }}
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label {{ line-height: 1.65; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; }}

/* Títulos: o nome do projeto sempre manuscrito, como na apresentação */
.tt-marca {{ font-family: 'Kaushan Script', cursive !important; font-weight: 400 !important;
             color: {GIZ}; font-size: 3.4rem !important; line-height: 1.2 !important;
             margin: .1rem 0 0 0 !important; padding: 0 !important; }}
.tt-sobre {{ color: {AMARELO}; font-weight: 700; letter-spacing: .16em; font-size: .78rem;
             text-transform: uppercase; margin: 0; }}
.tt-linha {{ border: 0; border-top: 2px solid rgba(255,255,255,.55); margin: .5rem 0 .9rem 0;
             max-width: 30rem; }}
.tt-sub {{ color: {GIZ}; font-size: 1.05rem; margin: 0 0 .8rem 0; }}
.tt-secao {{ font-family: {fonte_titulo} !important; font-weight: {peso_titulo} !important; color: {GIZ};
             font-size: {tam_secao} !important; margin: 1.2rem 0 .5rem 0 !important;
             padding: 0 !important; line-height: 1.3 !important; }}
.tt-secao::after {{ content: ""; display: block; width: 4.5rem; height: 3px; background: {AMARELO};
                    margin-top: .35rem; border-radius: 2px; }}

/* Cartões pastel com texto escuro (contraste alto) */
.tt-cartao {{ background: var(--tt-cor); color: {TINTA}; border-radius: 14px;
              padding: 1.05rem 1.25rem; margin: .4rem 0 1rem 0; line-height: 1.65;
              box-shadow: 0 3px 0 rgba(0,0,0,.18); }}
.tt-cartao * {{ color: {TINTA} !important; }}
.tt-cartao .tt-cartao-titulo {{ font-weight: 700; font-size: 1.08rem; margin-bottom: .3rem; }}
.tt-cartao ul, .tt-cartao ol {{ margin: .2rem 0 0 1.1rem; padding: 0; }}
.tt-cartao li {{ margin-bottom: .25rem; }}
.tt-cartao-grande {{ font-size: 1.18rem; }}

.tt-etiqueta {{ display: inline-block; background: {AMARELO}; color: {TINTA}; font-weight: 600;
                border-radius: 10px; padding: .4rem .9rem; font-size: .92rem; }}

/* Termômetro de dificuldade: três faixas com o nome escrito em cada uma */
.tt-termo {{ display: flex; gap: .5rem; margin: .4rem 0 .8rem 0; }}
.tt-faixa {{ flex: 1; border-radius: 12px; padding: .7rem .6rem; text-align: center; color: {GIZ};
             font-weight: 600; font-size: .95rem; background: transparent;
             border: 2px dashed var(--tt-cor); }}
.tt-faixa.ativa {{ background: var(--tt-cor); color: {TINTA}; border: 3px solid {GIZ};
                   font-size: 1.05rem; }}
.tt-faixa small {{ display: block; font-weight: 400; font-size: .85rem; }}

/* Botões grandes */
div.stButton > button, div[data-testid="stFormSubmitButton"] > button,
div.stDownloadButton > button {{
    min-height: 3.6rem !important; width: 100% !important; border-radius: 12px !important;
    border: 2px solid rgba(255,255,255,.7) !important; padding: .6rem 1rem !important; }}
div.stButton > button p, div[data-testid="stFormSubmitButton"] > button p,
div.stDownloadButton > button p {{ font-size: {tamanho_base}px !important; font-weight: 600 !important;
    white-space: normal; text-align: left; }}
button[data-testid="stBaseButton-primary"] {{ background: {AMARELO} !important; color: {TINTA} !important;
    border: 2px solid {AMARELO} !important; }}
button[data-testid="stBaseButton-primary"] * {{ color: {TINTA} !important; }}
button[data-testid="stBaseButton-primary"]:hover {{ background: #FFF3C4 !important; }}
button:disabled {{ opacity: 1 !important; border-style: dashed !important; }}
button:disabled p {{ color: rgba(255,255,255,.82) !important; }}

/* Abas maiores, com a aba ativa sublinhada em amarelo */
div[data-baseweb="tab-list"], div[role="tablist"] {{ flex-wrap: wrap !important; gap: .25rem .5rem;
    overflow: visible !important; }}
div[data-baseweb="tab-border"] {{ display: none; }}
button[data-baseweb="tab"] {{ padding: .6rem .9rem !important; }}
button[data-baseweb="tab"] p {{ font-size: {tamanho_base}px !important; font-weight: 600; }}
div[data-baseweb="tab-highlight"] {{ background-color: {AMARELO}; height: 4px; }}

/* Campos de texto com borda visível */
textarea, input[type="text"], input[type="password"] {{ font-size: 1.05rem !important; }}
div[data-baseweb="textarea"], div[data-baseweb="input"], div[data-baseweb="select"] > div {{
    border: 2px solid rgba(255,255,255,.55) !important; border-radius: 10px !important; }}

/* Foco do teclado sempre visível */
*:focus-visible {{ outline: 3px solid {AMARELO} !important; outline-offset: 3px !important; }}

/* Números grandes nos painéis */
[data-testid="stMetric"] {{ background: {QUADRO_CLARO}; border-radius: 14px; padding: .8rem 1rem;
                            border: 1px solid rgba(255,255,255,.18); }}
[data-testid="stMetricLabel"] p {{ font-size: .95rem !important; }}

a {{ color: {AMARELO} !important; text-decoration: underline; }}

.tt-indicadores {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr)); gap: .8rem;
                   margin: .4rem 0 1rem 0; }}
.tt-indicador {{ background: {QUADRO_CLARO}; border: 1px solid rgba(255,255,255,.2); border-radius: 14px;
                 padding: .8rem 1rem; }}
.tt-indicador-rotulo {{ font-size: .9rem; line-height: 1.3; }}
.tt-indicador-valor {{ font-size: 1.9rem; font-weight: 600; line-height: 1.3; margin-top: .2rem; }}

/* Tabela e barras no estilo do slide de métricas */
.tt-tabela {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
.tt-tabela th {{ background: {AZUL}; font-weight: 700; padding: .55rem .6rem; text-align: left; }}
.tt-tabela td {{ padding: .55rem .6rem; border-top: 1px solid rgba(27,42,33,.15); }}
.tt-barras {{ display: grid; grid-template-columns: minmax(6rem, 42%) 1fr auto; gap: .45rem .8rem;
              align-items: center; font-size: .9rem; }}
.tt-barra-fundo {{ background: rgba(27,42,33,.12); border-radius: 6px; height: .85rem; }}
.tt-barra {{ height: 100%; border-radius: 6px; }}
.tt-etapa {{ font-size: .9rem; hyphens: auto; overflow-wrap: break-word; }}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
@media (max-width: 640px) {{
  .tt-marca {{ font-size: 2.5rem; }}
  .tt-termo {{ flex-direction: column; }}
}}
</style>
"""


def aplicar_tema(tamanho_base: int = 18, titulos_manuscritos: bool = False) -> None:
    """Aplica o visual do Trilha Tchê. Chamar logo depois de st.set_page_config."""
    st.markdown(_css(tamanho_base, titulos_manuscritos), unsafe_allow_html=True)
    # Marca a página como português para os leitores de tela pronunciarem certo.
    components.html(
        "<script>try{window.parent.document.documentElement.lang='pt-BR';}catch(e){}</script>",
        height=0,
    )


def _esc(texto: object) -> str:
    return html.escape("" if texto is None else str(texto))


def cabecalho(titulo: str, subtitulo: str = "", sobretitulo: str = "") -> None:
    partes = []
    if sobretitulo:
        partes.append(f"<p class='tt-sobre'>{_esc(sobretitulo)}</p>")
    partes.append(f"<h1 class='tt-marca'>{_esc(titulo)}</h1><hr class='tt-linha'>")
    if subtitulo:
        partes.append(f"<p class='tt-sub'>{_esc(subtitulo)}</p>")
    st.markdown("".join(partes), unsafe_allow_html=True)


def secao(titulo: str) -> None:
    st.markdown(f"<h2 class='tt-secao'>{_esc(titulo)}</h2>", unsafe_allow_html=True)


def cartao(texto: str = "", cor: str = "amarelo", titulo: str = "", itens: Optional[Iterable[str]] = None,
           numerado: bool = False, grande: bool = False) -> None:
    """Cartão pastel com texto escuro. O texto é escapado (seguro para respostas do LLM)."""
    corpo = []
    if titulo:
        corpo.append(f"<div class='tt-cartao-titulo'>{_esc(titulo)}</div>")
    if texto:
        corpo.append(f"<div>{_esc(texto)}</div>")
    if itens:
        tag = "ol" if numerado else "ul"
        corpo.append(f"<{tag}>" + "".join(f"<li>{_esc(i)}</li>" for i in itens) + f"</{tag}>")
    classe = "tt-cartao tt-cartao-grande" if grande else "tt-cartao"
    st.markdown(f"<div class='{classe}' style='--tt-cor:{CORES.get(cor, cor)}'>{''.join(corpo)}</div>",
                unsafe_allow_html=True)


def cartao_html(conteudo_html: str, cor: str = "amarelo") -> None:
    """Cartão com HTML já montado (use só com conteúdo escapado)."""
    st.markdown(f"<div class='tt-cartao' style='--tt-cor:{CORES.get(cor, cor)}'>{conteudo_html}</div>",
                unsafe_allow_html=True)


def etiqueta(texto: str) -> None:
    st.markdown(f"<span class='tt-etiqueta'>{_esc(texto)}</span>", unsafe_allow_html=True)


def termometro(classe: str, rotulos: Dict[str, str], detalhes: Optional[Dict[str, str]] = None) -> None:
    """
    Três faixas (simples, atenção, complexo). A faixa do texto lido fica destacada
    e o nome está sempre escrito, então a cor nunca é a única pista.
    """
    cores = {"simples": VERDE, "atencao": AMARELO, "complexo": ROSA}
    faixas = []
    for chave in ("simples", "atencao", "complexo"):
        ativa = chave == classe
        extra = f"<small>{_esc(detalhes[chave])}</small>" if detalhes and chave in detalhes else ""
        marca = "<small>Este texto</small>" if ativa and not extra else ""
        classe_css = "tt-faixa ativa" if ativa else "tt-faixa"
        aria = ' aria-current="true"' if ativa else ""
        faixas.append(f"<div class='{classe_css}' style='--tt-cor:{cores[chave]}'{aria}>"
                      f"{_esc(rotulos[chave])}{extra}{marca}</div>")
    st.markdown(f"<div class='tt-termo' role='group' aria-label='Nível de dificuldade do texto'>"
                f"{''.join(faixas)}</div>", unsafe_allow_html=True)


def tabela(colunas, linhas, cor: str = "amarelo") -> None:
    """Tabela simples dentro de um cartão claro (texto escuro, contraste alto)."""
    cab = "".join(f"<th scope='col'>{_esc(c)}</th>" for c in colunas)
    corpo = "".join("<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in linha) + "</tr>" for linha in linhas)
    cartao_html(f"<table class='tt-tabela'><thead><tr>{cab}</tr></thead><tbody>{corpo}</tbody></table>",
                cor="#FBF6E6" if cor == "creme" else cor)


def barras(titulo: str, valores: Dict[str, float], cor_barra: str = VERDE) -> None:
    """Barras horizontais em HTML, com o rótulo e o valor escritos por extenso."""
    maximo = max(valores.values()) if valores else 1
    linhas = []
    for nome, v in sorted(valores.items(), key=lambda kv: kv[1], reverse=True):
        largura = 100 * v / maximo if maximo else 0
        linhas.append(f"<div>{_esc(nome)}</div><div class='tt-barra-fundo' role='presentation'>"
                      f"<div class='tt-barra' style='width:{largura:.0f}%;background:{cor_barra}'></div></div>"
                      f"<div><b>{f'{v:.2f}'.replace('.', ',')}</b></div>")
    cartao_html(f"<div class='tt-cartao-titulo'>{_esc(titulo)}</div><div class='tt-barras'>{''.join(linhas)}</div>",
                cor="#FBF6E6")


def indicadores(itens) -> None:
    """Números grandes em blocos que quebram linha sem cortar o texto."""
    blocos = "".join(f"<div class='tt-indicador'><div class='tt-indicador-rotulo'>{_esc(r)}</div>"
                     f"<div class='tt-indicador-valor'>{_esc(v)}</div></div>" for r, v in itens)
    st.markdown(f"<div class='tt-indicadores'>{blocos}</div>", unsafe_allow_html=True)


def rodape(texto: str) -> None:
    st.markdown(f"<p style='opacity:.85;font-size:.85rem;margin-top:2.5rem'>{_esc(texto)}</p>",
                unsafe_allow_html=True)

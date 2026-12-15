# Trilha Tchê

**Assistente Inteligente de Letramento e Matemática do Cotidiano para EJA**

Projeto final da disciplina de Inteligência Artificial · Curso Superior de Tecnologia
ODS 4 (Educação de Qualidade) · Meta 4.6 · Porto Alegre / RS

Docente: Vitor Hugo · Alunos: Antônia, Eduarda, Hyziel e Priscila

---

> Uma conta de água chega com "juros de mora pro rata die". Uma bula diz "posologia: 1 comprimido a cada 6 horas, não excedendo 4 em 24 horas". Para quase 3 em cada 10 brasileiros adultos, isso é uma barreira.
>
> O Trilha Tchê lê o papel, mede o quanto ele é difícil, explica em linguagem de gente grande e ainda lê tudo em voz alta.

## Acesse online

| Versão | Para quem | Link |
|---|---|---|
| Versão da banca | Apresentação e avaliação. Tem as 4 abas, incluindo "Por Dentro da IA". | https://trilha-tche-avaliacao.streamlit.app |
| Versão do aluno | Estudantes da EJA. Só o essencial, letras grandes e áudio. | https://trilha-tche.streamlit.app |

Os dois links saem do mesmo repositório. O passo a passo de publicação está no [DEPLOY.md](DEPLOY.md), e o guia da versão do aluno está no [README_ALUNO.md](README_ALUNO.md).

## O projeto em 30 segundos

| Pergunta | Resposta |
|---|---|
| Qual problema? | Adultos que não conseguem ler uma conta, entender juros de um boleto, conferir a dose de um remédio ou calcular o troco. |
| Para quem? | Estudantes da EJA e adultos com baixa escolaridade em Porto Alegre e no RS. |
| O que o app faz? | Explica documentos do dia a dia com texto simples e áudio, e treina matemática com desafios que se ajustam ao ritmo de cada pessoa. |
| Qual é o diferencial? | IA híbrida: um modelo local mede e decide, a IA generativa explica e cria seguindo essa decisão. |
| Funciona sem internet? | Sim, em modo offline. Só a leitura de fotos precisa da chave do Gemini. |

## O problema em números

| Indicador | Valor | Fonte |
|---|---|---|
| Analfabetismo funcional (15 a 64 anos) | 29%, o mesmo patamar de 2018 | [INAF 2024](https://www.unicef.org/brazil/comunicados-de-imprensa/analfabetismo-funcional-nao-apresenta-melhora-e-alcanca-29-por-cento-dos-brasileiros-mesmo-patamar-de-2018-aponta-novo-levantamento-do-inaf) |
| Pessoas de 15 anos ou mais que não sabem ler e escrever | 11,4 milhões | [Censo 2022, IBGE](https://agenciadenoticias.ibge.gov.br/agencia-noticias/2012-agencia-denoticias/40098-censo-2022-taxa-de-analfabetismo-cai-de-9-6-para-7-0-em-12-anos-mas-desifualdades-persistem) |
| Taxa nacional de analfabetismo | 7,0% | Censo 2022, IBGE |

**Meta 4.6 da ONU:** até 2030, garantir que todos os jovens e uma substancial proporção dos adultos, homens e mulheres, estejam alfabetizados e tenham adquirido o conhecimento básico de matemática.

## Como a IA trabalha

```mermaid
flowchart LR
    A[Foto ou texto] --> B[Gemini Vision<br/>lê a imagem]
    B --> C[Features PT-BR<br/>6 indicadores]
    A --> C
    C --> D[Modelo 1<br/>RandomForest<br/>mede a dificuldade]
    E[Respostas do aluno<br/>acertos, tempo, nível, sequência] --> F[Modelo 2<br/>GradientBoosting<br/>decide o próximo nível]
    D --> G[Gemini<br/>explica ou cria o exercício]
    F --> G
    G --> H[gTTS<br/>áudio MP3]
    G --> I[Streamlit<br/>tela do app]
    H --> I
```

**Por que híbrido?** Cada abordagem cobre a fraqueza da outra.

| | ML clássico (scikit-learn) | IA generativa (Gemini) |
|---|---|---|
| Onde roda | No próprio servidor, sem custo | Na nuvem, com chave |
| Ponto forte | Decisão rápida, medida e explicável | Linguagem natural, leitura de fotos |
| Ponto fraco | Não escreve explicações | Pode errar e não tem métrica própria |
| Papel no sistema | Diagnostica e decide | Explica e cria, seguindo o diagnóstico |

O diagnóstico do modelo local entra no prompt do Gemini (`utils/prompts.py`). Se o texto foi classificado como Burocrático-Complexo por causa de frases longas e jargões, o prompt pede uma simplificação forte e a tradução de cada termo técnico.

## O que tem em cada aba

| Aba | O que a pessoa vê | IA envolvida |
|---|---|---|
| Me Ajuda a Entender | Termômetro de Dificuldade, Tradução para o Dia a Dia, Glossário Simples, Passo a Passo da Conta e áudio | Gemini Vision, Modelo 1, Gemini, gTTS |
| Treino do Dia a Dia | Desafios de múltipla escolha em 4 temas, com o nível ajustado a cada resposta | Modelo 2, Gemini (JSON), gTTS |
| Minha Evolução | Textos explicados, exercícios, taxa de acerto, tempo médio e nível recomendado | Modelo 2 |
| Por Dentro da IA | Arquitetura, métricas, importância das features, testador ao vivo e simulador | Modelos 1 e 2 |

A versão do aluno tem só as três primeiras abas, com linguagem mais simples e sem nenhum dado técnico.

## Resultados dos modelos

| Modelo | Algoritmo | Acurácia (teste 25%) | F1 macro | Validação cruzada (5-fold) |
|---|---|---|---|---|
| 1 · Complexidade do texto | RandomForest | 80,5% | 80,2% | 86,7% ± 1,6 p.p. |
| 2 · Recomendação adaptativa | GradientBoosting | 84,5% | 84,4% | 87,9% ± 1,1 p.p. |

As métricas são de **prova de conceito**, porque os dados de treino são sintéticos. A aba "Por Dentro da IA" mostra sempre o último treino.

<details>
<summary><b>Detalhes do Modelo 1: complexidade do texto</b></summary>

- `RandomForestClassifier` com 200 árvores, profundidade máxima 8 e `class_weight="balanced"`.
- Classes: `simples` (Leitura Simples), `atencao` (Atenção) e `complexo` (Burocrático-Complexo).
- Features extraídas por `ml/features.py`, todas interpretáveis:

| Feature | O que mede | Importância |
|---|---|---|
| `comp_medio_palavra` | letras por palavra | 0,26 |
| `comp_medio_sentenca` | palavras por frase | 0,21 |
| `prop_palavras_complexas` | proporção de palavras com 7 ou mais letras | 0,18 |
| `n_jargoes` | termos como vencimento, alíquota, posologia, juros | 0,18 |
| `n_valores_numericos` | R$, %, datas e números | 0,11 |
| `n_palavras` | tamanho do texto | 0,06 |

A classe intermediária (`atencao`) é a que mais confunde, com F1 de 0,70. Isso é esperado, porque ela fica entre as outras duas.
</details>

<details>
<summary><b>Detalhes do Modelo 2: recomendação adaptativa</b></summary>

- `GradientBoostingClassifier` com 150 estimadores e profundidade 3.
- Entrada: `[taxa_acerto, tempo_medio_resposta_seg, nivel_atual, sequencia_acertos]`, medida durante a sessão com `time.time()`.
- Saída: `reforco_basico`, `manter_nivel` ou `avancar_nivel`, convertida em nível Básico, Intermediário ou Avançado.
- Importância: taxa de acerto 0,62 · tempo médio 0,29 · sequência de acertos 0,07 · nível atual 0,02.
</details>

<details>
<summary><b>Como os dados foram gerados</b></summary>

Não existe um dataset público rotulado com textos do cotidiano da EJA em português. Por isso, `ml/train_models.py` gera dados sintéticos:

- **450 textos (150 por classe):** frases-modelo de avisos, contas, bulas, contratos e encartes, com preços, datas, porcentagens, bairros de Porto Alegre e linhas de ônibus sorteados. Para o problema não ficar fácil demais, 12% das frases de cada texto vêm de uma classe vizinha. O resultado fica em `ml/dataset_complexidade.csv`.
- **771 perfis de alunos (257 por classe):** desempenhos simulados e rotulados por uma política pedagógica explícita, com 5% de ruído para imitar a discordância entre professores.
- **Avaliação:** divisão estratificada 75/25 e validação cruzada estratificada de 5 folds, com semente fixa `42`.
- **Reprodutibilidade:** o `requirements.txt` fixa o scikit-learn 1.9.1, a mesma versão usada nos números da apresentação.
</details>

## Acessibilidade

O visual segue a apresentação do projeto: quadro-negro verde, cartões em tons pastel e o nome escrito à mão. Por baixo disso:

- Contraste alto em tudo: texto branco sobre o verde e texto escuro sobre os cartões.
- Letras grandes, linhas espaçadas e botões largos, fáceis de tocar no celular.
- Áudio em todas as explicações e enunciados, com opção de fala mais lenta.
- Nenhum emoji ou ícone decorativo. Cada informação está escrita por extenso, sem depender de cor.
- Contorno amarelo bem visível ao navegar pelo teclado.
- Página marcada em português para os leitores de tela.
- Animações desligadas para quem pede movimento reduzido no sistema.
- Linguagem adulta e respeitosa, nunca infantilizada, com exemplos de Porto Alegre: cartão TRI, DMAE, CEEE Equatorial, feira do bairro.

## Rodar no computador

Precisa do Python 3.11 ou mais novo.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # opcional: cole a sua chave do Gemini no .env

streamlit run app.py               # versão da banca
streamlit run app_aluno.py         # versão do aluno
```

- A chave do Gemini é gratuita em https://aistudio.google.com/apikey. Na versão da banca, ela também pode ser colada na barra lateral.
- Sem chave, o app abre em modo offline: o modelo local continua medindo, a explicação usa um glossário próprio e os exercícios vêm de um gerador com contas sempre certas.
- Para retreinar e ver as métricas no terminal: `python -m ml.train_models`.

<details>
<summary><b>Estrutura dos arquivos</b></summary>

```text
trilha-tche/
├── app.py                  Versão da banca (4 abas)
├── app_aluno.py            Versão do aluno (3 abas)
├── README.md               Este arquivo
├── README_ALUNO.md         Guia da versão do aluno
├── DEPLOY.md               Como publicar no GitHub e no Streamlit Community Cloud
├── requirements.txt        Dependências
├── .env.example            Modelo de configuração, sem chave real
├── .streamlit/config.toml  Tema visual (cores e fontes da apresentação)
├── assets/icone.png        Ícone da aba do navegador
├── ml/
│   ├── features.py         Extração das 6 features em português
│   ├── train_models.py     Dados sintéticos, treino, métricas e arquivos .joblib
│   ├── complexity_model.joblib
│   ├── adaptive_model.joblib
│   ├── metrics.json
│   └── dataset_complexidade.csv
├── services/
│   ├── ml_service.py       Carrega os modelos, treina sozinho se faltar arquivo e faz as previsões
│   ├── ai_service.py       Gemini: leitura de foto, explicação, exercício em JSON e modo offline
│   └── audio_service.py    Voz com gTTS, gerada em memória
└── utils/
    ├── prompts.py          Prompts pedagógicos guiados pelo diagnóstico do ML
    └── tema.py             Visual e componentes acessíveis compartilhados pelas duas versões
```
</details>

<details>
<summary><b>Detalhes de robustez</b></summary>

- **Auto-boot:** se os arquivos `.joblib` não existirem, o app treina os modelos em segundo plano na primeira execução.
- **Modelos de reserva do Gemini:** o padrão é `gemini-2.5-flash`. Se ele não responder para a conta, o app tenta `gemini-3.8-flash` e depois `gemini-3.6-flash` (configurável com `GEMINI_MODEL` e `GEMINI_FALLBACK_MODELS`).
- **Sem emojis nas respostas:** o prompt pede texto simples e um filtro remove qualquer emoji que a IA generativa ainda devolva.
- **Chave protegida:** no deploy, a chave fica nos Secrets do Streamlit Cloud e nunca aparece no navegador nem no repositório.
- Todas as chamadas externas (Gemini e gTTS) estão protegidas com `try/except`.
</details>

## Roteiro da demonstração (10 minutos)

1. **Problema (1 min):** números do IBGE e do INAF e a meta 4.6.
2. **Me Ajuda a Entender (3 min):** exemplo "Contrato de crediário", termômetro em Burocrático-Complexo, tradução, glossário, conta e áudio. Depois, o "Aviso do cartão TRI" para comparar.
3. **Treino do Dia a Dia (2 min):** acertar 3 seguidas para ver a IA subir o nível e errar de propósito para ver o reforço.
4. **Por Dentro da IA (3 min):** arquitetura, métricas, importância das features e testador ao vivo, com a banca digitando um texto.
5. **Limitações e próximos passos (1 min).**

## Limitações e próximos passos

- **Dados sintéticos:** o próximo passo é rotular textos reais com professores da EJA de Porto Alegre.
- **Tempo de resposta** inclui o tempo de ouvir o áudio. Uma versão futura pode descontar isso.
- **Privacidade:** fotos de documentos podem ter dados pessoais. Na demonstração, use só documentos fictícios. Em produção, o app deve avisar o usuário e seguir a LGPD.
- **Evoluções:** salvar o progresso entre sessões, painel para educadores, voz offline e testes com usuários reais.

## Tecnologias

Python, Streamlit, scikit-learn, pandas, NumPy, joblib, google-genai (Gemini), Pillow, gTTS e python-dotenv.

## Referências

- ONU. *Objetivos de Desenvolvimento Sustentável: ODS 4, meta 4.6.* https://brasil.un.org/pt-br/sdgs/4
- IBGE. *Censo 2022: taxa de analfabetismo cai de 9,6% para 7,0% em 12 anos.* Agência de Notícias IBGE, 2024.
- *INAF 2024: Indicador de Alfabetismo Funcional.* Divulgado em maio de 2025.
- Breiman, L. *Random Forests.* Machine Learning, 45, 2001.
- Friedman, J. *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 2001.
- Pedregosa et al. *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2011.
- Google. *Gemini API documentation.* https://ai.google.dev/gemini-api/docs

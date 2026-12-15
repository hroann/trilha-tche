# Como publicar o Trilha Tchê na internet

Este guia coloca **as duas versões** no ar, de graça, pelo GitHub e pelo Streamlit Community Cloud. No final você terá dois links que abrem no celular e no computador:

| Versão | Arquivo principal | Endereço sugerido |
|---|---|---|
| Banca | `app.py` | `trilha-tche-avaliacao.streamlit.app` |
| Aluno | `app_aluno.py` | `trilha-tche.streamlit.app` |

As duas saem do **mesmo repositório**. Você só cria dois apps no Streamlit apontando para arquivos diferentes.

---

## Antes de começar

1. Uma conta no GitHub: https://github.com/signup
2. Uma chave do Gemini: https://aistudio.google.com/apikey (opcional, sem ela o app abre em modo offline)
3. O Git instalado (https://git-scm.com/downloads) ou o GitHub Desktop. Se preferir, dá para enviar os arquivos pelo próprio site, no Passo 2B.

**Nunca envie o arquivo `.env` para o GitHub.** Ele guarda a sua chave. O `.gitignore` do projeto já impede isso.

## Passo 1. Testar no computador

```bash
pip install -r requirements.txt
streamlit run app.py
streamlit run app_aluno.py
```

Se as duas abrirem sem erro, está pronto.

## Passo 2. Enviar o projeto para o GitHub

O código já está em https://github.com/hroann/trilha-tche (repositório privado). Se for usar esse, pule para o Passo 3. Os itens abaixo servem para publicar em outra conta.

**2A. Pelo terminal**

1. Em https://github.com/new, crie um repositório chamado `trilha-tche`, marque **Public** e **não** marque "Add a README".
2. Na pasta do projeto, rode (troque `SEU-USUARIO` pelo seu usuário):

```bash
git init
git add .
git commit -m "Trilha Tchê: versão da apresentação"
git branch -M main
git remote add origin https://github.com/SEU-USUARIO/trilha-tche.git
git push -u origin main
```

Se o Git pedir senha, use um token de acesso (GitHub, Settings, Developer settings, Personal access tokens) ou entre pelo GitHub Desktop. Antes do commit, confira com `git status` que o `.env` não aparece na lista.

**2B. Pelo site**

1. Crie o repositório como no 2A.
2. Clique em **uploading an existing file**.
3. Arraste todo o conteúdo da pasta `trilha-tche`, menos o `.env`.
4. Clique em **Commit changes**.

A pasta `.streamlit` guarda as cores e as fontes. Como o nome começa com ponto, ela pode ficar escondida no seu computador. Sem ela o app funciona, mas abre com o visual padrão. No Windows, ative "Itens ocultos" no Explorador de Arquivos para vê-la; no Mac, use Command + Shift + ponto.

## Passo 3. Publicar a versão do aluno

1. Entre em https://share.streamlit.io com a sua conta do GitHub. Quando ele pedir, autorize o acesso a repositórios privados.
2. Clique em **Create app** e depois em **Yup, I have an app**.
3. Preencha:
   - **Repository:** `SEU-USUARIO/trilha-tche`
   - **Branch:** `main`
   - **Main file path:** `app_aluno.py`
   - **App URL:** `trilha-tche`
4. Abra **Advanced settings**:
   - **Python version:** `3.12`
   - **Secrets:**

     ```toml
     GEMINI_API_KEY = "cole_sua_chave_aqui"
     ```
5. Clique em **Deploy**. A primeira vez leva alguns minutos.
6. Com o app aberto, clique em **Share** (canto superior direito) e ligue **Make this app public**. Isso é obrigatório: um app que vem de repositório privado nasce privado, e o plano gratuito só aceita um app privado por vez. Sem esse passo, a versão da banca não pode ser criada e ninguém de fora consegue abrir o link.

## Passo 4. Publicar a versão da banca

Repita o Passo 3, inclusive o item 6 (tornar público), com duas mudanças:

- **Main file path:** `app.py`
- **App URL:** `trilha-tche-avaliacao`

Use a mesma chave nos Secrets. Se escolher endereços diferentes dos sugeridos, atualize a tabela "Acesse online" no `README.md` e o link do `README_ALUNO.md`.

## Passo 5. Antes da apresentação

- Apps gratuitos "dormem" depois de um tempo sem acesso. Abra os dois links uns 10 minutos antes e espere carregar.
- Teste uma explicação, uma foto e um desafio com áudio.
- Deixe os dois links abertos em abas separadas.

## Atualizar depois

Tudo o que for enviado ao GitHub aparece nos dois apps sozinho:

```bash
git add .
git commit -m "Descreva a mudança"
git push
```

Para trocar a chave: no painel do Streamlit Cloud, abra o app, depois **Settings** e **Secrets**.

## Problemas comuns

| O que aparece | O que fazer |
|---|---|
| "You are only allowed one private app" | Torne público o primeiro app (Share, Make this app public) e tente de novo. |
| Quem abre o link vê "You do not have access" | O app ainda está privado. Abra o app, clique em Share e ligue Make this app public. |
| `ModuleNotFoundError` | Confira se o `requirements.txt` está na raiz do repositório, junto com o `app.py`. |
| O app abre branco, sem o verde | Faltou a pasta `.streamlit`. Envie o arquivo `.streamlit/config.toml`. |
| "A leitura de fotos não está disponível" ou "Modo offline" | A chave não foi configurada. Revise os Secrets: o nome deve ser exatamente `GEMINI_API_KEY`, com a chave entre aspas. |
| Áudio não toca | O gTTS precisa de internet. Recarregue a página e tente de novo. |
| App "dormindo" | Clique no botão para acordar e espere cerca de 1 minuto. |
| Erro com o modelo `gemini-2.5-flash` | O app troca sozinho para `gemini-3.8-flash`. Se quiser fixar, adicione nos Secrets: `GEMINI_MODEL = "gemini-3.8-flash"`. |
| A instalação falha no scikit-learn | Confira se escolheu Python 3.12 em Advanced settings. |

## Rodar localmente com Secrets (opcional)

Em vez do `.env`, crie `.streamlit/secrets.toml` com:

```toml
GEMINI_API_KEY = "cole_sua_chave_aqui"
```

Esse arquivo está no `.gitignore` e não vai para o GitHub.

---

Referências: [Deploy your app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

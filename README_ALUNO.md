# Trilha Tchê: versão do aluno

**Seu apoio para entender papéis, contas e números do dia a dia.**

Acesse: https://trilha-tche.streamlit.app

---

## Para que serve

Sabe aquela conta de luz com palavras difíceis? A bula com letra pequena? O aviso do cartão TRI que ninguém entende?

O Trilha Tchê explica tudo isso em palavras simples. E lê em voz alta para você.

## O que dá para fazer

| Aba | O que acontece |
|---|---|
| Entender um papel | Você escreve o texto ou manda uma foto. O app diz se o texto é tranquilo, se pede atenção ou se é difícil. Depois explica o que ele quer dizer, mostra o significado das palavras difíceis e faz a conta, se tiver. |
| Treinar contas | Desafios de troco, contas da casa, avisos, bulas, medidas e receitas. Se você vai bem, os desafios ficam mais difíceis. Se precisa de mais prática, eles ficam mais fáceis. |
| Meu progresso | Quantos textos você entendeu, quantos desafios fez e quantos acertou. |

## Como usar em 3 passos

1. Abra o link no celular ou no computador.
2. Escolha uma aba lá em cima.
3. Aperte o botão amarelo. Para ouvir, aperte o botão de tocar logo abaixo do texto.

Quer a voz mais devagar? Ligue a opção **Falar mais devagar**, no topo da página.

## Feito para ser fácil

- Letras grandes e botões largos.
- Cores fortes, fáceis de ler, inclusive no sol.
- Tudo tem áudio.
- Nada de figurinhas ou símbolos confusos: só texto.
- Funciona com leitor de tela e com o teclado.
- Fala com você de adulto para adulto.

## Cuidados

- Use fotos de papéis sem dados pessoais sempre que puder.
- O Trilha Tchê ajuda a entender, mas não substitui profissionais. Na dúvida sobre remédios, fale com a farmácia ou o posto de saúde. Sobre contratos e cobranças, procure o Procon.
- O progresso fica salvo só enquanto a página está aberta.

## Para quem vai rodar no computador

```bash
pip install -r requirements.txt
streamlit run app_aluno.py
```

Para ler fotos e ter explicações completas, coloque a chave do Gemini no arquivo `.env` (veja o `.env.example`) ou nos Secrets do Streamlit Cloud. Sem a chave, o app funciona em modo offline: explica o texto com um glossário próprio e cria os desafios sozinho.

A documentação completa do projeto, com a parte técnica, está no [README.md](README.md).

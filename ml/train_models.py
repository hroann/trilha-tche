"""
Treinamento dos modelos de Machine Learning clássico do Trilha Tchê.

Executar:
    python -m ml.train_models

O script:
  1. Gera um dataset SINTÉTICO e BALANCEADO de textos do cotidiano em PT-BR
     (3 classes: simples, atencao, complexo), salvo em ml/dataset_complexidade.csv
  2. Treina o Modelo 1 (RandomForestClassifier) -> ml/complexity_model.joblib
  3. Gera um dataset sintético de desempenho de alunos e treina o
     Modelo 2 (GradientBoostingClassifier) -> ml/adaptive_model.joblib
  4. Calcula métricas reais em conjunto de TESTE separado (hold-out 25%) e
     validação cruzada (5 folds), salvando tudo em ml/metrics.json

Observação metodológica: os dados são sintéticos (gerados por templates com
sorteio de valores e "ruído" entre classes vizinhas). As métricas medem a
capacidade do modelo de aprender o padrão desses dados e devem ser lidas
como prova de conceito, não como desempenho em produção.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# Permite rodar tanto "python ml/train_models.py" quanto "python -m ml.train_models"
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import FEATURE_NAMES, extract_text_features, features_to_vector  # noqa: E402

ML_DIR = ROOT / "ml"
COMPLEXITY_MODEL_PATH = ML_DIR / "complexity_model.joblib"
ADAPTIVE_MODEL_PATH = ML_DIR / "adaptive_model.joblib"
METRICS_PATH = ML_DIR / "metrics.json"
DATASET_PATH = ML_DIR / "dataset_complexidade.csv"

SEED = 42
COMPLEXITY_CLASSES = ["simples", "atencao", "complexo"]
ADAPTIVE_CLASSES = ["reforco_basico", "manter_nivel", "avancar_nivel"]
ADAPTIVE_FEATURES = ["taxa_acerto", "tempo_medio_resposta_seg", "nivel_atual", "sequencia_acertos"]

# ---------------------------------------------------------------------------
# 1. Geração do dataset sintético de textos
# ---------------------------------------------------------------------------
PRODUTOS = ["arroz", "feijão", "café", "leite", "pão", "açúcar", "óleo", "ovos", "banana",
            "tomate", "carne moída", "erva-mate", "sabão em pó", "farinha", "batata", "frango"]
BAIRROS = ["Restinga", "Partenon", "Sarandi", "Cidade Baixa", "Menino Deus", "Lomba do Pinheiro",
           "Rubem Berta", "Cristal", "Azenha", "Bom Fim", "Navegantes", "Glória"]
NOMES = ["Dona Maria", "Seu João", "Ana", "Carlos", "Rosa", "Paulo", "Vera", "Jorge", "Lúcia", "Tiago"]
LINHAS = ["T5", "T11", "D43", "343", "R10", "B09", "C2", "T7"]
REMEDIOS = ["dipirona", "paracetamol", "ibuprofeno", "amoxicilina", "losartana", "omeprazol"]
EMPRESAS = ["CEEE Equatorial", "DMAE", "operadora de telefone", "loja de móveis", "financeira", "banco"]


def _preco(a: float = 2, b: float = 60) -> str:
    return f"R$ {random.uniform(a, b):.2f}".replace(".", ",")


def _data() -> str:
    return f"{random.randint(1, 28):02d}/{random.randint(1, 12):02d}/2026"


def _fill(t: str) -> str:
    """Preenche os marcadores {..} de um template com valores sorteados."""
    rep = {
        "{produto}": lambda: random.choice(PRODUTOS),
        "{produto2}": lambda: random.choice(PRODUTOS),
        "{bairro}": lambda: random.choice(BAIRROS),
        "{nome}": lambda: random.choice(NOMES),
        "{linha}": lambda: random.choice(LINHAS),
        "{remedio}": lambda: random.choice(REMEDIOS),
        "{empresa}": lambda: random.choice(EMPRESAS),
        "{preco}": lambda: _preco(),
        "{precoalto}": lambda: _preco(150, 2500),
        "{data}": _data,
        "{n}": lambda: str(random.randint(2, 12)),
        "{hora}": lambda: f"{random.randint(6, 20)}h",
        "{pct}": lambda: f"{random.choice([1, 2, 2.5, 3, 5, 8, 10, 12, 15, 20])}%".replace(".", ","),
        "{mg}": lambda: str(random.choice([250, 400, 500, 750])),
    }
    for chave, gerador in rep.items():
        while chave in t:
            t = t.replace(chave, gerador(), 1)
    return t


TEMPLATES = {
    "simples": [
        "O {produto} está em promoção.",
        "Hoje o {produto} custa {preco}.",
        "Leve dois e pague um.",
        "A feira do {bairro} abre às {hora}.",
        "{nome} foi ao mercado comprar {produto}.",
        "O ônibus {linha} passa no {bairro}.",
        "A aula começa às {hora}.",
        "Traga seu documento com foto.",
        "O posto de saúde abre cedo.",
        "Lave bem as mãos antes de comer.",
        "A reunião é na escola do {bairro}.",
        "Compre {produto} e {produto2} para a semana.",
        "O pão sai quentinho às {hora}.",
        "Beba bastante água.",
        "Feche a torneira ao escovar os dentes.",
        "Hoje tem chimarrão na praça.",
        "A loja fecha ao meio-dia.",
        "Tome o remédio depois do almoço.",
        "Use o cartão TRI no ônibus.",
        "O troco foi de {preco}.",
        "{nome} mora no {bairro}.",
        "A vacina é de graça.",
    ],
    "atencao": [
        "Sua conta de luz da {empresa} vence no dia {data} e o valor é {precoalto}.",
        "Recarregue o cartão TRI até sexta-feira para não ficar sem passagem.",
        "O pagamento pode ser feito no banco, na lotérica ou pelo aplicativo.",
        "Tome um comprimido de {remedio} de 8 em 8 horas, por {n} dias.",
        "A compra de {produto} ficou em {preco}, mas você pagou com {preco} e precisa conferir o troco.",
        "O prazo para fazer a matrícula na EJA termina em {data}.",
        "A conta de água do DMAE subiu {pct} em relação ao mês passado.",
        "No encarte, o quilo do {produto} sai por {preco} e o pacote de {produto2} por {preco}.",
        "Pague o boleto até o vencimento para evitar cobrança de multa.",
        "A geladeira custa {precoalto} à vista ou em {n} vezes sem juros no cartão.",
        "Leve o comprovante de residência e o CPF para fazer o cadastro no posto do {bairro}.",
        "Se a febre continuar por mais de 3 dias, procure a unidade de saúde.",
        "A tarifa do ônibus {linha} mudou e agora o valor é {preco}.",
        "Guarde a nota fiscal para trocar o produto em até 30 dias.",
        "Para a receita, use 2 xícaras de farinha, 3 ovos e 200 ml de leite.",
        "O desconto de {pct} vale só para quem pagar em dinheiro.",
        "A segunda via da conta pode ser retirada no site da {empresa}.",
        "A parcela do crediário de {preco} vence todo dia {n}.",
        "Não tome este remédio junto com bebida alcoólica.",
        "Confira se o valor cobrado no caixa é o mesmo da etiqueta da prateleira.",
        # avisos curtos com datas, valores e prazos (contas, encartes, receitas)
        "Vencimento: {data}.",
        "Valor a pagar: {precoalto}.",
        "Pague até {data} na lotérica ou no banco.",
        "Conta de água do DMAE: {precoalto}, vence em {data}.",
        "Arroz 5 kg por {preco}, leve 3 e pague 2 no {produto}.",
        "Desconto de {pct} no pagamento à vista.",
        "Tome {n} gotas de {remedio} de 6 em 6 horas.",
        "Receita: 3 xícaras de farinha e 250 g de manteiga para {n} pessoas.",
        "Leve RG, CPF e comprovante de residência.",
        "Recarga mínima do cartão TRI: {preco}.",
    ],
    "complexo": [
        "O não pagamento da fatura até a data de vencimento implicará a cobrança de multa de {pct} e juros de mora de {pct} ao mês, calculados pro rata die, acrescidos de correção monetária pelo IPCA.",
        "Em caso de inadimplência superior a 30 dias, o nome do titular poderá ser incluído nos órgãos de proteção ao crédito, como SPC e Serasa, mediante notificação prévia.",
        "O Custo Efetivo Total (CET) da operação de crédito consignado é de {pct} ao ano, já incluídos IOF, tarifas administrativas e encargos contratuais.",
        "A alíquota do ICMS incidente sobre o fornecimento de energia elétrica é de {pct}, conforme legislação estadual vigente, sendo destacada separadamente no documento fiscal.",
        "Posologia: administrar {mg} mg de {remedio} por via oral a cada 8 horas, não excedendo a dose máxima diária recomendada sem orientação médica.",
        "Contraindicações: este medicamento é contraindicado para pacientes com hipersensibilidade aos componentes da fórmula, gestantes e lactantes sem orientação médica.",
        "Reações adversas: podem ocorrer náuseas, tontura e reações de hipersensibilidade; em caso de superdosagem, procure atendimento médico imediatamente.",
        "O contratante declara estar ciente de que a rescisão antecipada do contrato, antes do término da vigência, acarretará penalidade equivalente a {pct} do saldo devedor.",
        "O parcelamento do débito em {n} parcelas mensais está sujeito à incidência de juros remuneratórios de {pct} ao mês e à aprovação da análise de crédito.",
        "A utilização do crédito rotativo do cartão está limitada a 30 dias, após os quais o saldo remanescente deverá ser obrigatoriamente parcelado conforme regulamentação do Banco Central.",
        "Fica o requerente notificado de que o pedido foi indeferido por ausência de documentação comprobatória, podendo apresentar recurso no prazo de {n} dias úteis.",
        "O reajuste anual das tarifas será aplicado conforme índice definido pela agência reguladora, observada a revisão tarifária periódica prevista na concessão.",
        "A quitação antecipada do financiamento confere ao contratante o direito à amortização proporcional dos juros, nos termos da cláusula décima segunda.",
        "O beneficiário deverá comparecer munido de documento de identificação, CPF e número do NIS para a atualização cadastral, sob pena de suspensão do benefício.",
        "Interação medicamentosa: o uso concomitante de {remedio} com anticoagulantes pode potencializar o risco de sangramento, devendo ser evitado sem acompanhamento farmacêutico.",
        "Após o vencimento, o boleto deverá ser atualizado no site do cedente, sob pena de protesto do título e negativação do sacado.",
        "A anuidade do cartão será cobrada em {n} parcelas de {preco}, podendo haver estorno proporcional em caso de cancelamento dentro do período de vigência.",
        "Doravante, os débitos supracitados serão corrigidos monetariamente pela taxa Selic, acrescidos de encargos moratórios previstos em contrato.",
        # frases curtas, mas carregadas de jargão (bulas, boletos e contratos reais são assim)
        "Posologia: {mg} mg por via oral a cada 8 horas.",
        "Contraindicado para gestantes e lactantes.",
        "Hipersensibilidade aos componentes da fórmula.",
        "Juros de mora: {pct} ao mês pro rata.",
        "Multa por inadimplência: {pct} sobre o saldo devedor.",
        "IOF e CET conforme cláusula quinta.",
        "Encargos: correção monetária pelo IPCA.",
        "Vigência: 12 meses, com prorrogação automática.",
        "Alíquota de ICMS: {pct}.",
        "Sujeito a protesto e negativação após o vencimento.",
        "Pedido indeferido mediante parecer técnico.",
        "Superdosagem: procurar atendimento e levar a embalagem.",
    ],
}

# Quantidade de frases por texto, por classe (mín, máx)
N_FRASES = {"simples": (1, 5), "atencao": (1, 4), "complexo": (1, 4)}
VIZINHO = {"simples": ["atencao"], "atencao": ["simples", "complexo"], "complexo": ["atencao"]}
PROB_RUIDO = 0.12  # chance de cada frase vir de uma classe vizinha (deixa o problema realista)


def gerar_texto(classe: str) -> str:
    n = random.randint(*N_FRASES[classe])
    frases = []
    for _ in range(n):
        origem = classe
        if random.random() < PROB_RUIDO:
            origem = random.choice(VIZINHO[classe])
        frases.append(_fill(random.choice(TEMPLATES[origem])))
    return " ".join(frases)


def gerar_dataset_textos(n_por_classe: int = 150, seed: int = SEED) -> pd.DataFrame:
    """Gera um DataFrame balanceado com colunas: texto, rotulo + features."""
    random.seed(seed)
    linhas = []
    for classe in COMPLEXITY_CLASSES:
        for _ in range(n_por_classe):
            texto = gerar_texto(classe)
            feats = extract_text_features(texto)
            linhas.append({"texto": texto, "rotulo": classe, **feats})
    df = pd.DataFrame(linhas).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Geração do dataset sintético de desempenho (modelo adaptativo)
# ---------------------------------------------------------------------------
def politica_pedagogica(taxa: float, tempo: float, nivel: int, seq: int) -> str:
    """
    Regra pedagógica usada para ROTULAR os dados sintéticos (o "professor").
    O modelo aprende a imitar essa política a partir dos exemplos (com ruído),
    o que permite trocar a regra por dados reais de turmas no futuro.
    """
    if taxa < 0.5 or (taxa < 0.65 and tempo > 60):
        return "reforco_basico"
    if nivel < 3 and taxa >= 0.75 and seq >= 3 and tempo <= 45:
        return "avancar_nivel"
    return "manter_nivel"


def gerar_dataset_adaptativo(n_total: int = 4000, seed: int = SEED, ruido: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    linhas = []
    for _ in range(n_total):
        nivel = int(rng.integers(1, 4))
        taxa = float(np.clip(rng.beta(2.2, 1.6), 0, 1))
        # quem acerta mais tende a responder mais rápido (correlação realista)
        tempo = float(np.clip(rng.normal(70 - 40 * taxa + 6 * nivel, 18), 4, 180))
        # sequência atual de acertos: tende a ser maior para quem acerta mais,
        # mas pode ser curta mesmo com taxa alta (ex.: acabou de errar uma)
        seq = int(min(10, rng.poisson(taxa * 4)))
        rot = politica_pedagogica(taxa, tempo, nivel, seq)
        if rng.random() < ruido:  # ruído de rotulagem (professores discordam às vezes)
            rot = str(rng.choice(ADAPTIVE_CLASSES))
        linhas.append({
            "taxa_acerto": round(taxa, 3),
            "tempo_medio_resposta_seg": round(tempo, 1),
            "nivel_atual": nivel,
            "sequencia_acertos": seq,
            "acao": rot,
        })
    df = pd.DataFrame(linhas)
    # balanceamento por subamostragem da classe majoritária
    menor = df["acao"].value_counts().min()
    partes = [df[df["acao"] == c].sample(menor, random_state=seed) for c in ADAPTIVE_CLASSES]
    df = pd.concat(partes).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Treino + métricas
# ---------------------------------------------------------------------------
def _avaliar(modelo, X_train, X_test, y_train, y_test, X_all, y_all, classes, feature_names):
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(modelo.__class__(**modelo.get_params()), X_all, y_all, cv=cv, scoring="accuracy")
    importancias = dict(zip(feature_names, [round(float(v), 4) for v in modelo.feature_importances_]))
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "cv_accuracy_media": round(float(cv_scores.mean()), 4),
        "cv_accuracy_desvio": round(float(cv_scores.std()), 4),
        "classification_report": classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": classes, "matriz": confusion_matrix(y_test, y_pred, labels=classes).tolist()},
        "feature_importances": dict(sorted(importancias.items(), key=lambda kv: kv[1], reverse=True)),
        "n_treino": int(len(X_train)),
        "n_teste": int(len(X_test)),
    }


def treinar_modelo_complexidade(n_por_classe: int = 150) -> dict:
    df = gerar_dataset_textos(n_por_classe)
    df.to_csv(DATASET_PATH, index=False, encoding="utf-8")
    X = np.array([features_to_vector(r) for r in df[FEATURE_NAMES].to_dict("records")])
    y = df["rotulo"].to_numpy(dtype=str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    modelo = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2,
                                    class_weight="balanced", random_state=SEED, n_jobs=-1)
    metricas = _avaliar(modelo, X_tr, X_te, y_tr, y_te, X, y, COMPLEXITY_CLASSES, FEATURE_NAMES)
    # médias por classe: ajudam a interpretar o modelo na aba técnica
    metricas["medias_por_classe"] = (df.groupby("rotulo")[FEATURE_NAMES].mean().round(3)
                                     .reindex(COMPLEXITY_CLASSES).to_dict(orient="index"))
    metricas["n_amostras"] = int(len(df))
    metricas["distribuicao_classes"] = df["rotulo"].value_counts().to_dict()
    metricas["algoritmo"] = "RandomForestClassifier(n_estimators=200, max_depth=8)"
    joblib.dump({"model": modelo, "feature_names": FEATURE_NAMES, "classes": list(modelo.classes_)},
                COMPLEXITY_MODEL_PATH)
    return metricas


def treinar_modelo_adaptativo() -> dict:
    df = gerar_dataset_adaptativo()
    X = df[ADAPTIVE_FEATURES].to_numpy(dtype=float)
    y = df["acao"].to_numpy(dtype=str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    modelo = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=SEED)
    metricas = _avaliar(modelo, X_tr, X_te, y_tr, y_te, X, y, ADAPTIVE_CLASSES, ADAPTIVE_FEATURES)
    metricas["n_amostras"] = int(len(df))
    metricas["distribuicao_classes"] = df["acao"].value_counts().to_dict()
    metricas["algoritmo"] = "GradientBoostingClassifier(n_estimators=150, max_depth=3)"
    joblib.dump({"model": modelo, "feature_names": ADAPTIVE_FEATURES, "classes": list(modelo.classes_)},
                ADAPTIVE_MODEL_PATH)
    return metricas


def train_all(verbose: bool = True) -> dict:
    """Treina os dois modelos, salva .joblib e metrics.json. Retorna as métricas."""
    ML_DIR.mkdir(parents=True, exist_ok=True)
    m1 = treinar_modelo_complexidade()
    m2 = treinar_modelo_adaptativo()
    resumo = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "complexidade": m1,
        "adaptativo": m2,
    }
    METRICS_PATH.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("=" * 60)
        print("TRILHA TCHÊ - Treinamento concluído")
        print("=" * 60)
        print(f"[Modelo 1] Complexidade  | amostras={m1['n_amostras']} | acc={m1['accuracy']:.3f} "
              f"| F1={m1['f1_macro']:.3f} | CV={m1['cv_accuracy_media']:.3f}±{m1['cv_accuracy_desvio']:.3f}")
        print("  Importância das features:", m1["feature_importances"])
        print(f"[Modelo 2] Adaptativo    | amostras={m2['n_amostras']} | acc={m2['accuracy']:.3f} "
              f"| F1={m2['f1_macro']:.3f} | CV={m2['cv_accuracy_media']:.3f}±{m2['cv_accuracy_desvio']:.3f}")
        print("  Importância das features:", m2["feature_importances"])
        print(f"Arquivos salvos em: {ML_DIR}")
    return resumo


if __name__ == "__main__":
    train_all()

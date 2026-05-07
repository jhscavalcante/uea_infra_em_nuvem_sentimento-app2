"""
train.py — Treina o modelo de análise de sentimento e registra no MLflow/DagsHub.

Execute UMA VEZ por experimento, mudando os parâmetros marcados com # MUDE AQUI:
    python src/train.py

Experimento 1 (baseline)  : MAX_FEATURES=3000, NGRAM_MAX=1, C=0.1
Experimento 2 (bigramas)  : MAX_FEATURES=5000, NGRAM_MAX=2, C=1.0
Experimento 3 (vocab largo): MAX_FEATURES=10000, NGRAM_MAX=2, C=10.0
"""
import warnings
warnings.filterwarnings("ignore", "Setuptools is replacing distutils.")
import setuptools
import os
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from dotenv import load_dotenv

# Importa a função de preparação de dados do nosso módulo
from prepare_data import load_and_split

# ── Carrega as credenciais do arquivo .env ───────────────────────────────────
load_dotenv()

DAGSHUB_USER  = os.getenv("DAGSHUB_USER")
DAGSHUB_REPO  = os.getenv("DAGSHUB_REPO")
DAGSHUB_TOKEN = os.getenv("DAGSHUB_TOKEN")

# ── Aponta o MLflow para o servidor do DagsHub ───────────────────────────────
# O DagsHub oferece um servidor MLflow gratuito para cada repositório.
# A URL segue o padrão: https://dagshub.com/USUARIO/REPOSITORIO.mlflow
mlflow.set_tracking_uri(
    f"https://dagshub.com/{DAGSHUB_USER}/{DAGSHUB_REPO}.mlflow"
)

# Autenticação via variáveis de ambiente (não coloque credenciais no código!)
os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_USER
os.environ["MLFLOW_TRACKING_PASSWORD"] = DAGSHUB_TOKEN

# Nome do experimento no MLflow (agrupa todos os runs)
mlflow.set_experiment("analise-sentimento")


# ════════════════════════════════════════════════════════════════════════════
# LISTA DE EXPERIMENTOS PARA EXECUTAR
# ════════════════════════════════════════════════════════════════════════════
EXPERIMENTS = [
    {
        "max_features": 3000,
        "ngram_max": 1,
        "c": 0.1,
        "run_name": "exp-1-baseline"
    },
    {
        "max_features": 5000,
        "ngram_max": 2,
        "c": 1.0,
        "run_name": "exp-2-bigramas"
    },
    {
        "max_features": 10000,
        "ngram_max": 2,
        "c": 10.0,
        "run_name": "exp-3-vocab-largo"
    }
]
# ════════════════════════════════════════════════════════════════════════════


def train_model(config):
    """
    Executa o treinamento de um modelo com base na configuração fornecida.
    """
    max_features = config["max_features"]
    ngram_max = config["ngram_max"]
    c = config["c"]
    run_name = config["run_name"]

    # Carrega e divide os dados
    X_train, X_test, y_train, y_test = load_and_split()
    print(f"\n🚀 Iniciando experimento: {run_name}")
    print(f"Config: features={max_features}, ngrams=(1,{ngram_max}), C={c}")

    # Inicia um run no MLflow
    with mlflow.start_run(run_name=run_name):

        # 1. Loga os parâmetros do experimento
        mlflow.log_params({
            "max_features": max_features,
            "ngram_range":  f"(1,{ngram_max})",
            "C":            c,
            "solver":       "lbfgs",
            "test_size":    0.2,
            "dataset":      "data/reviews.csv",
        })

        # 2. Cria o pipeline: TF-IDF → Regressão Logística
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, ngram_max),
                strip_accents="unicode",
                sublinear_tf=True,
            )),
            ("clf", LogisticRegression(
                C=c,
                max_iter=1000,
                solver="lbfgs",
                multi_class="multinomial",
            )),
        ])

        # 3. Treina o modelo
        pipeline.fit(X_train, y_train)

        # 4. Avalia no conjunto de teste
        y_pred = pipeline.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        f1     = f1_score(y_test, y_pred, average="weighted")

        print("-" * 30)
        print(classification_report(y_test, y_pred))
        print("-" * 30)

        # 5. Loga as métricas no MLflow
        mlflow.log_metrics({
            "accuracy":    acc,
            "f1_weighted": f1,
        })

        # 6. Registra o modelo no MLflow Model Registry
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name="SentimentClassifier",
        )

        print(f"✅ Run '{run_name}' finalizado!")
        print(f"Acurácia : {acc:.2%}")
        print(f"F1 Score : {f1:.3f}")
        print(f"Visualize em: https://dagshub.com/{DAGSHUB_USER}/{DAGSHUB_REPO}")


if __name__ == "__main__":
    print(f"=== Iniciando Pipeline de Experimentos ({len(EXPERIMENTS)} rodadas) ===")
    
    for config in EXPERIMENTS:
        try:
            train_model(config)
        except Exception as e:
            print(f"❌ Erro no experimento {config['run_name']}: {e}")
            continue
            
    print("\n=== Todos os experimentos foram processados! ===")

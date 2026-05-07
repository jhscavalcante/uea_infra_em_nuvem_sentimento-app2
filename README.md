# 💬 Análise de Sentimento de Reviews

Aplicação de Machine Learning que classifica textos de reviews de produtos em **positivo**, **negativo** ou **neutro**.

O projeto cobre todo o ciclo de vida de um modelo de ML: desde a preparação dos dados até o deploy via Docker, com rastreamento de experimentos no **DagsHub** usando **MLflow**.

---

## 🗺️ Visão Geral da Arquitetura

```
reviews.csv  →  prepare_data.py  →  train.py  →  DagsHub (MLflow)
                                                         ↓
                                               evaluate.py (baixa o melhor modelo)
                                                         ↓
                                                    model.pkl
                                                         ↓
                                                    app.py (Streamlit)
                                                         ↓
                                               Docker → Deploy (Render)
```

---

## 📁 Estrutura do Projeto

```
aula04-sentimento-app2/
│
├── data/
│   └── reviews.csv          # Dataset com colunas "texto" e "sentimento"
│
├── src/
│   ├── prepare_data.py      # Carrega, limpa e divide os dados
│   ├── train.py             # Treina os modelos e envia resultados ao MLflow
│   └── evaluate.py          # Baixa o melhor modelo do DagsHub e salva como model.pkl
│
├── app.py                   # Interface web (Streamlit)
├── Dockerfile               # Empacota a aplicação para deploy
├── requirements.txt         # Dependências do projeto
├── Makefile                 # Atalhos para todos os comandos
├── .env                     # Suas credenciais (NÃO versionar no Git!)
└── .env.example             # Modelo do arquivo .env (pode versionar)
```

---

## ⚙️ Tecnologias Utilizadas

| Tecnologia | Para quê? |
|---|---|
| **scikit-learn** | TF-IDF + Regressão Logística (modelo de ML) |
| **MLflow** | Rastreamento de experimentos (métricas, parâmetros, modelos) |
| **DagsHub** | Servidor remoto gratuito para o MLflow |
| **Streamlit** | Interface web interativa para usar o modelo |
| **Docker** | Empacotamento e deploy da aplicação |
| **python-dotenv** | Gerenciamento seguro de credenciais via arquivo `.env` |

---

## 🚀 Como Executar o Projeto

### Pré-requisitos

- Python 3.10 instalado na sua máquina
- Docker instalado (só se quiser rodar via container)
- Uma conta no [DagsHub](https://dagshub.com) com um repositório criado

---

### Passo 1 — Configurar as Credenciais

Copie o arquivo de exemplo e preencha com os seus dados:

```bash
cp .env.example .env
```

Abra o arquivo `.env` e preencha:

```
DAGSHUB_USER=seu_usuario_aqui
DAGSHUB_REPO=nome_do_seu_repositorio
DAGSHUB_TOKEN=seu_token_aqui
```

> 💡 **Onde encontrar o token?** Acesse DagsHub → *User Settings* → *Tokens* → *New Token*

---

### Passo 2 — Instalar o Ambiente

Cria o ambiente virtual e instala todas as dependências:

```bash
make install
```

Para verificar se tudo foi instalado corretamente:

```bash
make test
```

---

### Passo 3 — Preparar os Dados

Verifica o dataset e exibe um resumo das amostras:

```bash
make run-prepare_data
```

> O script espera um arquivo `data/reviews.csv` com as colunas `texto` e `sentimento`.

---

### Passo 4 — Treinar os Modelos

Executa 3 experimentos com configurações diferentes e envia os resultados para o DagsHub:

```bash
make run-experiments
```

Os 3 experimentos são:

| Experimento | max_features | ngrams | C |
|---|---|---|---|
| `exp-1-baseline` | 3.000 | (1,1) | 0,1 |
| `exp-2-bigramas` | 5.000 | (1,2) | 1,0 |
| `exp-3-vocab-largo` | 10.000 | (1,2) | 10,0 |

Após executar, acesse o DagsHub para comparar os resultados e promover o melhor modelo para **produção**.

---

### Passo 5 — Baixar o Melhor Modelo

Depois de promover um modelo para produção no DagsHub, execute:

```bash
make run-evaluate
```

Isso baixa o modelo marcado como `@production` e salva como `model.pkl` na raiz do projeto.

---

### Passo 6 — Rodar a Aplicação

#### 🅰️ Modo direto (sem Docker)

```bash
make run-app
```

Acesse em: **http://localhost:8501**

#### 🅱️ Modo Docker (recomendado para deploy)

Primeiro, construa a imagem (isso já baixa o modelo automaticamente):

```bash
make docker-build
```

Depois, inicie o container:

```bash
make docker-run
```

Acesse em: **http://localhost:8501**

---

## 📋 Referência Rápida dos Comandos

```bash
make install          # Cria o ambiente virtual e instala dependências
make test             # Verifica o ambiente e lista os pacotes instalados
make clean            # Remove o ambiente virtual e arquivos temporários
make run-prepare_data # Explora e valida o dataset
make run-experiments  # Treina os 3 modelos e envia ao DagsHub
make run-evaluate     # Baixa o modelo de produção do DagsHub
make run-app          # Inicia a aplicação Streamlit localmente
make docker-build     # Constrói a imagem Docker
make docker-run       # Roda o container Docker na porta 8501
```

---

## 🔒 Segurança

- **Nunca versione o arquivo `.env`** — ele contém seu token secreto do DagsHub.
- Verifique se `.env` está listado no seu `.gitignore` antes de fazer qualquer `git push`.
- O `Dockerfile` utiliza `ARG` para receber as credenciais apenas durante o build; elas **não ficam gravadas na imagem final**.

---

## 🔄 Fluxo Resumido

```
1. make install         → prepara o ambiente
2. make run-experiments → treina os modelos
   └── Acesse o DagsHub → promova o melhor para "production"
3. make run-evaluate    → baixa o modelo de produção
4. make run-app         → usa o modelo na interface web
```

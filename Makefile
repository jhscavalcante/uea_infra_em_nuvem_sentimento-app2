# Carrega variáveis de ambiente do arquivo .env
-include .env
export

# Variáveis para fácil manutenção
VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip
STREAMLIT = $(VENV)/bin/streamlit

# Define quais alvos não são arquivos físicos
.PHONY: install venv test clean help run-experiments run-evaluate run-app docker-build docker-run

# Alvo padrão que explica o que o Makefile faz
help:
	@echo "Comandos disponíveis:"
	@echo "  make install  - Cria venv e instala dependências"
	@echo "  make test             - Verifica o ambiente e pacotes"
	@echo "  make clean            - Remove o ambiente virtual e arquivos temporários"
	@echo "  make run-experiments  - Executa a pipeline de experimentos"
	@echo "  make run-evaluate     - Baixa o melhor modelo (que está em produção: DagsHub)"
	@echo "  make run-app          - Inicia a aplicação Streamlit"
	@echo "  make docker-build     - Constrói a imagem Docker com as credenciais"
	@echo "  make docker-run       - Inicia a aplicação Docker"

# Cria o ambiente virtual apenas se não existir
venv:
	python3.10 -m venv $(VENV)
	$(PIP) install --upgrade pip

# Instala as dependências usando o venv criado
install: venv
	$(PIP) install -r requirements.txt

# Verifica o estado do ambiente
test:
	@echo "Interpretador Python em uso: $$(./$(PYTHON) -c 'import sys; print(sys.executable)')"
	@$(PIP) list

# Remove rastros do ambiente para um novo começo
clean:
	rm -rf $(VENV)
	find . -type d -name "__pycache__" -exec rm -rf {} +

# Explorando os dados
run-prepare_data:
	$(PYTHON) src/prepare_data.py

# Pipeline de Experimentos
run-experiments:
	$(PYTHON) src/train.py

# Baixa o melhor modelo (que está em produção)
run-evaluate:
	$(PYTHON) src/evaluate.py

# Iniciar a aplicação no streamlit (sem docker)
run-app:
	$(STREAMLIT) run app.py

# Construir a imagem Docker
docker-build:
	docker build \
		--build-arg DAGSHUB_USER=$(DAGSHUB_USER) \
		--build-arg DAGSHUB_REPO=$(DAGSHUB_REPO) \
		--build-arg DAGSHUB_TOKEN=$(DAGSHUB_TOKEN) \
		-t sentimento-app2 .

# Rodar o container Docker
docker-run:
	docker run -p 8501:8501 sentimento-app2
FROM python:3.10-slim

# Métadonnées
LABEL maintainer="Golf RAG System"
LABEL description="Local RAG system for golf rules"

# Variables d'environnement
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Installer dépendances système
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Répertoire de travail
WORKDIR /app

# Copier requirements
COPY requirements.txt .

# Installer dépendances Python
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Télécharger modèles spaCy
RUN python -m spacy download fr_core_news_sm && \
    python -m spacy download en_core_news_sm

# Copier l'application
COPY . .

# Créer répertoires
RUN mkdir -p data/raw data/processed data/vectors data/test \
             logs models/llm models/embeddings models/reranker

# Exposer les ports
EXPOSE 8000 8501

# Commande par défaut (API)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

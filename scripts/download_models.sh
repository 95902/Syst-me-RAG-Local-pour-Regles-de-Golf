#!/bin/bash

# Script pour télécharger tous les modèles locaux

echo "📥 Téléchargement des modèles locaux pour Golf RAG"
echo "=================================================="

# Créer les répertoires
mkdir -p models/llm
mkdir -p models/embeddings
mkdir -p models/reranker

# 1. Télécharger LLM (Mistral-7B-Instruct GGUF)
echo ""
echo "1️⃣ Téléchargement LLM (Mistral-7B-Instruct)..."
echo "Taille: ~4GB (quantized Q4_K_M)"
echo ""

cd models/llm

# Option 1: avec wget
if command -v wget &> /dev/null; then
    echo "Utilisation de wget..."
    wget -c https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf
# Option 2: avec curl
elif command -v curl &> /dev/null; then
    echo "Utilisation de curl..."
    curl -L -C - -o mistral-7b-instruct-v0.2.Q4_K_M.gguf \
        https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf
else
    echo "❌ wget ou curl requis pour télécharger"
    echo "Ou utilisez huggingface-cli:"
    echo "  pip install huggingface-hub[cli]"
    echo "  huggingface-cli download TheBloke/Mistral-7B-Instruct-v0.2-GGUF \\"
    echo "    mistral-7b-instruct-v0.2.Q4_K_M.gguf --local-dir ."
fi

cd ../..

# 2. Télécharger Embeddings
echo ""
echo "2️⃣ Téléchargement modèle Embeddings..."
echo "Taille: ~2GB"
echo ""

python3 << 'PYTHON_SCRIPT'
from sentence_transformers import SentenceTransformer
import os

os.makedirs("models/embeddings", exist_ok=True)

try:
    print("Téléchargement de intfloat/multilingual-e5-large...")
    model = SentenceTransformer('intfloat/multilingual-e5-large')
    model.save('models/embeddings/multilingual-e5-large')
    print('✅ Embeddings model downloaded')
except Exception as e:
    print(f'❌ Erreur: {e}')
PYTHON_SCRIPT

# 3. Télécharger Reranker (optionnel)
echo ""
echo "3️⃣ Téléchargement modèle Reranker (optionnel)..."
echo "Taille: ~1.5GB"
echo ""

python3 << 'PYTHON_SCRIPT'
from sentence_transformers import CrossEncoder
import os

os.makedirs("models/reranker", exist_ok=True)

try:
    print("Téléchargement de BAAI/bge-reranker-v2-m3...")
    model = CrossEncoder('BAAI/bge-reranker-v2-m3')
    model.save('models/reranker/bge-reranker-v2-m3')
    print('✅ Reranker model downloaded')
except Exception as e:
    print(f'❌ Erreur: {e}')
PYTHON_SCRIPT

# 4. Télécharger modèles spaCy
echo ""
echo "4️⃣ Téléchargement modèles spaCy..."
echo ""

python3 -m spacy download fr_core_news_sm
python3 -m spacy download en_core_web_sm

echo ""
echo "✅ Tous les modèles ont été téléchargés!"
echo ""
echo "📊 Espace disque utilisé:"
du -sh models/ 2>/dev/null || echo "Impossible de calculer la taille"

echo ""
echo "🚀 Prochaines étapes:"
echo "   1. Placez vos PDFs dans data/raw/"
echo "   2. Lancez l'ingestion: python scripts/ingest_data.py"
echo "   3. Démarrez l'API: uvicorn src.api.main:app --reload"
echo "   4. Ou lancez l'UI: streamlit run src/ui/streamlit_app.py"

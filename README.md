# 🏌️ Système RAG Local pour Règles de Golf

Système RAG (Retrieval-Augmented Generation) **100% local** pour répondre aux questions sur les règles officielles du golf, utilisant des modèles open-source auto-hébergés.

## ✨ Caractéristiques

- 🔒 **100% Local** - Aucune dépendance aux APIs cloud (OpenAI, Claude, etc.)
- 🤖 **LLM Local** - Mistral-7B-Instruct quantized (GGUF)
- 🔍 **Retrieval Hybride** - Vectoriel (embeddings) + BM25 (mots-clés)
- 🌐 **Multilingue** - Support français et anglais
- ⚡ **Performant** - Optimisé pour CPU/GPU
- 📚 **Complet** - API REST + Interface Streamlit
- 🎯 **Précis** - Re-ranking avec cross-encoder

## 📋 Prérequis

### Configuration Minimale

- **OS**: Linux / macOS / Windows
- **CPU**: 4 cores minimum
- **RAM**: 16 GB minimum
- **Disque**: 20 GB disponible
- **Python**: 3.10+

### Configuration Recommandée

- **RAM**: 32 GB
- **GPU**: NVIDIA avec 8GB+ VRAM (optionnel mais recommandé)
- **Disque**: SSD

## 🚀 Installation

### 1. Cloner le repository

```bash
git clone <repository-url>
cd Syst-me-RAG-Local-pour-Regles-de-Golf
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# ou
venv\Scripts\activate  # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les modèles

```bash
chmod +x scripts/download_models.sh
./scripts/download_models.sh
```

Cela téléchargera:
- **Mistral-7B-Instruct** (~4GB) - LLM pour génération
- **multilingual-e5-large** (~2GB) - Embeddings multilingues
- **bge-reranker-v2-m3** (~1.5GB) - Reranker (optionnel)
- **Modèles spaCy** - NLP français/anglais

> ⚠️ **Note**: Le téléchargement peut prendre du temps selon votre connexion.

### 5. Préparer les données

Placez vos PDFs de règles de golf dans `data/raw/`:

```bash
mkdir -p data/raw
# Copier vos PDFs ici, par exemple:
# - regles_officielles_fr_2023.pdf
# - official_rules_en_2023.pdf
```

### 6. Ingérer les données

```bash
python scripts/ingest_data.py
```

Ce script va:
1. Charger les PDFs
2. Découper intelligemment par règles
3. Extraire les métadonnées
4. Générer les embeddings
5. Stocker dans ChromaDB

## 🎮 Utilisation

### Interface Streamlit (Recommandé)

```bash
streamlit run src/ui/streamlit_app.py
```

Ouvrez http://localhost:8501 dans votre navigateur.

### API REST

```bash
uvicorn src.api.main:app --reload
```

API disponible sur http://localhost:8000

Documentation interactive: http://localhost:8000/docs

#### Exemples d'appels API

```python
import requests

# Poser une question
response = requests.post("http://localhost:8000/query", json={
    "question": "Combien de clubs puis-je avoir dans mon sac ?",
    "language": "fr",
    "difficulty_level": "beginner",
    "max_results": 3
})

print(response.json())
```

```bash
# Avec curl
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Que faire si ma balle tombe dans l eau ?",
    "language": "fr",
    "max_results": 3
  }'
```

### Docker

```bash
# Avec Docker Compose
cd docker
docker-compose up -d

# API: http://localhost:8000
# UI: http://localhost:8501
```

## 📁 Structure du Projet

```
golf-rag-local/
├── src/
│   ├── ingestion/        # Chargement et découpage PDFs
│   ├── embeddings/       # Embeddings locaux et vector store
│   ├── retrieval/        # Retrieval hybride et reranking
│   ├── generation/       # LLM local et prompts
│   ├── evaluation/       # Métriques de qualité
│   ├── api/             # API FastAPI
│   ├── ui/              # Interface Streamlit
│   └── utils/           # Utilitaires
├── data/
│   ├── raw/             # PDFs originaux
│   ├── vectors/         # Base vectorielle ChromaDB
│   └── test/            # Dataset de test
├── models/
│   ├── llm/             # Modèle LLM (Mistral)
│   ├── embeddings/      # Modèle embeddings
│   └── reranker/        # Modèle reranking
├── config/
│   └── config.yaml      # Configuration centrale
├── scripts/
│   ├── download_models.sh
│   └── ingest_data.py
└── docker/
    ├── Dockerfile
    └── docker-compose.yml
```

## ⚙️ Configuration

Éditez `config/config.yaml` pour personnaliser:

```yaml
models:
  llm_path: "models/llm/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
  llm_n_gpu_layers: 0  # 35 pour GPU complet
  embeddings_device: "cpu"  # "cuda" pour GPU

retrieval:
  hybrid_enabled: true
  vector_weight: 0.7
  bm25_weight: 0.3
  top_k: 5
```

### Activer le GPU

Pour utiliser le GPU avec llama-cpp-python:

```bash
# Désinstaller version CPU
pip uninstall llama-cpp-python

# Installer version CUDA
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python

# Configurer dans config.yaml
llm_n_gpu_layers: 35  # Nombre de layers sur GPU
embeddings_device: "cuda"
```

## 📊 Performance

### Temps de Réponse Moyens

| Configuration | Retrieval | Génération | Total |
|--------------|-----------|------------|-------|
| CPU (8 cores) | ~0.3s | ~8s | ~8.5s |
| GPU (RTX 3060) | ~0.3s | ~2s | ~2.5s |
| GPU (RTX 4090) | ~0.2s | ~0.8s | ~1s |

### Utilisation Mémoire

| Composant | RAM/VRAM |
|-----------|----------|
| LLM (Q4) | ~4GB |
| Embeddings | ~2GB |
| Vector Store | ~500MB |
| **Total** | **~8GB** |

## 🧪 Tests

```bash
# Lancer tous les tests
pytest

# Tests spécifiques
pytest tests/test_ingestion.py
pytest tests/test_retrieval.py

# Avec couverture
pytest --cov=src tests/
```

## 📚 Modèles Utilisés

### LLM (Génération)
- **Mistral-7B-Instruct-v0.2** (Q4_K_M quantization)
- Taille: ~4GB
- Licence: Apache 2.0
- Source: [TheBloke/Mistral-7B-Instruct-v0.2-GGUF](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF)

### Embeddings (Vectorisation)
- **intfloat/multilingual-e5-large**
- Dimensions: 1024
- Multilingue (100+ langues)
- Licence: MIT
- Source: [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large)

### Reranker (Optionnel)
- **BAAI/bge-reranker-v2-m3**
- Améliore précision de 10-15%
- Licence: MIT
- Source: [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

## 🔧 Dépannage

### Erreur: Modèle LLM non trouvé

Vérifiez que le modèle est téléchargé:
```bash
ls -lh models/llm/
```

Si absent, relancez:
```bash
./scripts/download_models.sh
```

### Erreur: Out of Memory

Réduisez la taille du contexte dans `config.yaml`:
```yaml
llm_context_size: 2048  # Au lieu de 4096
```

Ou utilisez un modèle plus petit (Phi-3-mini).

### Performance lente

1. Activez le GPU si disponible
2. Réduisez `llm_n_threads` (peut paradoxalement améliorer)
3. Utilisez une quantization plus agressive (Q3, Q4)

### ChromaDB: Collection vide

Relancez l'ingestion:
```bash
python scripts/ingest_data.py
```

## 🤝 Contribution

Les contributions sont bienvenues!

1. Fork le projet
2. Créez une branche (`git checkout -b feature/amelioration`)
3. Committez (`git commit -m 'Ajout fonctionnalité'`)
4. Push (`git push origin feature/amelioration`)
5. Ouvrez une Pull Request

## 📝 Licence

Ce projet est sous licence MIT. Voir [LICENSE](LICENSE) pour plus de détails.

## 🙏 Remerciements

- [LangChain](https://langchain.com/) - Framework RAG
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - Inférence LLM local
- [Chroma](https://www.trychroma.com/) - Vector store
- [Sentence Transformers](https://www.sbert.net/) - Embeddings
- [Mistral AI](https://mistral.ai/) - Modèle LLM

## 📧 Contact

Pour questions ou support, ouvrez une issue sur GitHub.

---

**Note**: Ce système est conçu pour l'aide à la compréhension des règles de golf.
En compétition officielle, consultez toujours un arbitre qualifié.

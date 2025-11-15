"""
Tests d'intégration pour le système RAG Golf.
"""

import pytest
from pathlib import Path


def test_project_structure():
    """Vérifie que la structure du projet est correcte"""
    required_dirs = [
        "src/ingestion",
        "src/embeddings",
        "src/retrieval",
        "src/generation",
        "src/evaluation",
        "src/api",
        "src/ui",
        "src/utils",
        "data/raw",
        "data/test",
        "models",
        "config",
        "scripts",
        "docker"
    ]

    for dir_path in required_dirs:
        assert Path(dir_path).exists(), f"Répertoire manquant: {dir_path}"


def test_required_files():
    """Vérifie que les fichiers requis existent"""
    required_files = [
        "requirements.txt",
        "README.md",
        "config/config.yaml",
        ".env.example",
        "src/api/main.py",
        "src/ui/streamlit_app.py",
        "scripts/download_models.sh",
        "scripts/ingest_data.py",
        "docker/Dockerfile",
        "docker/docker-compose.yml"
    ]

    for file_path in required_files:
        assert Path(file_path).exists(), f"Fichier manquant: {file_path}"


def test_config_loading():
    """Teste le chargement de la configuration"""
    from src.utils.config import Config

    # Charger config par défaut
    config = Config.default()

    assert config is not None
    assert hasattr(config, 'models')
    assert hasattr(config, 'vector_store')
    assert hasattr(config, 'retrieval')


def test_imports():
    """Teste que tous les modules peuvent être importés"""
    try:
        from src.ingestion import PDFLoader, RuleAwareChunker, MetadataExtractor
        from src.embeddings import LocalEmbeddings, VectorStore
        from src.retrieval import HybridRetriever
        from src.generation import LocalLLM, PromptTemplates
        from src.evaluation import RAGMetrics
        from src.utils import config, logger, helpers

        assert True  # Tous les imports réussis

    except ImportError as e:
        pytest.fail(f"Erreur d'import: {e}")


# Note: Ces tests nécessitent que les modèles soient téléchargés
# Ils sont marqués comme "skip" par défaut

@pytest.mark.skip(reason="Nécessite modèles téléchargés")
def test_embeddings_model():
    """Teste le modèle d'embeddings"""
    from src.embeddings.local_embeddings import LocalEmbeddings

    embeddings = LocalEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )

    # Test embedding simple
    text = "Règle 14.3"
    embedding = embeddings.embed_query(text)

    assert len(embedding) == 768  # Dimension du modèle


@pytest.mark.skip(reason="Nécessite modèles téléchargés")
def test_vector_store():
    """Teste le vector store"""
    from src.embeddings.vector_store import VectorStore

    vector_store = VectorStore(
        collection_name="test_collection",
        persist_directory="data/test/vectors"
    )

    assert vector_store is not None
    # Nettoyer
    vector_store.delete_collection()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

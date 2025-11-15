#!/usr/bin/env python3
"""
Script d'ingestion des PDFs de règles de golf.
Charge, découpe et vectorise les documents.
"""

import sys
from pathlib import Path
import logging

# Ajouter le répertoire parent au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.pipeline import IngestionPipeline
from src.embeddings.local_embeddings import LocalEmbeddings
from src.embeddings.vector_store import VectorStore
from src.utils.config import get_config
from src.utils.logger import setup_logger

# Configuration du logging
logger = setup_logger("ingest", level="INFO")


def main():
    """Pipeline principal d'ingestion"""
    logger.info("🏌️ INGESTION DES RÈGLES DE GOLF")
    logger.info("=" * 60)

    # Charger configuration
    config = get_config()

    # 1. Initialiser le pipeline d'ingestion
    logger.info("📋 Initialisation du pipeline...")
    pipeline = IngestionPipeline(
        chunk_size=config.retrieval.top_k * 100,  # Environ 500
        chunk_overlap=50,
        chunking_strategy="hybrid"
    )

    # 2. Trouver les PDFs
    pdf_directory = Path("data/raw")

    if not pdf_directory.exists():
        logger.error(f"❌ Répertoire {pdf_directory} introuvable")
        logger.info("Créez le répertoire et placez-y vos PDFs:")
        logger.info("  mkdir -p data/raw")
        logger.info("  # Puis copiez vos PDFs de règles de golf")
        return

    pdf_files = list(pdf_directory.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"⚠️ Aucun PDF trouvé dans {pdf_directory}")
        logger.info("Exemple de fichiers attendus:")
        logger.info("  - regles_officielles_fr_2023.pdf")
        logger.info("  - official_rules_en_2023.pdf")
        logger.info("  - decisions_fr_2023.pdf")
        return

    logger.info(f"📁 {len(pdf_files)} PDFs trouvés:")
    for pdf in pdf_files:
        logger.info(f"   - {pdf.name}")

    # 3. Ingérer les PDFs
    logger.info("\n📖 Ingestion des documents...")
    chunks = pipeline.ingest_pdfs([str(f) for f in pdf_files], show_progress=True)

    if not chunks:
        logger.error("❌ Aucun chunk créé")
        return

    # 4. Afficher statistiques
    pipeline.print_statistics(chunks)

    # 5. Générer les embeddings
    logger.info("🔢 Génération des embeddings...")
    embeddings_model = LocalEmbeddings(
        model_name=config.models.embeddings_model,
        device=config.models.embeddings_device
    )

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embeddings_model.embed_documents(
        texts,
        batch_size=config.models.embeddings_batch_size,
        show_progress=True,
        convert_to_numpy=True
    )

    logger.info(f"✅ {len(embeddings)} embeddings générés")

    # 6. Stocker dans ChromaDB
    logger.info("💾 Stockage dans le vector store...")
    vector_store = VectorStore(
        collection_name=config.vector_store.collection_name,
        persist_directory=config.vector_store.persist_directory
    )

    # Préparer les données
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [chunk["id"] for chunk in chunks]

    # Ajouter au vector store
    vector_store.add_documents(
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        ids=ids
    )

    logger.info("✅ Ingestion terminée!")
    logger.info("=" * 60)

    # Statistiques finales
    stats = vector_store.get_statistics()
    logger.info("\n📊 STATISTIQUES FINALES")
    logger.info(f"Total documents: {stats['total_documents']}")
    logger.info(f"Langues: {stats['languages']}")

    logger.info("\n🚀 Prochaines étapes:")
    logger.info("   Démarrer l'API: uvicorn src.api.main:app --reload")
    logger.info("   Ou l'interface: streamlit run src/ui/streamlit_app.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n⚠️ Interruption par l'utilisateur")
    except Exception as e:
        logger.error(f"❌ Erreur fatale: {e}", exc_info=True)
        sys.exit(1)

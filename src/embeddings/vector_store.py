"""
Module pour le stockage vectoriel avec ChromaDB.
Vector store 100% local, gratuit et persistant.
"""

from typing import List, Dict, Optional, Union
import logging
from pathlib import Path
import uuid

try:
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils import embedding_functions
except ImportError:
    raise ImportError(
        "chromadb requis. Installez avec:\n"
        "  pip install chromadb"
    )

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Gestionnaire de vector store avec ChromaDB.

    ChromaDB avantages:
    - 100% local (pas de cloud)
    - Gratuit et open-source
    - Persistance automatique
    - Support métadonnées riches
    - Filtrage puissant
    - Pas de limite de taille
    """

    def __init__(
        self,
        collection_name: str = "golf_rules",
        persist_directory: str = "data/vectors",
        embedding_function: callable = None,
        distance_metric: str = "cosine"
    ):
        """
        Initialise le vector store ChromaDB.

        Args:
            collection_name: Nom de la collection
            persist_directory: Répertoire de persistance
            embedding_function: Fonction d'embedding (optionnel si embeddings fournis)
            distance_metric: "cosine", "l2", "ip" (inner product)
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Créer le répertoire si nécessaire
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        # Initialiser ChromaDB
        logger.info(f"🗄️ Initialisation de ChromaDB")
        logger.info(f"   Collection: {collection_name}")
        logger.info(f"   Persist: {persist_directory}")

        # Configuration ChromaDB
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_directory,
            anonymized_telemetry=False
        ))

        # Mapper distance metric
        metadata_hnsw = {"hnsw:space": distance_metric}

        # Créer ou récupérer la collection
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata=metadata_hnsw,
                embedding_function=embedding_function
            )
            logger.info(f"✅ Collection '{collection_name}' prête")
            logger.info(f"   Documents: {self.collection.count()}")
        except Exception as e:
            logger.error(f"❌ Erreur lors de la création de la collection: {e}")
            raise

    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict],
        ids: Optional[List[str]] = None
    ):
        """
        Ajoute des documents au vector store.

        Args:
            documents: Liste de textes
            embeddings: Liste d'embeddings
            metadatas: Liste de métadonnées
            ids: Liste d'IDs (générés auto si None)
        """
        if not documents:
            logger.warning("Aucun document à ajouter")
            return

        # Générer IDs si non fournis
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(documents))]

        # Nettoyer les métadonnées (ChromaDB n'accepte que certains types)
        metadatas = [self._clean_metadata(m) for m in metadatas]

        logger.info(f"💾 Ajout de {len(documents)} documents...")

        try:
            # Ajouter en batch
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )

            # Persister
            self.client.persist()

            logger.info(f"✅ {len(documents)} documents ajoutés")
            logger.info(f"   Total dans collection: {self.collection.count()}")

        except Exception as e:
            logger.error(f"❌ Erreur lors de l'ajout: {e}")
            raise

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Recherche par similarité vectorielle.

        Args:
            query_embedding: Embedding de la requête
            k: Nombre de résultats
            filter: Filtres sur métadonnées

        Returns:
            Liste de résultats avec documents, métadonnées et scores
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=filter,
                include=["documents", "metadatas", "distances"]
            )

            # Formater les résultats
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "id": results['ids'][0][i],
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "score": 1 - results['distances'][0][i]  # Convertir distance en similarité
                })

            return formatted_results

        except Exception as e:
            logger.error(f"❌ Erreur lors de la recherche: {e}")
            return []

    def similarity_search_by_text(
        self,
        query_texts: List[str],
        k: int = 5,
        filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Recherche par texte (nécessite embedding_function).

        Args:
            query_texts: Textes de requête
            k: Nombre de résultats
            filter: Filtres sur métadonnées

        Returns:
            Liste de résultats
        """
        try:
            results = self.collection.query(
                query_texts=query_texts,
                n_results=k,
                where=filter,
                include=["documents", "metadatas", "distances"]
            )

            # Formater les résultats
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "id": results['ids'][0][i],
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "score": 1 - results['distances'][0][i]
                })

            return formatted_results

        except Exception as e:
            logger.error(f"❌ Erreur lors de la recherche: {e}")
            return []

    def get_by_ids(self, ids: List[str]) -> List[Dict]:
        """
        Récupère des documents par leurs IDs.

        Args:
            ids: Liste d'IDs

        Returns:
            Liste de documents
        """
        try:
            results = self.collection.get(
                ids=ids,
                include=["documents", "metadatas"]
            )

            formatted_results = []
            for i in range(len(results['ids'])):
                formatted_results.append({
                    "id": results['ids'][i],
                    "document": results['documents'][i],
                    "metadata": results['metadatas'][i]
                })

            return formatted_results

        except Exception as e:
            logger.error(f"❌ Erreur lors de la récupération: {e}")
            return []

    def delete_by_ids(self, ids: List[str]):
        """
        Supprime des documents par leurs IDs.

        Args:
            ids: Liste d'IDs à supprimer
        """
        try:
            self.collection.delete(ids=ids)
            self.client.persist()
            logger.info(f"🗑️ {len(ids)} documents supprimés")
        except Exception as e:
            logger.error(f"❌ Erreur lors de la suppression: {e}")

    def delete_collection(self):
        """Supprime la collection entière."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"🗑️ Collection '{self.collection_name}' supprimée")
        except Exception as e:
            logger.error(f"❌ Erreur lors de la suppression: {e}")

    def count(self) -> int:
        """Retourne le nombre de documents dans la collection."""
        return self.collection.count()

    def get_statistics(self) -> Dict:
        """
        Retourne des statistiques sur la collection.

        Returns:
            Dictionnaire de statistiques
        """
        total_docs = self.count()

        if total_docs == 0:
            return {
                "total_documents": 0,
                "languages": {},
                "rule_categories": {},
                "difficulty_levels": {}
            }

        # Récupérer tous les documents (par petits batches si trop grand)
        all_metadatas = []
        batch_size = 1000

        for offset in range(0, total_docs, batch_size):
            limit = min(batch_size, total_docs - offset)
            results = self.collection.get(
                limit=limit,
                offset=offset,
                include=["metadatas"]
            )
            all_metadatas.extend(results['metadatas'])

        # Calculer statistiques
        languages = {}
        categories = {}
        difficulties = {}

        for metadata in all_metadatas:
            # Langues
            lang = metadata.get('language', 'unknown')
            languages[lang] = languages.get(lang, 0) + 1

            # Catégories
            cat = metadata.get('rule_category', 'unknown')
            categories[cat] = categories.get(cat, 0) + 1

            # Difficultés
            diff = metadata.get('difficulty_level', 'unknown')
            difficulties[diff] = difficulties.get(diff, 0) + 1

        return {
            "total_documents": total_docs,
            "languages": languages,
            "rule_categories": categories,
            "difficulty_levels": difficulties
        }

    def _clean_metadata(self, metadata: Dict) -> Dict:
        """
        Nettoie les métadonnées pour ChromaDB.

        ChromaDB accepte uniquement: str, int, float, bool
        Convertit les listes en strings.
        """
        cleaned = {}

        for key, value in metadata.items():
            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            elif isinstance(value, list):
                # Convertir liste en string
                cleaned[key] = ", ".join(str(v) for v in value)
            else:
                # Convertir en string
                cleaned[key] = str(value)

        return cleaned

    def persist(self):
        """Force la persistance sur disque."""
        self.client.persist()
        logger.info("💾 Collection persistée sur disque")

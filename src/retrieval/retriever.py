"""
Module pour le retrieval hybride combinant recherche vectorielle et BM25.
"""

from typing import List, Dict, Optional
import logging
import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Retriever hybride combinant:
    - Recherche vectorielle (similarité sémantique)
    - BM25 (correspondance mots-clés)
    - Fusion des scores (RRF ou weighted)

    Améliore la précision en combinant les forces de chaque approche.
    """

    def __init__(
        self,
        vector_store,
        embeddings_model,
        use_bm25: bool = True,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        """
        Initialise le retriever hybride.

        Args:
            vector_store: Instance de VectorStore
            embeddings_model: Modèle d'embeddings
            use_bm25: Activer BM25
            vector_weight: Poids de la recherche vectorielle (0-1)
            bm25_weight: Poids de BM25 (0-1)
        """
        self.vector_store = vector_store
        self.embeddings_model = embeddings_model
        self.use_bm25 = use_bm25
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        # Index BM25 (sera construit à la demande)
        self.bm25_index = None
        self.bm25_docs = []
        self.bm25_metadata = []

        if use_bm25 and BM25Okapi is None:
            logger.warning("rank-bm25 non disponible. BM25 désactivé.")
            self.use_bm25 = False

        logger.info("🔍 HybridRetriever initialisé")
        logger.info(f"   Vector weight: {vector_weight}")
        logger.info(f"   BM25 weight: {bm25_weight}")
        logger.info(f"   BM25 enabled: {self.use_bm25}")

    def build_bm25_index(self, documents: List[str], metadatas: List[Dict]):
        """
        Construit l'index BM25.

        Args:
            documents: Liste de documents
            metadatas: Métadonnées correspondantes
        """
        if not self.use_bm25:
            return

        logger.info(f"🔨 Construction de l'index BM25 ({len(documents)} docs)...")

        # Tokenization simple
        tokenized_docs = [doc.lower().split() for doc in documents]

        # Construire index
        self.bm25_index = BM25Okapi(tokenized_docs)
        self.bm25_docs = documents
        self.bm25_metadata = metadatas

        logger.info("✅ Index BM25 construit")

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict] = None,
        rerank: bool = False
    ) -> List[Dict]:
        """
        Récupère les documents les plus pertinents.

        Args:
            query: Requête textuelle
            k: Nombre de résultats
            filter: Filtres sur métadonnées
            rerank: Appliquer re-ranking

        Returns:
            Liste de résultats triés par pertinence
        """
        # 1. Recherche vectorielle
        query_embedding = self.embeddings_model.embed_query(query)

        vector_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            k=k * 2 if self.use_bm25 else k,  # Récupérer plus si fusion
            filter=filter
        )

        # Si BM25 désactivé, retourner résultats vectoriels
        if not self.use_bm25 or self.bm25_index is None:
            return vector_results[:k]

        # 2. Recherche BM25
        bm25_results = self._bm25_search(query, k=k * 2, filter=filter)

        # 3. Fusion des scores
        fused_results = self._fuse_results(
            vector_results,
            bm25_results,
            k=k
        )

        return fused_results

    def _bm25_search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Recherche BM25.

        Args:
            query: Requête
            k: Nombre de résultats
            filter: Filtres (appliqués après scoring)

        Returns:
            Liste de résultats BM25
        """
        if self.bm25_index is None:
            return []

        # Tokenizer la requête
        tokenized_query = query.lower().split()

        # Scorer tous les documents
        scores = self.bm25_index.get_scores(tokenized_query)

        # Trier par score décroissant
        top_indices = np.argsort(scores)[::-1]

        # Créer résultats
        results = []
        for idx in top_indices:
            if len(results) >= k:
                break

            # Vérifier filtres
            if filter and not self._match_filter(self.bm25_metadata[idx], filter):
                continue

            results.append({
                "document": self.bm25_docs[idx],
                "metadata": self.bm25_metadata[idx],
                "score": float(scores[idx]),
                "source": "bm25"
            })

        return results

    def _fuse_results(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
        k: int = 5
    ) -> List[Dict]:
        """
        Fusionne les résultats vectoriels et BM25.

        Utilise Reciprocal Rank Fusion (RRF) pour combiner les scores.

        Args:
            vector_results: Résultats de la recherche vectorielle
            bm25_results: Résultats BM25
            k: Nombre final de résultats

        Returns:
            Résultats fusionnés et triés
        """
        # RRF constant
        rrf_k = 60

        # Créer dictionnaire document -> score fusionné
        doc_scores = {}

        # Ajouter scores vectoriels
        for rank, result in enumerate(vector_results):
            doc_text = result["document"]
            rrf_score = 1.0 / (rrf_k + rank + 1)
            weighted_score = rrf_score * self.vector_weight

            if doc_text not in doc_scores:
                doc_scores[doc_text] = {
                    "score": 0.0,
                    "result": result
                }
            doc_scores[doc_text]["score"] += weighted_score

        # Ajouter scores BM25
        for rank, result in enumerate(bm25_results):
            doc_text = result["document"]
            rrf_score = 1.0 / (rrf_k + rank + 1)
            weighted_score = rrf_score * self.bm25_weight

            if doc_text not in doc_scores:
                doc_scores[doc_text] = {
                    "score": 0.0,
                    "result": result
                }
            doc_scores[doc_text]["score"] += weighted_score

        # Trier par score fusionné
        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )

        # Créer résultats finaux
        fused_results = []
        for doc_text, doc_info in sorted_docs[:k]:
            result = doc_info["result"].copy()
            result["score"] = doc_info["score"]
            result["source"] = "hybrid"
            fused_results.append(result)

        return fused_results

    def _match_filter(self, metadata: Dict, filter: Dict) -> bool:
        """
        Vérifie si les métadonnées matchent le filtre.

        Args:
            metadata: Métadonnées du document
            filter: Filtre à appliquer

        Returns:
            True si match
        """
        for key, value in filter.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True

    def retrieve_by_rule_number(self, rule_number: str) -> List[Dict]:
        """
        Récupère les documents pour un numéro de règle spécifique.

        Args:
            rule_number: Numéro de règle (ex: "14.3")

        Returns:
            Documents correspondants
        """
        filter = {"rule_number": rule_number}

        # Recherche simple avec filtre
        # Utiliser un embedding neutre
        dummy_embedding = self.embeddings_model.embed_query("golf rule")

        results = self.vector_store.similarity_search(
            query_embedding=dummy_embedding,
            k=10,
            filter=filter
        )

        return results

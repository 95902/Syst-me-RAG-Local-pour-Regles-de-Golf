"""
Module pour le re-ranking des résultats de recherche.
Utilise des modèles cross-encoder locaux pour améliorer la précision.
"""

from typing import List, Dict
import logging

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None

logger = logging.getLogger(__name__)


class LocalReranker:
    """
    Re-ranker local utilisant un modèle cross-encoder.

    Les cross-encoders sont plus précis que les bi-encoders (embeddings)
    car ils évaluent query + document ensemble.

    Amélioration typique: +10-15% de précision
    Coût: Plus lent que similarité cosine
    """

    # Modèles recommandés
    AVAILABLE_MODELS = {
        "BAAI/bge-reranker-v2-m3": "Multilingue, haute qualité",
        "BAAI/bge-reranker-base": "Anglais, plus rapide",
        "cross-encoder/ms-marco-MiniLM-L-6-v2": "Léger, anglais",
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        cache_folder: str = None
    ):
        """
        Initialise le reranker.

        Args:
            model_name: Nom du modèle cross-encoder
            device: "auto", "cpu", "cuda"
            cache_folder: Dossier de cache
        """
        if CrossEncoder is None:
            logger.warning(
                "sentence-transformers non disponible. "
                "Reranker désactivé."
            )
            self.model = None
            return

        # Détection device
        if device == "auto":
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.model_name = model_name

        # Cache folder
        if cache_folder is None:
            cache_folder = "models/reranker"

        # Charger le modèle
        logger.info(f"📥 Chargement du reranker: {model_name}")
        try:
            self.model = CrossEncoder(
                model_name,
                device=device,
                max_length=512
            )
            logger.info(f"✅ Reranker chargé sur {device}")
        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement: {e}")
            self.model = None

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Re-classe les documents par pertinence.

        Args:
            query: Requête de l'utilisateur
            documents: Liste de documents à re-classer
            top_k: Nombre de résultats à retourner

        Returns:
            Documents re-classés par pertinence
        """
        if self.model is None:
            logger.warning("Reranker non disponible, retour documents originaux")
            return documents[:top_k]

        if not documents:
            return []

        # Préparer paires (query, document)
        pairs = []
        for doc in documents:
            doc_text = doc.get("document", "")
            pairs.append([query, doc_text])

        logger.debug(f"🔄 Re-ranking {len(pairs)} documents...")

        # Scorer toutes les paires
        try:
            scores = self.model.predict(pairs)

            # Ajouter scores aux documents
            for i, doc in enumerate(documents):
                doc["rerank_score"] = float(scores[i])
                # Conserver score original
                if "score" in doc:
                    doc["original_score"] = doc["score"]
                doc["score"] = float(scores[i])

            # Trier par score décroissant
            reranked = sorted(
                documents,
                key=lambda x: x["rerank_score"],
                reverse=True
            )

            logger.debug(f"✅ Re-ranking terminé")

            return reranked[:top_k]

        except Exception as e:
            logger.error(f"❌ Erreur lors du re-ranking: {e}")
            return documents[:top_k]

    def score_pairs(
        self,
        query: str,
        documents: List[str]
    ) -> List[float]:
        """
        Score les paires query-document.

        Args:
            query: Requête
            documents: Liste de documents

        Returns:
            Liste de scores
        """
        if self.model is None:
            return [0.0] * len(documents)

        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)

        return scores.tolist()

    def is_available(self) -> bool:
        """Vérifie si le reranker est disponible."""
        return self.model is not None

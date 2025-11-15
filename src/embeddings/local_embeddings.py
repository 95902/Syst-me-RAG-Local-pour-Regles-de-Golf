"""
Module pour les embeddings locaux avec sentence-transformers.
Support des modèles multilingues pour français et anglais.
"""

from typing import List, Union
import logging
from pathlib import Path

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    import torch
except ImportError:
    raise ImportError(
        "sentence-transformers requis. Installez avec:\n"
        "  pip install sentence-transformers torch"
    )

logger = logging.getLogger(__name__)


class LocalEmbeddings:
    """
    Générateur d'embeddings local avec sentence-transformers.

    Modèles recommandés:
    - intfloat/multilingual-e5-large (1024 dim, multilingue)
    - sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (768 dim)
    - BAAI/bge-m3 (1024 dim, 100+ langues)
    """

    # Modèles disponibles avec leurs dimensions
    AVAILABLE_MODELS = {
        "intfloat/multilingual-e5-large": 1024,
        "intfloat/multilingual-e5-base": 768,
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
        "BAAI/bge-m3": 1024,
        "BAAI/bge-base-en-v1.5": 768,
    }

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        device: str = "auto",
        cache_folder: str = None,
        normalize_embeddings: bool = True
    ):
        """
        Initialise le modèle d'embeddings local.

        Args:
            model_name: Nom du modèle HuggingFace ou chemin local
            device: "auto", "cpu", "cuda", "mps" (Apple Silicon)
            cache_folder: Dossier de cache (défaut: models/embeddings/)
            normalize_embeddings: Normaliser les vecteurs (recommandé)
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings

        # Détection automatique du device
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
                logger.info("🚀 GPU CUDA détecté")
            elif torch.backends.mps.is_available():
                device = "mps"
                logger.info("🚀 GPU Apple Silicon (MPS) détecté")
            else:
                device = "cpu"
                logger.info("💻 Utilisation du CPU")

        self.device = device

        # Cache folder
        if cache_folder is None:
            cache_folder = "models/embeddings"
        Path(cache_folder).mkdir(parents=True, exist_ok=True)

        # Charger le modèle
        logger.info(f"📥 Chargement du modèle: {model_name}")
        try:
            self.model = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=cache_folder
            )
            logger.info(f"✅ Modèle chargé sur {device}")

            # Récupérer la dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"📐 Dimension des embeddings: {self.embedding_dim}")

        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement du modèle: {e}")
            raise

    def embed_documents(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
        convert_to_numpy: bool = True
    ) -> Union[List[List[float]], np.ndarray]:
        """
        Génère les embeddings pour une liste de documents.

        Args:
            texts: Liste de textes à embedder
            batch_size: Taille des batchs
            show_progress: Afficher la barre de progression
            convert_to_numpy: Retourner numpy array

        Returns:
            Embeddings (liste de listes ou numpy array)
        """
        if not texts:
            return [] if not convert_to_numpy else np.array([])

        # Préfixe pour modèles e5 (améliore les performances)
        if "e5" in self.model_name.lower():
            texts = [f"passage: {text}" for text in texts]

        logger.info(f"🔢 Génération de {len(texts)} embeddings...")

        # Générer embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=convert_to_numpy,
            normalize_embeddings=self.normalize_embeddings
        )

        logger.info(f"✅ Embeddings générés: shape {embeddings.shape if convert_to_numpy else (len(embeddings), len(embeddings[0]))}")

        return embeddings

    def embed_query(
        self,
        query: str,
        convert_to_numpy: bool = False
    ) -> Union[List[float], np.ndarray]:
        """
        Génère l'embedding pour une requête.

        Args:
            query: Texte de la requête
            convert_to_numpy: Retourner numpy array

        Returns:
            Embedding de la requête
        """
        # Préfixe pour modèles e5
        if "e5" in self.model_name.lower():
            query = f"query: {query}"

        embedding = self.model.encode(
            query,
            convert_to_numpy=convert_to_numpy,
            normalize_embeddings=self.normalize_embeddings
        )

        return embedding

    def similarity(
        self,
        embedding1: Union[List[float], np.ndarray],
        embedding2: Union[List[float], np.ndarray]
    ) -> float:
        """
        Calcule la similarité cosine entre deux embeddings.

        Args:
            embedding1: Premier embedding
            embedding2: Second embedding

        Returns:
            Score de similarité (0-1)
        """
        # Convertir en numpy si nécessaire
        if not isinstance(embedding1, np.ndarray):
            embedding1 = np.array(embedding1)
        if not isinstance(embedding2, np.ndarray):
            embedding2 = np.array(embedding2)

        # Normaliser si pas déjà normalisé
        if not self.normalize_embeddings:
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)

        # Cosine similarity
        similarity = np.dot(embedding1, embedding2)

        return float(similarity)

    def batch_similarity(
        self,
        query_embedding: Union[List[float], np.ndarray],
        document_embeddings: Union[List[List[float]], np.ndarray]
    ) -> List[float]:
        """
        Calcule la similarité entre une requête et plusieurs documents.

        Args:
            query_embedding: Embedding de la requête
            document_embeddings: Embeddings des documents

        Returns:
            Liste de scores de similarité
        """
        # Convertir en numpy
        if not isinstance(query_embedding, np.ndarray):
            query_embedding = np.array(query_embedding)
        if not isinstance(document_embeddings, np.ndarray):
            document_embeddings = np.array(document_embeddings)

        # Normaliser si nécessaire
        if not self.normalize_embeddings:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            document_embeddings = document_embeddings / np.linalg.norm(
                document_embeddings, axis=1, keepdims=True
            )

        # Calcul vectorisé
        similarities = np.dot(document_embeddings, query_embedding)

        return similarities.tolist()

    def get_model_info(self) -> dict:
        """
        Retourne les informations sur le modèle.

        Returns:
            Dictionnaire d'informations
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dimension": self.embedding_dim,
            "normalize_embeddings": self.normalize_embeddings,
            "max_seq_length": self.model.max_seq_length,
        }

    def benchmark(self, text_lengths: List[int] = None) -> dict:
        """
        Benchmark des performances du modèle.

        Args:
            text_lengths: Longueurs de texte à tester

        Returns:
            Résultats de benchmark
        """
        import time

        if text_lengths is None:
            text_lengths = [100, 500, 1000]

        results = {}

        for length in text_lengths:
            # Texte de test
            test_text = "test " * (length // 5)

            # Mesurer le temps
            start = time.time()
            _ = self.embed_query(test_text)
            elapsed = time.time() - start

            results[f"{length}_chars"] = {
                "time": round(elapsed, 4),
                "chars_per_sec": round(length / elapsed, 2)
            }

        # Test batch
        batch_texts = ["test text"] * 100
        start = time.time()
        _ = self.embed_documents(batch_texts, batch_size=32)
        elapsed = time.time() - start

        results["batch_100"] = {
            "time": round(elapsed, 4),
            "docs_per_sec": round(100 / elapsed, 2)
        }

        return results

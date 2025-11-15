"""
Module de gestion de la configuration.
"""

from pathlib import Path
from typing import Any, Dict
import yaml
import os
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration des modèles"""
    llm_path: str
    llm_context_size: int = 4096
    llm_n_threads: int = 8
    llm_n_gpu_layers: int = 0
    llm_temperature: float = 0.2

    embeddings_model: str = "intfloat/multilingual-e5-large"
    embeddings_device: str = "cpu"
    embeddings_batch_size: int = 32

    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"


@dataclass
class VectorStoreConfig:
    """Configuration du vector store"""
    persist_directory: str = "data/vectors"
    collection_name: str = "golf_rules"
    distance_metric: str = "cosine"


@dataclass
class RetrievalConfig:
    """Configuration du retrieval"""
    hybrid_enabled: bool = True
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 5
    rerank_top_k: int = 10


@dataclass
class Config:
    """Configuration globale"""
    models: ModelConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig

    @classmethod
    def from_yaml(cls, config_path: str = "config/config.yaml"):
        """Charge la configuration depuis un fichier YAML"""
        if not Path(config_path).exists():
            # Retourner config par défaut
            return cls.default()

        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return cls(
            models=ModelConfig(**data.get('models', {})),
            vector_store=VectorStoreConfig(**data.get('vector_store', {})),
            retrieval=RetrievalConfig(**data.get('retrieval', {}))
        )

    @classmethod
    def default(cls):
        """Configuration par défaut"""
        return cls(
            models=ModelConfig(
                llm_path="models/llm/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
            ),
            vector_store=VectorStoreConfig(),
            retrieval=RetrievalConfig()
        )

    def save(self, config_path: str = "config/config.yaml"):
        """Sauvegarde la configuration"""
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        data = {
            'models': self.models.__dict__,
            'vector_store': self.vector_store.__dict__,
            'retrieval': self.retrieval.__dict__
        }

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False)


# Instance globale
_config = None

def get_config() -> Config:
    """Récupère la configuration globale"""
    global _config
    if _config is None:
        _config = Config.from_yaml()
    return _config

"""
Modèles Pydantic pour l'API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict


class QueryRequest(BaseModel):
    """Requête de question"""
    question: str = Field(..., description="Question sur les règles de golf")
    language: str = Field("fr", description="Langue de la réponse (fr ou en)")
    difficulty_level: str = Field("all", description="Niveau: beginner, intermediate, advanced, all")
    include_sources: bool = Field(True, description="Inclure les sources")
    max_results: int = Field(3, ge=1, le=10, description="Nombre de sources")
    template: str = Field("default", description="Template de prompt à utiliser")


class Source(BaseModel):
    """Source d'information"""
    rule_number: Optional[str]
    page: Optional[int]
    excerpt: str
    score: float


class QueryResponse(BaseModel):
    """Réponse à une question"""
    answer: str
    sources: List[Source] = []
    confidence: float
    processing_time: float
    cited_rules: List[str] = []


class HealthResponse(BaseModel):
    """Réponse health check"""
    status: str
    llm_loaded: bool
    vector_store_loaded: bool
    embeddings_loaded: bool
    document_count: int


class RuleRequest(BaseModel):
    """Requête pour une règle spécifique"""
    rule_number: str
    language: str = "fr"


class StatsResponse(BaseModel):
    """Statistiques du système"""
    total_documents: int
    total_rules: int
    languages: Dict[str, int]
    categories: Dict[str, int]

"""
Application FastAPI pour le système RAG Golf.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
import logging

from .models import (
    QueryRequest, QueryResponse, HealthResponse,
    RuleRequest, StatsResponse, Source
)

logger = logging.getLogger(__name__)

# Créer l'application
app = FastAPI(
    title="Golf Rules RAG API",
    description="API locale pour questions sur les règles de golf",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales pour les composants
vector_store = None
embeddings_model = None
llm = None
retriever = None


@app.on_event("startup")
async def startup_event():
    """Initialise les composants au démarrage"""
    global vector_store, embeddings_model, llm, retriever

    logger.info("🚀 Démarrage de l'API Golf RAG...")

    try:
        # Charger les composants
        from src.embeddings.local_embeddings import LocalEmbeddings
        from src.embeddings.vector_store import VectorStore
        from src.generation.local_llm import LocalLLM
        from src.retrieval.retriever import HybridRetriever
        from src.utils.config import get_config

        config = get_config()

        # Embeddings
        logger.info("📥 Chargement embeddings...")
        embeddings_model = LocalEmbeddings(
            model_name=config.models.embeddings_model,
            device=config.models.embeddings_device
        )

        # Vector store
        logger.info("🗄️ Chargement vector store...")
        vector_store = VectorStore(
            collection_name=config.vector_store.collection_name,
            persist_directory=config.vector_store.persist_directory
        )

        # LLM
        logger.info("🤖 Chargement LLM...")
        llm = LocalLLM(
            model_path=config.models.llm_path,
            n_ctx=config.models.llm_context_size,
            n_threads=config.models.llm_n_threads,
            n_gpu_layers=config.models.llm_n_gpu_layers,
            temperature=config.models.llm_temperature
        )

        # Retriever
        logger.info("🔍 Initialisation retriever...")
        retriever = HybridRetriever(
            vector_store=vector_store,
            embeddings_model=embeddings_model,
            vector_weight=config.retrieval.vector_weight,
            bm25_weight=config.retrieval.bm25_weight
        )

        logger.info("✅ API prête!")

    except Exception as e:
        logger.error(f"❌ Erreur au démarrage: {e}")
        raise


@app.get("/", response_model=dict)
async def root():
    """Route racine"""
    return {
        "message": "Golf Rules RAG API",
        "version": "1.0.0",
        "endpoints": ["/query", "/health", "/stats", "/rules/{rule_number}"]
    }


@app.post("/query", response_model=QueryResponse)
async def query_rules(request: QueryRequest):
    """
    Endpoint principal pour poser des questions.
    """
    if not all([vector_store, embeddings_model, llm, retriever]):
        raise HTTPException(status_code=503, detail="Service non initialisé")

    start_time = time.time()

    try:
        from src.generation.prompt_templates import PromptTemplates

        # Retrieval
        results = retriever.retrieve(
            query=request.question,
            k=request.max_results
        )

        if not results:
            return QueryResponse(
                answer="Aucune règle trouvée pour cette question.",
                sources=[],
                confidence=0.0,
                processing_time=time.time() - start_time,
                cited_rules=[]
            )

        # Préparer contexte
        context_chunks = [r["document"] for r in results]

        # Sélectionner template
        template = PromptTemplates.get_template(
            template_name=request.template if request.template != "default" else "default"
        )

        # Générer réponse
        response = llm.generate_with_context(
            query=request.question,
            context_chunks=context_chunks,
            prompt_template=template,
            max_tokens=512
        )

        # Formater sources
        sources = []
        if request.include_sources:
            for i, result in enumerate(results):
                metadata = result.get("metadata", {})
                sources.append(Source(
                    rule_number=metadata.get("rule_number"),
                    page=metadata.get("page"),
                    excerpt=result["document"][:200] + "...",
                    score=result.get("score", 0.0)
                ))

        # Extraire règles citées
        import re
        cited_rules = re.findall(
            r'(?:Règle|Rule)\s+(\d+(?:\.\d+)?[a-z]?)',
            response["answer"],
            re.IGNORECASE
        )

        processing_time = time.time() - start_time

        return QueryResponse(
            answer=response["answer"],
            sources=sources,
            confidence=response.get("confidence", 0.5),
            processing_time=processing_time,
            cited_rules=list(set(cited_rules))
        )

    except Exception as e:
        logger.error(f"Erreur lors du traitement: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Vérifie l'état du système"""
    doc_count = 0
    if vector_store:
        try:
            doc_count = vector_store.count()
        except:
            pass

    return HealthResponse(
        status="healthy" if all([llm, vector_store, embeddings_model]) else "unhealthy",
        llm_loaded=llm is not None,
        vector_store_loaded=vector_store is not None,
        embeddings_loaded=embeddings_model is not None,
        document_count=doc_count
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Récupère les statistiques"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store non disponible")

    stats = vector_store.get_statistics()

    return StatsResponse(
        total_documents=stats.get("total_documents", 0),
        total_rules=len(stats.get("rule_numbers", [])) if "rule_numbers" in stats else 0,
        languages=stats.get("languages", {}),
        categories=stats.get("rule_categories", {})
    )


@app.get("/rules/{rule_number}")
async def get_rule(rule_number: str, language: str = "fr"):
    """Récupère une règle spécifique par numéro"""
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever non disponible")

    results = retriever.retrieve_by_rule_number(rule_number)

    if not results:
        raise HTTPException(status_code=404, detail=f"Règle {rule_number} non trouvée")

    # Filtrer par langue si spécifié
    if language:
        results = [r for r in results if r.get("metadata", {}).get("language") == language]

    return {
        "rule_number": rule_number,
        "language": language,
        "content": [
            {
                "text": r["document"],
                "metadata": r.get("metadata", {})
            }
            for r in results
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

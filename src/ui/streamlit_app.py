"""
Interface Streamlit pour le système RAG Golf.
"""

import streamlit as st
import sys
from pathlib import Path
import time

# Ajouter le répertoire parent au path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Configuration de la page
st.set_page_config(
    page_title="Golf Rules Assistant",
    page_icon="🏌️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Charger CSS custom
st.markdown("""
<style>
.stChatMessage {
    padding: 1rem;
    border-radius: 0.5rem;
}
.source-box {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_rag_system():
    """Charge le système RAG (avec cache)"""
    from src.embeddings.local_embeddings import LocalEmbeddings
    from src.embeddings.vector_store import VectorStore
    from src.generation.local_llm import LocalLLM
    from src.retrieval.retriever import HybridRetriever
    from src.utils.config import get_config

    config = get_config()

    # Embeddings
    embeddings = LocalEmbeddings(
        model_name=config.models.embeddings_model,
        device=config.models.embeddings_device
    )

    # Vector store
    vector_store = VectorStore(
        collection_name=config.vector_store.collection_name,
        persist_directory=config.vector_store.persist_directory
    )

    # LLM
    llm = LocalLLM(
        model_path=config.models.llm_path,
        n_ctx=config.models.llm_context_size,
        n_threads=config.models.llm_n_threads,
        n_gpu_layers=config.models.llm_n_gpu_layers
    )

    # Retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        embeddings_model=embeddings,
        vector_weight=config.retrieval.vector_weight
    )

    return retriever, llm, vector_store


def query_rag(question, retriever, llm, num_sources=3, template="default"):
    """Interroge le système RAG"""
    from src.generation.prompt_templates import PromptTemplates

    start_time = time.time()

    # Retrieval
    results = retriever.retrieve(query=question, k=num_sources)

    if not results:
        return {
            "answer": "Aucune règle trouvée pour cette question.",
            "sources": [],
            "time": time.time() - start_time,
            "confidence": 0.0
        }

    # Contexte
    context_chunks = [r["document"] for r in results]

    # Template
    prompt_template = PromptTemplates.get_template(template)

    # Génération
    response = llm.generate_with_context(
        query=question,
        context_chunks=context_chunks,
        prompt_template=prompt_template
    )

    # Formater sources
    sources = []
    for result in results:
        metadata = result.get("metadata", {})
        sources.append({
            "rule_number": metadata.get("rule_number", "N/A"),
            "page": metadata.get("page", "N/A"),
            "excerpt": result["document"][:200] + "...",
            "score": result.get("score", 0.0)
        })

    return {
        "answer": response["answer"],
        "sources": sources,
        "time": time.time() - start_time,
        "confidence": response.get("confidence", 0.5)
    }


# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")

    language = st.selectbox(
        "Langue",
        ["Français", "English"],
        index=0
    )

    difficulty = st.select_slider(
        "Niveau de détail",
        options=["Débutant", "Intermédiaire", "Expert"],
        value="Intermédiaire"
    )

    num_sources = st.slider(
        "Nombre de sources",
        min_value=1,
        max_value=5,
        value=3
    )

    template_map = {
        "Débutant": "beginner",
        "Intermédiaire": "default",
        "Expert": "expert"
    }
    template = template_map[difficulty]

    st.markdown("---")
    st.info("💡 **Système 100% local**\n\nAucune donnée n'est envoyée au cloud")

    # Statistiques
    st.markdown("---")
    st.subheader("📊 Statistiques")

    try:
        retriever, llm, vector_store = load_rag_system()
        stats = vector_store.get_statistics()

        st.metric("Documents", stats.get("total_documents", 0))

        if "languages" in stats:
            for lang, count in stats["languages"].items():
                st.caption(f"{lang}: {count} docs")

    except Exception as e:
        st.error(f"Erreur chargement: {e}")

# Main
st.title("🏌️ Assistant Règles de Golf")
st.markdown("*Posez vos questions sur les règles officielles du golf*")

# Initialiser le système
try:
    with st.spinner("Chargement du système RAG..."):
        retriever, llm, vector_store = load_rag_system()
    st.success("✅ Système prêt!")
except Exception as e:
    st.error(f"❌ Erreur lors du chargement: {e}")
    st.stop()

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Afficher sources si assistant
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 Sources"):
                for i, source in enumerate(message["sources"]):
                    st.markdown(f"""
                    <div class="source-box">
                    <strong>Règle {source['rule_number']}</strong><br>
                    Page {source['page']}<br>
                    <em>{source['excerpt']}</em>
                    </div>
                    """, unsafe_allow_html=True)

            st.caption(f"⏱️ {message['time']:.2f}s | 🎯 Confiance: {message['confidence']:.0%}")

# Input
if prompt := st.chat_input("Ex: Que faire si ma balle tombe dans l'eau ?"):
    # Message utilisateur
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Réponse assistant
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les règles..."):
            response = query_rag(
                question=prompt,
                retriever=retriever,
                llm=llm,
                num_sources=num_sources,
                template=template
            )

        st.markdown(response["answer"])

        with st.expander("📚 Sources"):
            for source in response["sources"]:
                st.markdown(f"""
                <div class="source-box">
                <strong>Règle {source['rule_number']}</strong><br>
                Page {source['page']}<br>
                <em>{source['excerpt']}</em>
                </div>
                """, unsafe_allow_html=True)

        st.caption(f"⏱️ {response['time']:.2f}s | 🎯 Confiance: {response['confidence']:.0%}")

    # Sauvegarder message assistant
    st.session_state.messages.append({
        "role": "assistant",
        "content": response["answer"],
        "sources": response["sources"],
        "time": response["time"],
        "confidence": response["confidence"]
    })

# Tabs pour fonctionnalités additionnelles
st.markdown("---")
tab1, tab2 = st.tabs(["📖 Explorer", "ℹ️ À propos"])

with tab1:
    st.subheader("Explorer les règles par numéro")

    rule_number = st.text_input("Numéro de règle (ex: 14.3)")

    if rule_number and st.button("Chercher"):
        with st.spinner("Recherche..."):
            results = retriever.retrieve_by_rule_number(rule_number)

            if results:
                for result in results:
                    st.markdown(f"### Règle {rule_number}")
                    st.write(result["document"])
                    st.markdown("---")
            else:
                st.warning(f"Règle {rule_number} non trouvée")

with tab2:
    st.markdown("""
    ## À propos

    **Golf Rules Assistant** est un système RAG (Retrieval-Augmented Generation) 100% local
    pour répondre aux questions sur les règles officielles du golf.

    ### Caractéristiques
    - 🔒 **100% local** - Aucune donnée n'est envoyée au cloud
    - 🤖 **LLM local** - Mistral-7B-Instruct
    - 🔍 **Recherche hybride** - Vectorielle + BM25
    - 🌐 **Multilingue** - Français et anglais
    - ⚡ **Rapide** - Optimisé pour CPU/GPU

    ### Technologies
    - LangChain
    - llama-cpp-python
    - sentence-transformers
    - ChromaDB
    - Streamlit

    ---
    Version 1.0.0
    """)

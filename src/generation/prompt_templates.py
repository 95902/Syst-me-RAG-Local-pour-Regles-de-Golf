"""
Templates de prompts pour la génération de réponses.
Optimisés pour les règles de golf avec différents niveaux.
"""

from typing import Dict


class PromptTemplates:
    """
    Collection de templates de prompts pour différents cas d'usage.
    """

    # Template principal pour le RAG
    GOLF_RAG_TEMPLATE = """Tu es un expert des règles officielles du golf.
Réponds précisément à la question en te basant UNIQUEMENT sur le contexte fourni.

CONTEXTE (Règles officielles) :
{context}

QUESTION : {question}

INSTRUCTIONS :
1. Cite le numéro de règle exact (ex: Règle 14.3)
2. Explique clairement la règle applicable
3. Si applicable, mentionne les pénalités
4. Si le contexte ne contient pas la réponse, dis "Je ne trouve pas cette information dans les règles fournies"
5. Ne jamais inventer ou supposer une règle
6. Sois précis et concis

RÉPONSE :"""

    # Template pour débutants
    BEGINNER_TEMPLATE = """Tu es un coach de golf patient qui explique les règles simplement.

RÈGLES OFFICIELLES :
{context}

QUESTION DU DÉBUTANT : {question}

INSTRUCTIONS :
1. Explique la règle avec des mots simples
2. Donne un exemple concret de situation
3. Mentionne ce qu'il faut faire en pratique
4. Si il y a une pénalité, explique-la clairement
5. Reste encourageant et pédagogique

EXPLICATION :"""

    # Template pour experts
    EXPERT_TEMPLATE = """Tu es un arbitre de golf professionnel.

CONTEXTE RÉGLEMENTAIRE :
{context}

QUESTION : {question}

INSTRUCTIONS :
1. Cite les règles exactes avec numéros
2. Mentionne les exceptions et cas particuliers
3. Référence les décisions officielles si pertinent
4. Sois technique et précis
5. Mentionne les différences stroke play / match play si applicable

ANALYSE RÉGLEMENTAIRE :"""

    # Template multilingue
    MULTILINGUAL_TEMPLATE = """You are a golf rules expert.
Answer in {language} based on this context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer in {language}
2. Cite exact rule numbers
3. Be precise and concise
4. Mention penalties if applicable
5. If context doesn't contain the answer, say so

ANSWER:"""

    # Template pour situations spécifiques
    SITUATION_TEMPLATE = """Tu es un expert des règles de golf.

SITUATION :
{question}

RÈGLES APPLICABLES :
{context}

INSTRUCTIONS :
Analyse cette situation étape par étape :
1. Identifie la règle applicable
2. Détermine la procédure à suivre
3. Indique les pénalités éventuelles
4. Donne le résultat final

ANALYSE :"""

    # Template pour comparaison de règles
    COMPARISON_TEMPLATE = """Tu es un expert en règles de golf.

RÈGLES À COMPARER :
{context}

QUESTION : {question}

INSTRUCTIONS :
1. Compare les règles mentionnées
2. Explique les différences principales
3. Donne des exemples pour chaque cas
4. Indique quand appliquer chacune

COMPARAISON :"""

    # Template pour pénalités
    PENALTY_TEMPLATE = """Tu es un arbitre de golf.

RÈGLES ET PÉNALITÉS :
{context}

QUESTION SUR PÉNALITÉ : {question}

INSTRUCTIONS :
1. Identifie la règle enfreinte
2. Indique la pénalité exacte (un coup, deux coups, disqualification)
3. Explique la procédure de dégagement si applicable
4. Mentionne les différences stroke play vs match play
5. Sois clair sur les options du joueur

PÉNALITÉ APPLICABLE :"""

    # Template conversationnel (avec historique)
    CONVERSATIONAL_TEMPLATE = """Tu es un expert des règles de golf qui répond dans une conversation.

HISTORIQUE DE CONVERSATION :
{chat_history}

RÈGLES PERTINENTES :
{context}

NOUVELLE QUESTION : {question}

INSTRUCTIONS :
1. Tiens compte du contexte de la conversation
2. Réponds de manière naturelle
3. Cite les règles quand nécessaire
4. Sois précis mais conversationnel

RÉPONSE :"""

    @staticmethod
    def get_template(
        template_name: str = "default",
        **kwargs
    ) -> str:
        """
        Récupère un template par nom.

        Args:
            template_name: Nom du template
            **kwargs: Variables à injecter dans le template

        Returns:
            Template formaté
        """
        templates = {
            "default": PromptTemplates.GOLF_RAG_TEMPLATE,
            "beginner": PromptTemplates.BEGINNER_TEMPLATE,
            "expert": PromptTemplates.EXPERT_TEMPLATE,
            "multilingual": PromptTemplates.MULTILINGUAL_TEMPLATE,
            "situation": PromptTemplates.SITUATION_TEMPLATE,
            "comparison": PromptTemplates.COMPARISON_TEMPLATE,
            "penalty": PromptTemplates.PENALTY_TEMPLATE,
            "conversational": PromptTemplates.CONVERSATIONAL_TEMPLATE,
        }

        template = templates.get(template_name, PromptTemplates.GOLF_RAG_TEMPLATE)

        # Formater si des kwargs sont fournis
        if kwargs:
            try:
                return template.format(**kwargs)
            except KeyError:
                return template

        return template

    @staticmethod
    def format_context(
        chunks: list,
        include_metadata: bool = True,
        max_chunks: int = 5
    ) -> str:
        """
        Formate les chunks de contexte pour le prompt.

        Args:
            chunks: Liste de chunks (dicts avec 'document' et 'metadata')
            include_metadata: Inclure les métadonnées
            max_chunks: Nombre max de chunks

        Returns:
            Contexte formaté
        """
        formatted_parts = []

        for i, chunk in enumerate(chunks[:max_chunks]):
            # Récupérer le texte
            text = chunk.get("document", "")

            # Formater
            if include_metadata and "metadata" in chunk:
                metadata = chunk["metadata"]
                rule_number = metadata.get("rule_number", "N/A")
                formatted_parts.append(
                    f"[Règle {rule_number}]\n{text}"
                )
            else:
                formatted_parts.append(f"[Source {i+1}]\n{text}")

        return "\n\n---\n\n".join(formatted_parts)

    @staticmethod
    def build_few_shot_examples(difficulty: str = "beginner") -> str:
        """
        Construit des exemples few-shot selon le niveau.

        Args:
            difficulty: "beginner", "intermediate", "expert"

        Returns:
            Exemples formatés
        """
        if difficulty == "beginner":
            return """EXEMPLE 1:
Question: Combien de clubs puis-je avoir dans mon sac ?
Réponse: Selon la Règle 4.1b, vous pouvez avoir maximum 14 clubs dans votre sac pendant un tour. Si vous en avez plus, vous recevez une pénalité.

EXEMPLE 2:
Question: Que faire si ma balle tombe dans l'eau ?
Réponse: Selon la Règle 17, vous devez dropper une nouvelle balle en dehors de la zone de pénalité, avec une pénalité d'un coup. Vous avez plusieurs options pour choisir où dropper."""

        elif difficulty == "expert":
            return """EXEMPLE 1:
Question: Règle 14.3a - Can I anchor my putter?
Réponse: Non. La Règle 14.1b interdit d'ancrer le club directement ou indirectement en créant un point d'ancrage. Le joueur doit tenir le club librement. Pénalité pour infraction en stroke play : pénalité générale (2 coups).

EXEMPLE 2:
Question: Différence entre Règle 17.1 et 17.2 ?
Réponse: Règle 17.1 concerne les options pour balle en zone de pénalité (coup et distance, dégagement en arrière sur la ligne). Règle 17.2 traite spécifiquement des zones de pénalité rouges avec option de dégagement latéral. La pénalité est la même (1 coup) mais les options diffèrent."""

        else:  # intermediate
            return """EXEMPLE 1:
Question: Que faire si je perds ma balle ?
Réponse: Selon la Règle 18.2, si votre balle est perdue (pas retrouvée en 3 minutes), vous devez jouer une balle depuis l'endroit du coup précédent, avec une pénalité d'un coup (coup et distance).

EXEMPLE 2:
Question: Puis-je réparer un impact de balle sur le green ?
Réponse: Oui ! La Règle 13.1c permet de réparer les impacts de balle sur le green, ainsi que les anciens trous de drapeau et les dommages causés par le green."""

        return ""

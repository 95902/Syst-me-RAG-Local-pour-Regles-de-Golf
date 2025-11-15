"""
Module pour le formatage et le post-traitement des réponses LLM.
"""

from typing import Dict, List, Optional
import re
import logging

logger = logging.getLogger(__name__)


class ResponseFormatter:
    """
    Formateur de réponses pour améliorer la présentation.

    Fonctionnalités:
    - Nettoyage du texte
    - Extraction de citations de règles
    - Formatage markdown
    - Ajout de sources
    - Détection de pénalités
    """

    def __init__(self):
        """Initialise le formateur."""
        pass

    def format_response(
        self,
        raw_response: str,
        sources: Optional[List[Dict]] = None,
        include_citations: bool = True,
        format_markdown: bool = True
    ) -> Dict:
        """
        Formate une réponse brute du LLM.

        Args:
            raw_response: Réponse brute
            sources: Sources utilisées
            include_citations: Inclure les citations
            format_markdown: Formater en markdown

        Returns:
            Réponse formatée avec métadonnées
        """
        # Nettoyer le texte
        cleaned = self._clean_text(raw_response)

        # Extraire les règles citées
        cited_rules = self._extract_cited_rules(cleaned)

        # Détecter les pénalités mentionnées
        penalties = self._extract_penalties(cleaned)

        # Formater en markdown si demandé
        if format_markdown:
            formatted = self._format_as_markdown(cleaned)
        else:
            formatted = cleaned

        # Construire la réponse
        response = {
            "answer": formatted,
            "cited_rules": cited_rules,
            "penalties": penalties,
            "has_uncertainty": self._detect_uncertainty(cleaned)
        }

        # Ajouter sources si fournies
        if sources and include_citations:
            response["sources"] = self._format_sources(sources)

        return response

    def _clean_text(self, text: str) -> str:
        """
        Nettoie le texte généré.

        Args:
            text: Texte brut

        Returns:
            Texte nettoyé
        """
        # Supprimer espaces multiples
        text = re.sub(r'\s+', ' ', text)

        # Supprimer espaces avant ponctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)

        # Supprimer balises résiduelles
        text = re.sub(r'\[/?INST\]', '', text)
        text = re.sub(r'</s>', '', text)

        # Supprimer répétitions de phrases (hallucination)
        # Simple: détecter phrases identiques consécutives
        sentences = text.split('. ')
        cleaned_sentences = []
        prev_sentence = ""

        for sentence in sentences:
            if sentence.strip() and sentence != prev_sentence:
                cleaned_sentences.append(sentence)
                prev_sentence = sentence

        text = '. '.join(cleaned_sentences)

        return text.strip()

    def _extract_cited_rules(self, text: str) -> List[str]:
        """
        Extrait les numéros de règles cités.

        Args:
            text: Texte à analyser

        Returns:
            Liste de numéros de règles
        """
        patterns = [
            r"(?:Règle|Rule)\s+(\d+(?:\.\d+)?[a-z]?)",
            r"\b(\d+\.\d+[a-z]?)\b"
        ]

        rules = set()
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            rules.update(matches)

        return sorted(list(rules))

    def _extract_penalties(self, text: str) -> List[Dict]:
        """
        Extrait les informations sur les pénalités.

        Args:
            text: Texte à analyser

        Returns:
            Liste de pénalités détectées
        """
        penalties = []

        # Patterns pour différents types de pénalités
        penalty_patterns = {
            "one_stroke": [
                r"(?:pénalité d')?un coup",
                r"one stroke penalty",
                r"penalty of one stroke"
            ],
            "general_penalty": [
                r"pénalité générale",
                r"general penalty",
                r"deux coups",
                r"two strokes"
            ],
            "loss_of_hole": [
                r"perte du trou",
                r"loss of hole"
            ],
            "disqualification": [
                r"disqualification",
                r"disqualifié"
            ]
        }

        for penalty_type, patterns in penalty_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    penalties.append({
                        "type": penalty_type,
                        "mentioned": True
                    })
                    break  # Un seul match par type suffit

        return penalties

    def _detect_uncertainty(self, text: str) -> bool:
        """
        Détecte si la réponse contient de l'incertitude.

        Args:
            text: Texte à analyser

        Returns:
            True si incertitude détectée
        """
        uncertainty_markers = [
            "je ne sais pas",
            "i don't know",
            "pas sûr",
            "not sure",
            "peut-être",
            "maybe",
            "probablement",
            "probably",
            "je ne trouve pas",
            "cannot find",
            "unclear",
            "pas clair"
        ]

        text_lower = text.lower()
        return any(marker in text_lower for marker in uncertainty_markers)

    def _format_as_markdown(self, text: str) -> str:
        """
        Formate le texte en markdown.

        Args:
            text: Texte brut

        Returns:
            Texte en markdown
        """
        # Mettre en gras les numéros de règles
        text = re.sub(
            r'((?:Règle|Rule)\s+\d+(?:\.\d+)?[a-z]?)',
            r'**\1**',
            text,
            flags=re.IGNORECASE
        )

        # Mettre en gras "IMPORTANT", "ATTENTION", etc.
        text = re.sub(
            r'\b(IMPORTANT|ATTENTION|NOTE|WARNING)\b',
            r'**\1**',
            text,
            flags=re.IGNORECASE
        )

        return text

    def _format_sources(self, sources: List[Dict]) -> List[Dict]:
        """
        Formate les sources pour l'affichage.

        Args:
            sources: Liste de sources brutes

        Returns:
            Sources formatées
        """
        formatted = []

        for i, source in enumerate(sources):
            metadata = source.get("metadata", {})

            formatted_source = {
                "index": i + 1,
                "rule_number": metadata.get("rule_number", "N/A"),
                "page": metadata.get("page", "N/A"),
                "excerpt": source.get("document", "")[:200] + "..."
            }

            # Ajouter titre si disponible
            if "rule_title" in metadata:
                formatted_source["title"] = metadata["rule_title"]

            formatted.append(formatted_source)

        return formatted

    def create_summary(self, response: Dict) -> str:
        """
        Crée un résumé court de la réponse.

        Args:
            response: Réponse formatée

        Returns:
            Résumé (1-2 phrases)
        """
        answer = response.get("answer", "")

        # Prendre la première phrase ou les 200 premiers caractères
        sentences = answer.split('. ')
        if sentences:
            summary = sentences[0]
            if len(summary) > 200:
                summary = summary[:200] + "..."
            return summary + "."

        return answer[:200] + "..." if len(answer) > 200 else answer

    def add_disclaimer(self, response: Dict) -> Dict:
        """
        Ajoute un disclaimer aux réponses incertaines.

        Args:
            response: Réponse formatée

        Returns:
            Réponse avec disclaimer si nécessaire
        """
        if response.get("has_uncertainty", False):
            disclaimer = (
                "\n\n---\n"
                "⚠️ *Cette réponse contient des incertitudes. "
                "Veuillez consulter les règles officielles ou un arbitre "
                "pour une décision définitive.*"
            )
            response["answer"] += disclaimer

        return response

    def format_for_voice(self, response: Dict) -> str:
        """
        Formate la réponse pour synthèse vocale.

        Args:
            response: Réponse formatée

        Returns:
            Texte adapté à la voix
        """
        answer = response.get("answer", "")

        # Supprimer markdown
        answer = re.sub(r'\*\*([^*]+)\*\*', r'\1', answer)
        answer = re.sub(r'\*([^*]+)\*', r'\1', answer)

        # Remplacer abréviations
        answer = answer.replace("ex:", "par exemple")
        answer = answer.replace("etc.", "et cetera")

        # Épeler les numéros de règles
        answer = re.sub(
            r'Règle\s+(\d+)\.(\d+)',
            r'Règle \1 point \2',
            answer
        )

        return answer

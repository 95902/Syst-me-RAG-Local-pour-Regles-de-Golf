"""
Module pour l'expansion et la reformulation de requêtes.
Améliore le recall en générant des variations de la requête.
"""

from typing import List, Dict, Set
import re
import logging

logger = logging.getLogger(__name__)


class QueryExpander:
    """
    Expanseur de requêtes pour améliorer le recall.

    Techniques:
    - Synonymes spécifiques au golf
    - Traduction français <-> anglais
    - Reformulations
    - Extraction de numéros de règles
    """

    # Dictionnaire de synonymes golf (français)
    GOLF_SYNONYMS_FR = {
        "bunker": ["obstacle de sable", "fosse de sable"],
        "green": ["vert", "surface de putting"],
        "fairway": ["allée"],
        "rough": ["herbe haute"],
        "putt": ["coup roulé", "rouler"],
        "driver": ["bois 1"],
        "fer": ["club"],
        "balle": ["ball"],
        "trou": ["hole"],
        "coup": ["stroke"],
        "pénalité": ["penalty", "sanction"],
        "dégagement": ["relief", "drop"],
        "obstacle d'eau": ["zone de pénalité", "water hazard"],
        "hors limites": ["out of bounds", "OB"],
        "perdue": ["lost"],
        "injouable": ["unplayable"],
    }

    # Dictionnaire de synonymes golf (anglais)
    GOLF_SYNONYMS_EN = {
        "bunker": ["sand trap", "sand hazard"],
        "green": ["putting surface", "putting green"],
        "fairway": ["short grass"],
        "rough": ["long grass"],
        "putt": ["putting stroke"],
        "driver": ["wood 1"],
        "iron": ["club"],
        "ball": ["balle"],
        "hole": ["trou"],
        "stroke": ["shot", "coup"],
        "penalty": ["pénalité", "sanction"],
        "relief": ["dégagement", "drop"],
        "water hazard": ["penalty area", "obstacle d'eau"],
        "out of bounds": ["OB", "hors limites"],
        "lost": ["perdue"],
        "unplayable": ["injouable"],
    }

    # Termes techniques avec leurs explications
    TECHNICAL_TERMS = {
        "lie": ["position de la balle", "ball position"],
        "stance": ["position du joueur", "player position"],
        "swing": ["élan", "mouvement"],
        "stroke play": ["partie par coups"],
        "match play": ["partie par trous"],
        "foursome": ["quatuor"],
        "four-ball": ["quatre balles"],
    }

    def __init__(self, language: str = "auto"):
        """
        Initialise l'expanseur de requêtes.

        Args:
            language: "fr", "en", ou "auto" (détection automatique)
        """
        self.language = language

    def expand_query(
        self,
        query: str,
        max_expansions: int = 3
    ) -> List[str]:
        """
        Génère des expansions/variations de la requête.

        Args:
            query: Requête originale
            max_expansions: Nombre maximum de variations

        Returns:
            Liste de requêtes (originale + expansions)
        """
        queries = [query]  # Toujours inclure l'originale

        # Détecter la langue si auto
        lang = self._detect_language(query) if self.language == "auto" else self.language

        # 1. Expansion par synonymes
        synonym_queries = self._expand_with_synonyms(query, lang)
        queries.extend(synonym_queries[:max_expansions - 1])

        # 2. Extraction et expansion de numéro de règle
        rule_number = self._extract_rule_number(query)
        if rule_number:
            rule_query = f"Règle {rule_number}" if lang == "fr" else f"Rule {rule_number}"
            if rule_query not in queries:
                queries.append(rule_query)

        # Limiter le nombre total
        return queries[:max_expansions + 1]

    def _expand_with_synonyms(
        self,
        query: str,
        language: str
    ) -> List[str]:
        """
        Génère des variations avec synonymes.

        Args:
            query: Requête originale
            language: Langue ("fr" ou "en")

        Returns:
            Liste de requêtes avec synonymes
        """
        synonyms_dict = self.GOLF_SYNONYMS_FR if language == "fr" else self.GOLF_SYNONYMS_EN

        expanded_queries = []
        query_lower = query.lower()

        # Chercher chaque terme dans la requête
        for term, synonyms in synonyms_dict.items():
            if term in query_lower:
                # Créer une variation pour chaque synonyme
                for synonym in synonyms[:2]:  # Limiter à 2 synonymes par terme
                    # Remplacer le terme par le synonyme
                    expanded = re.sub(
                        r'\b' + re.escape(term) + r'\b',
                        synonym,
                        query_lower,
                        flags=re.IGNORECASE
                    )
                    if expanded != query_lower and expanded not in expanded_queries:
                        expanded_queries.append(expanded)

        return expanded_queries

    def _detect_language(self, query: str) -> str:
        """
        Détecte la langue de la requête.

        Args:
            query: Requête à analyser

        Returns:
            "fr" ou "en"
        """
        query_lower = query.lower()

        # Mots-clés français
        french_keywords = [
            "règle", "balle", "coup", "joueur", "qu", "où",
            "comment", "puis", "doit", "peut", "si"
        ]

        # Mots-clés anglais
        english_keywords = [
            "rule", "ball", "stroke", "player", "what",
            "where", "how", "can", "must", "if"
        ]

        french_count = sum(1 for kw in french_keywords if kw in query_lower)
        english_count = sum(1 for kw in english_keywords if kw in query_lower)

        return "fr" if french_count > english_count else "en"

    def _extract_rule_number(self, query: str) -> str:
        """
        Extrait un numéro de règle de la requête.

        Args:
            query: Requête

        Returns:
            Numéro de règle ou None
        """
        patterns = [
            r"(?:règle|rule)\s+(\d+(?:\.\d+)?[a-z]?)",
            r"\b(\d+\.\d+[a-z]?)\b"
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    def extract_keywords(self, query: str) -> List[str]:
        """
        Extrait les mots-clés importants de la requête.

        Args:
            query: Requête

        Returns:
            Liste de mots-clés
        """
        # Mots vides à ignorer
        stopwords_fr = {
            "le", "la", "les", "un", "une", "des", "de", "du",
            "et", "ou", "mais", "pour", "dans", "sur", "à",
            "est", "sont", "je", "tu", "il", "elle", "nous", "vous",
            "que", "qui", "quoi", "comment", "où", "quand"
        }

        stopwords_en = {
            "the", "a", "an", "and", "or", "but", "for", "in",
            "on", "at", "to", "of", "is", "are", "i", "you",
            "he", "she", "we", "they", "what", "who", "how",
            "where", "when"
        }

        # Détecter langue
        lang = self._detect_language(query)
        stopwords = stopwords_fr if lang == "fr" else stopwords_en

        # Tokenizer et filtrer
        words = re.findall(r'\b\w+\b', query.lower())
        keywords = [w for w in words if w not in stopwords and len(w) > 2]

        return keywords

    def get_search_terms(self, query: str) -> Set[str]:
        """
        Génère un ensemble de termes de recherche à partir de la requête.

        Args:
            query: Requête

        Returns:
            Ensemble de termes de recherche
        """
        terms = set()

        # Ajouter la requête originale
        terms.add(query.lower())

        # Ajouter mots-clés
        keywords = self.extract_keywords(query)
        terms.update(keywords)

        # Ajouter expansions
        expansions = self.expand_query(query, max_expansions=2)
        terms.update([e.lower() for e in expansions])

        return terms

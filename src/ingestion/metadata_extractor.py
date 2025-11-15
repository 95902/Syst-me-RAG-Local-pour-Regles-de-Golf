"""
Module pour l'extraction de métadonnées spécifiques aux règles de golf.
"""

from typing import Dict, List, Optional
import re
import logging

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """
    Extracteur de métadonnées pour les règles de golf.

    Extrait:
    - Numéro et titre de règle
    - Catégorie de règle
    - Niveau de difficulté
    - Mots-clés pertinents
    - Règles liées
    - Type de jeu applicable
    """

    # Catégories de règles de golf
    RULE_CATEGORIES = {
        "1": "le_jeu",
        "2": "le_parcours",
        "3": "la_competition",
        "4": "equipement_joueur",
        "5": "pratique_parcours",
        "6": "jouer_un_trou",
        "7": "recherche_balle",
        "8": "terrain_parcours",
        "9": "balle_perdue_hors_limites",
        "10": "preparation_coup",
        "11": "balle_en_mouvement",
        "12": "bunker",
        "13": "green",
        "14": "marquer_relever_nettoyer",
        "15": "degagement_zone_penalite",
        "16": "degagement_balle_injouable",
        "17": "penalite",
        "18": "stroke_play",
        "19": "match_play",
        "20": "problemes_balle_trou",
        "21": "autres_formes_jeu",
        "22": "foursomes",
        "23": "four_ball",
        "24": "competitions_equipe",
        "25": "autres_formes"
    }

    # Mots-clés pour la classification
    KEYWORDS_BY_CATEGORY = {
        "putting": ["green", "putt", "trou", "hole", "flagstick", "drapeau"],
        "relief": ["dégagement", "relief", "drop", "dropper", "zone"],
        "penalty": ["pénalité", "penalty", "stroke", "coup"],
        "equipment": ["club", "balle", "ball", "équipement", "equipment"],
        "hazard": ["obstacle", "hazard", "eau", "water", "bunker", "sable"],
        "play": ["jouer", "play", "coup", "stroke"],
    }

    def __init__(self):
        """Initialise l'extracteur de métadonnées."""
        pass

    def extract_golf_metadata(self, chunk_text: str, existing_metadata: Dict = None) -> Dict:
        """
        Extrait les métadonnées spécifiques golf d'un chunk.

        Args:
            chunk_text: Texte du chunk
            existing_metadata: Métadonnées existantes à enrichir

        Returns:
            Dictionnaire de métadonnées enrichies
        """
        metadata = existing_metadata.copy() if existing_metadata else {}

        # Extraire numéro de règle si pas déjà présent
        if "rule_number" not in metadata:
            rule_number = self._extract_rule_number(chunk_text)
            if rule_number:
                metadata["rule_number"] = rule_number

        # Catégoriser la règle
        if "rule_number" in metadata:
            category = self._categorize_rule(metadata["rule_number"])
            if category:
                metadata["rule_category"] = category

        # Classifier la difficulté
        difficulty = self.classify_difficulty(chunk_text)
        metadata["difficulty_level"] = difficulty

        # Extraire mots-clés
        keywords = self._extract_keywords(chunk_text)
        if keywords:
            metadata["keywords"] = keywords

        # Extraire règles liées
        related_rules = self._extract_related_rules(chunk_text)
        if related_rules:
            metadata["related_rules"] = related_rules

        # Détecter type de jeu applicable
        play_types = self._detect_play_types(chunk_text)
        if play_types:
            metadata["applies_to"] = play_types

        # Détecter si c'est une pénalité
        if self._contains_penalty(chunk_text):
            metadata["has_penalty"] = True
            penalty_info = self._extract_penalty_info(chunk_text)
            if penalty_info:
                metadata["penalty_type"] = penalty_info

        return metadata

    def _extract_rule_number(self, text: str) -> Optional[str]:
        """Extrait le numéro de règle principal."""
        patterns = [
            r"(?:Règle|Rule)\s+(\d+(?:\.\d+)?[a-z]?)",
            r"\b(\d+\.\d+[a-z]?)\b"
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    def _categorize_rule(self, rule_number: str) -> Optional[str]:
        """
        Catégorise une règle basée sur son numéro.

        Args:
            rule_number: Numéro de règle (ex: "14.3")

        Returns:
            Catégorie de la règle
        """
        # Extraire le numéro principal (avant le point)
        main_number = rule_number.split('.')[0]

        return self.RULE_CATEGORIES.get(main_number)

    def classify_difficulty(self, text: str) -> str:
        """
        Classifie le niveau de difficulté d'une règle.

        Critères:
        - Longueur du texte
        - Complexité (nombre de conditions, exceptions)
        - Présence de termes techniques
        - Structure (nombre de sous-sections)

        Returns:
            "beginner", "intermediate", ou "advanced"
        """
        # Critère 1: Longueur
        text_length = len(text)
        length_score = 0
        if text_length < 200:
            length_score = 0  # Facile
        elif text_length < 500:
            length_score = 1  # Moyen
        else:
            length_score = 2  # Difficile

        # Critère 2: Complexité (conditions)
        complexity_keywords = [
            r"\bsi\b", r"\bif\b", r"\bmais\b", r"\bbut\b",
            r"\bexcept", r"\bsauf\b", r"\btoutefois\b", r"\bhowever\b"
        ]
        complexity_score = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in complexity_keywords
        )
        complexity_score = min(complexity_score // 3, 2)  # Normaliser 0-2

        # Critère 3: Termes techniques
        technical_terms = [
            "pénalité générale", "general penalty",
            "zone de dégagement", "relief area",
            "point de référence", "reference point",
            "coup et distance", "stroke and distance",
            "lie", "stance", "swing"
        ]
        technical_score = sum(
            1 for term in technical_terms if term.lower() in text.lower()
        )
        technical_score = min(technical_score // 2, 2)  # Normaliser 0-2

        # Critère 4: Structure (sous-sections)
        subsections = len(re.findall(r'\n[a-z]\.\s+', text))
        structure_score = min(subsections // 3, 2)  # Normaliser 0-2

        # Score total
        total_score = length_score + complexity_score + technical_score + structure_score

        # Classification
        if total_score <= 2:
            return "beginner"
        elif total_score <= 5:
            return "intermediate"
        else:
            return "advanced"

    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extrait les mots-clés pertinents.

        Returns:
            Liste de mots-clés
        """
        keywords = set()
        text_lower = text.lower()

        for category, category_keywords in self.KEYWORDS_BY_CATEGORY.items():
            for keyword in category_keywords:
                if keyword in text_lower:
                    keywords.add(keyword)

        return sorted(list(keywords))

    def _extract_related_rules(self, text: str) -> List[str]:
        """
        Extrait les références à d'autres règles.

        Args:
            text: Texte à analyser

        Returns:
            Liste de numéros de règles liées
        """
        pattern = r"(?:Règle|Rule|voir|see)\s+(\d+(?:\.\d+)?[a-z]?)"
        matches = re.findall(pattern, text, re.IGNORECASE)

        # Déduplication
        related = sorted(set(matches))

        return related

    def _detect_play_types(self, text: str) -> List[str]:
        """
        Détecte les types de jeu auxquels s'applique la règle.

        Returns:
            Liste de types: ["stroke_play", "match_play", etc.]
        """
        play_types = []
        text_lower = text.lower()

        # Stroke play
        if any(term in text_lower for term in ["stroke play", "partie par coups"]):
            play_types.append("stroke_play")

        # Match play
        if any(term in text_lower for term in ["match play", "partie par trous"]):
            play_types.append("match_play")

        # Foursome
        if any(term in text_lower for term in ["foursome", "quatuor"]):
            play_types.append("foursome")

        # Four-ball
        if any(term in text_lower for term in ["four-ball", "quatre balles"]):
            play_types.append("four_ball")

        # Si aucun type spécifique, applicable à tous
        if not play_types:
            play_types = ["all"]

        return play_types

    def _contains_penalty(self, text: str) -> bool:
        """Vérifie si le texte mentionne une pénalité."""
        penalty_keywords = [
            "pénalité", "penalty", "coup de pénalité",
            "penalty stroke", "pénalité générale", "general penalty",
            "disqualification", "perte du trou", "loss of hole"
        ]

        text_lower = text.lower()
        return any(keyword in text_lower for keyword in penalty_keywords)

    def _extract_penalty_info(self, text: str) -> Optional[str]:
        """
        Extrait le type de pénalité.

        Returns:
            Type de pénalité: "one_stroke", "general_penalty", "disqualification", "loss_of_hole"
        """
        text_lower = text.lower()

        if any(term in text_lower for term in ["disqualification", "disqualifié"]):
            return "disqualification"

        if any(term in text_lower for term in ["perte du trou", "loss of hole"]):
            return "loss_of_hole"

        if any(term in text_lower for term in ["pénalité générale", "general penalty", "deux coups", "two strokes"]):
            return "general_penalty"

        if any(term in text_lower for term in ["un coup", "one stroke", "pénalité d'un coup"]):
            return "one_stroke"

        return "unspecified"

"""
Métriques d'évaluation pour le système RAG.
"""

from typing import List, Dict
import numpy as np
from collections import Counter
import re


class RAGMetrics:
    """
    Métriques pour évaluer un système RAG.

    Métriques de retrieval:
    - Precision@k
    - Recall@k
    - MRR (Mean Reciprocal Rank)
    - NDCG (Normalized Discounted Cumulative Gain)

    Métriques de génération:
    - Faithfulness (fidélité au contexte)
    - Answer Relevancy
    - Context Utilization
    """

    @staticmethod
    def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """Calcule Precision@k"""
        if not retrieved[:k]:
            return 0.0
        return len(set(retrieved[:k]) & set(relevant)) / k

    @staticmethod
    def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """Calcule Recall@k"""
        if not relevant:
            return 0.0
        return len(set(retrieved[:k]) & set(relevant)) / len(relevant)

    @staticmethod
    def mrr(retrieved: List[str], relevant: List[str]) -> float:
        """Calcule Mean Reciprocal Rank"""
        for i, doc in enumerate(retrieved):
            if doc in relevant:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """Calcule NDCG@k"""
        def dcg(relevances):
            return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))

        # Relevance scores (1 si pertinent, 0 sinon)
        relevances = [1 if doc in relevant else 0 for doc in retrieved[:k]]

        if not any(relevances):
            return 0.0

        # DCG
        dcg_val = dcg(relevances)

        # Ideal DCG (tous les pertinents en premier)
        ideal_relevances = sorted(relevances, reverse=True)
        idcg_val = dcg(ideal_relevances)

        return dcg_val / idcg_val if idcg_val > 0 else 0.0

    @staticmethod
    def faithfulness(answer: str, context: List[str]) -> float:
        """
        Mesure la fidélité de la réponse au contexte.
        Vérifie si les affirmations de la réponse sont supportées par le contexte.
        """
        # Extraire les phrases de la réponse
        answer_sentences = [s.strip() for s in answer.split('.') if s.strip()]

        if not answer_sentences:
            return 0.0

        # Compter combien de phrases ont des éléments dans le contexte
        supported = 0
        context_text = " ".join(context).lower()

        for sentence in answer_sentences:
            # Extraire les mots-clés de la phrase
            words = set(re.findall(r'\b\w+\b', sentence.lower()))
            # Supprimer mots communs
            words = words - {'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'et', 'ou', 'the', 'a', 'an', 'and', 'or'}

            # Vérifier si au moins 50% des mots sont dans le contexte
            if words:
                overlap = sum(1 for w in words if w in context_text)
                if overlap / len(words) >= 0.5:
                    supported += 1

        return supported / len(answer_sentences)

    @staticmethod
    def answer_relevancy(answer: str, question: str) -> float:
        """
        Mesure la pertinence de la réponse par rapport à la question.
        """
        # Extraire mots-clés de la question
        question_words = set(re.findall(r'\b\w+\b', question.lower()))
        question_words = question_words - {'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'et', 'ou', 'que', 'qui', 'quoi', 'comment'}

        if not question_words:
            return 0.0

        # Extraire mots de la réponse
        answer_words = set(re.findall(r'\b\w+\b', answer.lower()))

        # Calculer overlap
        overlap = len(question_words & answer_words)

        return overlap / len(question_words)

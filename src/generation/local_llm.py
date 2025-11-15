"""
Module pour l'interface avec des LLM locaux via llama-cpp-python.
Support des modèles GGUF quantized (Mistral, Llama, etc.).
"""

from typing import Dict, List, Optional, Union
import logging
from pathlib import Path

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None
    logging.warning(
        "llama-cpp-python non disponible. Installez avec:\n"
        "  pip install llama-cpp-python"
    )

logger = logging.getLogger(__name__)


class LocalLLM:
    """
    Interface pour LLM local avec llama.cpp.

    Modèles supportés (GGUF):
    - Mistral-7B-Instruct
    - Llama-3-8B-Instruct
    - Phi-3-mini
    - Zephyr-7B-Beta

    Quantization recommandée:
    - Q4_K_M: Bon compromis (4-bit)
    - Q5_K_M: Meilleure qualité (5-bit)
    - Q8_0: Qualité maximale (8-bit)
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 8,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        verbose: bool = False
    ):
        """
        Initialise le LLM local.

        Args:
            model_path: Chemin vers le fichier GGUF
            n_ctx: Taille du contexte (tokens)
            n_threads: Nombre de threads CPU
            n_gpu_layers: Nombre de layers sur GPU (0 = CPU only)
            temperature: Créativité (0.0-2.0)
            top_p: Nucleus sampling (0.0-1.0)
            top_k: Top-k sampling
            repeat_penalty: Pénalité de répétition
            verbose: Mode verbeux
        """
        if Llama is None:
            raise ImportError("llama-cpp-python requis")

        self.model_path = model_path
        self.n_ctx = n_ctx
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repeat_penalty = repeat_penalty

        # Vérifier que le fichier existe
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Modèle non trouvé: {model_path}")

        logger.info(f"🤖 Chargement du LLM: {Path(model_path).name}")
        logger.info(f"   Context size: {n_ctx}")
        logger.info(f"   CPU threads: {n_threads}")
        logger.info(f"   GPU layers: {n_gpu_layers}")

        try:
            self.llm = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
                verbose=verbose
            )
            logger.info("✅ LLM chargé avec succès")
        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement: {e}")
            raise

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[List[str]] = None,
        stream: bool = False
    ) -> Union[str, Dict]:
        """
        Génère une réponse à partir d'un prompt.

        Args:
            prompt: Prompt d'entrée
            max_tokens: Nombre maximum de tokens à générer
            temperature: Override température
            top_p: Override top_p
            stop: Séquences d'arrêt
            stream: Mode streaming

        Returns:
            Texte généré ou dictionnaire avec métadonnées
        """
        # Utiliser paramètres par défaut si non spécifiés
        if temperature is None:
            temperature = self.temperature
        if top_p is None:
            top_p = self.top_p

        # Stop sequences par défaut
        if stop is None:
            stop = ["</s>", "[/INST]", "###"]

        logger.debug(f"🔮 Génération (max_tokens={max_tokens}, temp={temperature})")

        try:
            output = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=self.top_k,
                repeat_penalty=self.repeat_penalty,
                stop=stop,
                stream=stream,
                echo=False
            )

            if stream:
                return output  # Générateur pour streaming

            # Extraire le texte
            text = output["choices"][0]["text"]

            # Nettoyer
            text = text.strip()

            logger.debug(f"✅ Généré: {len(text)} caractères")

            return text

        except Exception as e:
            logger.error(f"❌ Erreur lors de la génération: {e}")
            return ""

    def generate_with_context(
        self,
        query: str,
        context_chunks: List[str],
        prompt_template: str,
        max_tokens: int = 512,
        include_sources: bool = True
    ) -> Dict:
        """
        Génère une réponse avec contexte RAG.

        Args:
            query: Question de l'utilisateur
            context_chunks: Chunks de contexte récupérés
            prompt_template: Template de prompt
            max_tokens: Tokens max
            include_sources: Inclure les sources dans la réponse

        Returns:
            Dictionnaire avec réponse et métadonnées
        """
        # Construire le contexte
        context = "\n\n".join([
            f"[Source {i+1}]\n{chunk}"
            for i, chunk in enumerate(context_chunks)
        ])

        # Construire le prompt
        prompt = prompt_template.format(
            context=context,
            question=query
        )

        # Générer
        answer = self.generate(prompt, max_tokens=max_tokens)

        # Construire la réponse
        response = {
            "answer": answer,
            "query": query,
            "num_sources": len(context_chunks)
        }

        if include_sources:
            response["sources"] = [
                {
                    "index": i,
                    "text": chunk[:200] + "..." if len(chunk) > 200 else chunk
                }
                for i, chunk in enumerate(context_chunks)
            ]

        # Estimer la confiance (basique)
        confidence = self._estimate_confidence(answer, context_chunks)
        response["confidence"] = confidence

        return response

    def _estimate_confidence(
        self,
        answer: str,
        context_chunks: List[str]
    ) -> float:
        """
        Estime la confiance de la réponse.

        Critères simples:
        - Longueur de la réponse
        - Présence de numéros de règles
        - Absence de phrases d'incertitude

        Returns:
            Score de confiance (0.0-1.0)
        """
        confidence = 0.5  # Base

        # Longueur raisonnable
        if 50 < len(answer) < 1000:
            confidence += 0.1

        # Contient un numéro de règle
        import re
        if re.search(r'(?:Règle|Rule)\s+\d+', answer):
            confidence += 0.2

        # Pas de phrases d'incertitude
        uncertainty_phrases = [
            "je ne sais pas",
            "i don't know",
            "pas sûr",
            "not sure",
            "peut-être",
            "maybe",
            "je ne trouve pas",
            "cannot find"
        ]

        if not any(phrase in answer.lower() for phrase in uncertainty_phrases):
            confidence += 0.2

        return min(confidence, 1.0)

    def get_num_tokens(self, text: str) -> int:
        """
        Compte le nombre de tokens dans un texte.

        Args:
            text: Texte à tokenizer

        Returns:
            Nombre de tokens
        """
        tokens = self.llm.tokenize(text.encode("utf-8"))
        return len(tokens)

    def create_chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: Optional[float] = None
    ) -> str:
        """
        Génère une réponse en mode chat.

        Args:
            messages: Liste de messages [{"role": "user/assistant", "content": "..."}]
            max_tokens: Tokens max
            temperature: Température

        Returns:
            Réponse générée
        """
        # Construire le prompt à partir des messages
        prompt = self._format_chat_prompt(messages)

        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )

    def _format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        Formate les messages en prompt pour le modèle.

        Args:
            messages: Messages

        Returns:
            Prompt formaté
        """
        # Format Mistral/Llama style
        prompt_parts = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                prompt_parts.append(f"[INST] {content} [/INST]")
            elif role == "user":
                prompt_parts.append(f"[INST] {content} [/INST]")
            elif role == "assistant":
                prompt_parts.append(content)

        return "\n".join(prompt_parts)

    def __del__(self):
        """Nettoyage lors de la destruction."""
        if hasattr(self, 'llm'):
            del self.llm

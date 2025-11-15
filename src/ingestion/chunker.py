"""
Module pour le découpage intelligent des documents en chunks.
Adapté à la structure des règles de golf.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Représente un chunk de texte"""
    text: str
    metadata: Dict
    chunk_id: str


class RuleAwareChunker:
    """
    Chunker intelligent adapté aux règles de golf.

    Stratégies de découpage:
    - by_rule: Découpe par règle complète
    - by_subsection: Découpe par sous-section
    - by_paragraph: Découpe par paragraphe
    - hybrid: Combinaison intelligente
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: str = "by_rule"
    ):
        """
        Initialise le chunker.

        Args:
            chunk_size: Taille cible des chunks en caractères
            chunk_overlap: Chevauchement entre chunks
            strategy: Stratégie de découpage
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

        if strategy not in ["by_rule", "by_subsection", "by_paragraph", "hybrid"]:
            raise ValueError(f"Stratégie invalide: {strategy}")

    def chunk_documents(self, documents: List) -> List[Chunk]:
        """
        Découpe une liste de documents en chunks.

        Args:
            documents: Liste de documents à découper

        Returns:
            Liste de chunks
        """
        all_chunks = []

        for doc in documents:
            if self.strategy == "by_rule":
                chunks = self.chunk_by_rule(doc)
            elif self.strategy == "by_subsection":
                chunks = self.chunk_by_subsection(doc)
            elif self.strategy == "by_paragraph":
                chunks = self.chunk_by_paragraph(doc)
            else:  # hybrid
                chunks = self.chunk_hybrid(doc)

            all_chunks.extend(chunks)

        logger.info(f"✅ {len(all_chunks)} chunks créés à partir de {len(documents)} documents")
        return all_chunks

    def chunk_by_rule(self, document) -> List[Chunk]:
        """
        Découpe par règle complète.

        Identifie les limites des règles et crée un chunk par règle.
        Préserve le contexte complet de chaque règle.
        """
        text = document.text
        chunks = []

        # Pattern pour détecter le début d'une nouvelle règle
        rule_pattern = r"(?:RÈGLE|RULE)\s+(\d+(?:\.\d+)?)\s*[-–]?\s*([A-ZÀÉÈÊËÏÔÙÛÜ\s]*)"

        # Trouver toutes les positions de règles
        rule_positions = []
        for match in re.finditer(rule_pattern, text, re.IGNORECASE):
            rule_positions.append({
                "start": match.start(),
                "rule_number": match.group(1),
                "title": match.group(2).strip() if match.group(2) else ""
            })

        # Si aucune règle détectée, utiliser découpage par paragraphe
        if not rule_positions:
            return self.chunk_by_paragraph(document)

        # Créer un chunk pour chaque règle
        for i, rule_info in enumerate(rule_positions):
            start = rule_info["start"]
            end = rule_positions[i + 1]["start"] if i + 1 < len(rule_positions) else len(text)

            rule_text = text[start:end].strip()

            # Si le texte est trop long, le subdiviser
            if len(rule_text) > self.chunk_size * 2:
                sub_chunks = self._split_long_text(rule_text)
                for j, sub_chunk in enumerate(sub_chunks):
                    chunk_metadata = {
                        **document.metadata,
                        "rule_number": rule_info["rule_number"],
                        "rule_title": rule_info["title"],
                        "chunk_index": j,
                        "total_chunks": len(sub_chunks)
                    }

                    chunk_id = f"{document.metadata.get('filename', 'unknown')}_{rule_info['rule_number']}_{j}"

                    chunks.append(Chunk(
                        text=sub_chunk,
                        metadata=chunk_metadata,
                        chunk_id=chunk_id
                    ))
            else:
                chunk_metadata = {
                    **document.metadata,
                    "rule_number": rule_info["rule_number"],
                    "rule_title": rule_info["title"],
                    "chunk_index": 0,
                    "total_chunks": 1
                }

                chunk_id = f"{document.metadata.get('filename', 'unknown')}_{rule_info['rule_number']}_0"

                chunks.append(Chunk(
                    text=rule_text,
                    metadata=chunk_metadata,
                    chunk_id=chunk_id
                ))

        return chunks

    def chunk_by_subsection(self, document) -> List[Chunk]:
        """
        Découpe par sous-section (a, b, c, etc.).

        Identifie les sous-sections numérotées et crée des chunks.
        """
        text = document.text
        chunks = []

        # Pattern pour sous-sections
        subsection_pattern = r"\n([a-z])\.\s+"

        positions = []
        for match in re.finditer(subsection_pattern, text):
            positions.append({
                "start": match.start(),
                "letter": match.group(1)
            })

        if not positions:
            # Pas de sous-sections, utiliser découpage par paragraphe
            return self.chunk_by_paragraph(document)

        # Créer chunks pour chaque sous-section
        for i, pos_info in enumerate(positions):
            start = pos_info["start"]
            end = positions[i + 1]["start"] if i + 1 < len(positions) else len(text)

            subsection_text = text[start:end].strip()

            if len(subsection_text) < 50:  # Trop court
                continue

            chunk_metadata = {
                **document.metadata,
                "subsection": pos_info["letter"],
            }

            chunk_id = f"{document.metadata.get('filename', 'unknown')}_p{document.page_number}_{pos_info['letter']}"

            chunks.append(Chunk(
                text=subsection_text,
                metadata=chunk_metadata,
                chunk_id=chunk_id
            ))

        return chunks if chunks else self.chunk_by_paragraph(document)

    def chunk_by_paragraph(self, document) -> List[Chunk]:
        """
        Découpe par paragraphe avec chevauchement.

        Stratégie simple mais robuste.
        """
        text = document.text
        chunks = []

        # Séparer par paragraphes
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            # Si ajouter ce paragraphe dépasse la taille
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                # Sauver le chunk actuel
                chunk_metadata = {
                    **document.metadata,
                    "chunk_index": chunk_index,
                }

                chunk_id = f"{document.metadata.get('filename', 'unknown')}_p{document.page_number}_{chunk_index}"

                chunks.append(Chunk(
                    text=current_chunk.strip(),
                    metadata=chunk_metadata,
                    chunk_id=chunk_id
                ))

                # Commencer nouveau chunk avec overlap
                if self.chunk_overlap > 0:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + "\n\n" + para
                else:
                    current_chunk = para

                chunk_index += 1
            else:
                # Ajouter au chunk actuel
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para

        # Ajouter le dernier chunk
        if current_chunk.strip():
            chunk_metadata = {
                **document.metadata,
                "chunk_index": chunk_index,
            }

            chunk_id = f"{document.metadata.get('filename', 'unknown')}_p{document.page_number}_{chunk_index}"

            chunks.append(Chunk(
                text=current_chunk.strip(),
                metadata=chunk_metadata,
                chunk_id=chunk_id
            ))

        return chunks

    def chunk_hybrid(self, document) -> List[Chunk]:
        """
        Stratégie hybride intelligente.

        Essaie d'abord by_rule, puis by_subsection, puis by_paragraph.
        """
        # Essayer par règle d'abord
        chunks = self.chunk_by_rule(document)

        # Si pas assez de chunks, essayer par sous-section
        if len(chunks) < 2:
            chunks = self.chunk_by_subsection(document)

        # Si toujours pas assez, par paragraphe
        if len(chunks) < 2:
            chunks = self.chunk_by_paragraph(document)

        return chunks

    def _split_long_text(self, text: str) -> List[str]:
        """
        Divise un texte trop long en chunks avec overlap.

        Args:
            text: Texte à diviser

        Returns:
            Liste de chunks de texte
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Si ce n'est pas le dernier chunk, trouver une coupure naturelle
            if end < len(text):
                # Chercher le dernier point, retour ligne ou espace
                for separator in ['. ', '\n', ' ']:
                    last_sep = text[start:end].rfind(separator)
                    if last_sep != -1:
                        end = start + last_sep + len(separator)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Avancer avec overlap
            start = end - self.chunk_overlap if end < len(text) else end

        return chunks

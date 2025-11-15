"""
Pipeline d'ingestion complet pour les règles de golf.
Orchestre le chargement, chunking et extraction de métadonnées.
"""

from typing import List, Dict
from pathlib import Path
import logging
from tqdm import tqdm

from .pdf_loader import PDFLoader
from .chunker import RuleAwareChunker
from .metadata_extractor import MetadataExtractor

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Pipeline complet d'ingestion de documents.

    Étapes:
    1. Chargement des PDFs
    2. Extraction du texte
    3. Découpage en chunks
    4. Extraction de métadonnées
    5. Enrichissement contextuel
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        chunking_strategy: str = "hybrid",
        ocr_enabled: bool = False
    ):
        """
        Initialise le pipeline d'ingestion.

        Args:
            chunk_size: Taille cible des chunks
            chunk_overlap: Chevauchement entre chunks
            chunking_strategy: Stratégie de découpage
            ocr_enabled: Active l'OCR pour PDFs scannés
        """
        self.pdf_loader = PDFLoader(ocr_enabled=ocr_enabled)
        self.chunker = RuleAwareChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=chunking_strategy
        )
        self.metadata_extractor = MetadataExtractor()

        logger.info("📋 Pipeline d'ingestion initialisé")
        logger.info(f"   - Chunk size: {chunk_size}")
        logger.info(f"   - Chunk overlap: {chunk_overlap}")
        logger.info(f"   - Strategy: {chunking_strategy}")

    def ingest_pdfs(self, pdf_paths: List[str], show_progress: bool = True) -> List[Dict]:
        """
        Ingère une liste de fichiers PDF.

        Args:
            pdf_paths: Liste de chemins vers les PDFs
            show_progress: Afficher la barre de progression

        Returns:
            Liste de chunks avec métadonnées
        """
        logger.info(f"🏌️ Début de l'ingestion de {len(pdf_paths)} fichiers PDF")

        all_chunks = []

        # Itérer sur les PDFs
        pdf_iter = tqdm(pdf_paths, desc="Loading PDFs") if show_progress else pdf_paths

        for pdf_path in pdf_iter:
            try:
                # 1. Charger le PDF
                documents = self.pdf_loader.load_pdf(pdf_path)

                # 2. Découper en chunks
                chunks = self.chunker.chunk_documents(documents)

                # 3. Enrichir les métadonnées
                for chunk in chunks:
                    enriched_metadata = self.metadata_extractor.extract_golf_metadata(
                        chunk.text,
                        chunk.metadata
                    )
                    chunk.metadata = enriched_metadata

                all_chunks.extend(chunks)

                logger.info(f"✅ {Path(pdf_path).name}: {len(chunks)} chunks créés")

            except Exception as e:
                logger.error(f"❌ Erreur lors du traitement de {pdf_path}: {e}")
                continue

        logger.info(f"✅ Ingestion terminée: {len(all_chunks)} chunks au total")

        return self._chunks_to_dicts(all_chunks)

    def ingest_directory(self, directory: str, pattern: str = "*.pdf") -> List[Dict]:
        """
        Ingère tous les PDFs d'un répertoire.

        Args:
            directory: Répertoire contenant les PDFs
            pattern: Pattern de fichiers (ex: "*.pdf")

        Returns:
            Liste de chunks avec métadonnées
        """
        directory_path = Path(directory)

        if not directory_path.exists():
            raise FileNotFoundError(f"Répertoire introuvable: {directory}")

        # Trouver tous les PDFs
        pdf_files = list(directory_path.glob(pattern))

        if not pdf_files:
            logger.warning(f"Aucun fichier trouvé avec le pattern: {pattern}")
            return []

        logger.info(f"📁 {len(pdf_files)} fichiers trouvés dans {directory}")

        return self.ingest_pdfs([str(f) for f in pdf_files])

    def _chunks_to_dicts(self, chunks: List) -> List[Dict]:
        """
        Convertit les objets Chunk en dictionnaires.

        Args:
            chunks: Liste de chunks

        Returns:
            Liste de dictionnaires
        """
        return [
            {
                "id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata
            }
            for chunk in chunks
        ]

    def get_statistics(self, chunks: List[Dict]) -> Dict:
        """
        Calcule des statistiques sur les chunks ingérés.

        Args:
            chunks: Liste de chunks

        Returns:
            Dictionnaire de statistiques
        """
        if not chunks:
            return {}

        # Statistiques générales
        total_chunks = len(chunks)
        total_chars = sum(len(c["text"]) for c in chunks)
        avg_chunk_size = total_chars / total_chunks if total_chunks > 0 else 0

        # Statistiques par langue
        languages = {}
        for chunk in chunks:
            lang = chunk["metadata"].get("language", "unknown")
            languages[lang] = languages.get(lang, 0) + 1

        # Statistiques par difficulté
        difficulties = {}
        for chunk in chunks:
            diff = chunk["metadata"].get("difficulty_level", "unknown")
            difficulties[diff] = difficulties.get(diff, 0) + 1

        # Statistiques par catégorie
        categories = {}
        for chunk in chunks:
            cat = chunk["metadata"].get("rule_category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        # Règles uniques
        unique_rules = set()
        for chunk in chunks:
            rule_num = chunk["metadata"].get("rule_number")
            if rule_num:
                unique_rules.add(rule_num)

        return {
            "total_chunks": total_chunks,
            "total_characters": total_chars,
            "avg_chunk_size": round(avg_chunk_size, 2),
            "languages": languages,
            "difficulty_levels": difficulties,
            "categories": categories,
            "unique_rules": len(unique_rules),
            "rule_numbers": sorted(list(unique_rules))
        }

    def print_statistics(self, chunks: List[Dict]):
        """
        Affiche les statistiques d'ingestion.

        Args:
            chunks: Liste de chunks
        """
        stats = self.get_statistics(chunks)

        print("\n" + "=" * 60)
        print("📊 STATISTIQUES D'INGESTION")
        print("=" * 60)
        print(f"Total chunks: {stats['total_chunks']}")
        print(f"Total caractères: {stats['total_characters']:,}")
        print(f"Taille moyenne chunk: {stats['avg_chunk_size']} caractères")
        print(f"Règles uniques: {stats['unique_rules']}")

        print("\n📝 Langues:")
        for lang, count in stats['languages'].items():
            print(f"  - {lang}: {count} chunks")

        print("\n🎯 Niveaux de difficulté:")
        for diff, count in stats['difficulty_levels'].items():
            print(f"  - {diff}: {count} chunks")

        print("\n📚 Top 5 catégories:")
        sorted_categories = sorted(
            stats['categories'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for cat, count in sorted_categories[:5]:
            print(f"  - {cat}: {count} chunks")

        print("=" * 60 + "\n")

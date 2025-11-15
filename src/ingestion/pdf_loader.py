"""
Module pour l'extraction de contenu depuis des PDFs des règles de golf.
Supporte l'extraction intelligente avec préservation de la structure.
"""

from typing import List, Dict, Optional
from pathlib import Path
import re
import logging

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Représente un document extrait"""
    text: str
    metadata: Dict
    page_number: int


class PDFLoader:
    """
    Extracteur de PDF intelligent pour les règles de golf.

    Fonctionnalités:
    - Extraction de texte avec préservation de structure
    - Détection automatique de numéros de règles
    - Extraction de métadonnées par page
    - Support OCR si nécessaire
    - Gestion des tableaux
    """

    def __init__(self, ocr_enabled: bool = False):
        """
        Initialise le loader PDF.

        Args:
            ocr_enabled: Active l'OCR pour PDFs scannés (nécessite tesseract)
        """
        self.ocr_enabled = ocr_enabled

        if fitz is None and pdfplumber is None:
            raise ImportError(
                "Aucune bibliothèque PDF disponible. "
                "Installez PyMuPDF (fitz) ou pdfplumber:\n"
                "  pip install pymupdf pdfplumber"
            )

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """
        Charge un PDF et extrait tous les documents.

        Args:
            pdf_path: Chemin vers le fichier PDF

        Returns:
            Liste de documents extraits avec métadonnées
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF non trouvé: {pdf_path}")

        logger.info(f"Chargement du PDF: {pdf_path.name}")

        # Préférer PyMuPDF si disponible (plus rapide)
        if fitz:
            return self._load_with_pymupdf(pdf_path)
        else:
            return self._load_with_pdfplumber(pdf_path)

    def _load_with_pymupdf(self, pdf_path: Path) -> List[Document]:
        """Extraction avec PyMuPDF (fitz)"""
        documents = []

        with fitz.open(pdf_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                # Extraire le texte
                text = page.get_text("text")

                # Extraire métadonnées
                metadata = self.extract_metadata(text, page_num, pdf_path)

                # Créer document
                documents.append(Document(
                    text=text,
                    metadata=metadata,
                    page_number=page_num
                ))

        logger.info(f"✅ {len(documents)} pages extraites de {pdf_path.name}")
        return documents

    def _load_with_pdfplumber(self, pdf_path: Path) -> List[Document]:
        """Extraction avec pdfplumber"""
        documents = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # Extraire le texte
                text = page.extract_text() or ""

                # Extraire métadonnées
                metadata = self.extract_metadata(text, page_num, pdf_path)

                # Créer document
                documents.append(Document(
                    text=text,
                    metadata=metadata,
                    page_number=page_num
                ))

        logger.info(f"✅ {len(documents)} pages extraites de {pdf_path.name}")
        return documents

    def extract_metadata(self, text: str, page_num: int, pdf_path: Path) -> Dict:
        """
        Extrait les métadonnées d'une page.

        Args:
            text: Texte de la page
            page_num: Numéro de page
            pdf_path: Chemin du PDF source

        Returns:
            Dictionnaire de métadonnées
        """
        metadata = {
            "source": str(pdf_path),
            "page": page_num,
            "filename": pdf_path.name,
        }

        # Détecter la langue
        metadata["language"] = self._detect_language(pdf_path.name, text)

        # Détecter le type de document
        metadata["document_type"] = self._detect_document_type(pdf_path.name)

        # Extraire numéros de règles
        rule_numbers = self._extract_rule_numbers(text)
        if rule_numbers:
            metadata["rule_numbers"] = rule_numbers
            metadata["primary_rule"] = rule_numbers[0]

        # Extraire titre de règle si présent
        rule_title = self._extract_rule_title(text)
        if rule_title:
            metadata["rule_title"] = rule_title

        return metadata

    def _detect_language(self, filename: str, text: str) -> str:
        """Détecte la langue du document"""
        filename_lower = filename.lower()

        if "_fr" in filename_lower or "francais" in filename_lower:
            return "fr"
        elif "_en" in filename_lower or "english" in filename_lower:
            return "en"

        # Détection basique par mots-clés
        french_keywords = ["règle", "joueur", "balle", "coup"]
        english_keywords = ["rule", "player", "ball", "stroke"]

        text_lower = text.lower()
        french_count = sum(1 for kw in french_keywords if kw in text_lower)
        english_count = sum(1 for kw in english_keywords if kw in text_lower)

        return "fr" if french_count > english_count else "en"

    def _detect_document_type(self, filename: str) -> str:
        """Détecte le type de document"""
        filename_lower = filename.lower()

        if "decision" in filename_lower:
            return "decisions"
        elif "regles" in filename_lower or "rules" in filename_lower:
            return "official_rules"
        else:
            return "unknown"

    def _extract_rule_numbers(self, text: str) -> List[str]:
        """
        Extrait les numéros de règles du texte.

        Formats supportés:
        - Règle 14.3
        - Rule 14.3
        - 14.3a
        - 14.3.1
        """
        patterns = [
            r"(?:Règle|Rule)\s+(\d+\.\d+[a-z]?(?:\.\d+)?)",
            r"\b(\d+\.\d+[a-z]?(?:\.\d+)?)\b"
        ]

        rule_numbers = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            rule_numbers.extend(matches)

        # Déduplication et tri
        rule_numbers = sorted(set(rule_numbers))

        return rule_numbers

    def _extract_rule_title(self, text: str) -> Optional[str]:
        """
        Extrait le titre d'une règle.

        Cherche les patterns comme:
        - RÈGLE 14 - JOUER LA BALLE
        - RULE 14 - PLAYING THE BALL
        """
        patterns = [
            r"(?:RÈGLE|RULE)\s+\d+\s*[-–]\s*([A-ZÀÉÈÊËÏÔÙÛÜ\s]+)",
            r"(?:Règle|Rule)\s+\d+\.\d+\s*[-–]\s*([A-Za-zÀ-ÿ\s]+)"
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                title = match.group(1).strip()
                # Nettoyer (enlever excès d'espaces)
                title = re.sub(r'\s+', ' ', title)
                return title

        return None

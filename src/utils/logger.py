"""
Module de configuration du logging.
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logger(
    name: str = "golf_rag",
    level: str = "INFO",
    log_file: str = "logs/golf_rag.log",
    max_bytes: int = 10485760,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Configure et retourne un logger.

    Args:
        name: Nom du logger
        level: Niveau de log
        log_file: Fichier de log
        max_bytes: Taille max du fichier
        backup_count: Nombre de backups

    Returns:
        Logger configuré
    """
    # Créer le dossier logs si nécessaire
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    # Créer logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Éviter duplication de handlers
    if logger.handlers:
        return logger

    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Handler console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Handler fichier (avec rotation)
    if log_file:
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Logger par défaut
default_logger = setup_logger()

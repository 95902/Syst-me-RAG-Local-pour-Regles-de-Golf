"""
Fonctions utilitaires.
"""

from typing import List, Dict, Any
import time
from functools import wraps
import hashlib
import json


def timer(func):
    """Décorateur pour mesurer le temps d'exécution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"⏱️ {func.__name__}: {elapsed:.2f}s")
        return result
    return wrapper


def hash_text(text: str) -> str:
    """Génère un hash MD5 d'un texte."""
    return hashlib.md5(text.encode()).hexdigest()


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Tronque un texte à une longueur maximale."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """Divise une liste en chunks."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """Division sécurisée."""
    return a / b if b != 0 else default


def format_size(size_bytes: int) -> str:
    """Formate une taille en bytes en format lisible."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def save_json(data: Any, file_path: str):
    """Sauvegarde des données en JSON."""
    import json
    from pathlib import Path

    Path(file_path).parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(file_path: str) -> Any:
    """Charge des données depuis JSON."""
    import json

    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

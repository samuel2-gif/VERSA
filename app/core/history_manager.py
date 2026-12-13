import os
import json
from datetime import datetime


class HistoryManager:
    """
    Gestor de Historial Local Automático (Tarea 4).
    Almacena las últimas 15 humanizaciones en `config/history.json` incluyendo:
    - Fecha y hora (`timestamp`).
    - Texto original y texto humanizado.
    - Skill utilizada (`skill`), nivel de reescritura (`level`), modo de extensión (`length_mode`).
    - Porcentaje final de IA (`ai_probability`) y consumo de tokens.
    """

    MAX_ITEMS = 15

    @classmethod
    def get_history_path(cls) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_dir = os.path.join(base_dir, "config")
        os.makedirs(cfg_dir, exist_ok=True)
        return os.path.join(cfg_dir, "history.json")

    @classmethod
    def load_history(cls) -> list[dict]:
        path = cls.get_history_path()
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data[: cls.MAX_ITEMS]
        except Exception:
            pass
        return []

    @classmethod
    def add_entry(
        cls,
        original_text: str,
        humanized_text: str,
        skill: str,
        level: str,
        ai_probability: float,
        length_mode: str = "Igual (100%)",
        token_summary: str = "",
        protected_words: list[str] | None = None,
    ) -> list[dict]:
        if not original_text or not humanized_text:
            return cls.load_history()

        items = cls.load_history()
        entry = {
            "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "original_text": original_text,
            "humanized_text": humanized_text,
            "skill": skill,
            "level": level,
            "length_mode": length_mode,
            "ai_probability": round(float(ai_probability), 1),
            "token_summary": token_summary,
            "protected_words": protected_words or [],
        }
        # Insertar al inicio y conservar máximo los últimos 15 registros
        items.insert(0, entry)
        items = items[: cls.MAX_ITEMS]
        cls._save_items(items)
        return items

    @classmethod
    def clear_history(cls) -> list[dict]:
        cls._save_items([])
        return []

    @classmethod
    def _save_items(cls, items: list[dict]):
        path = cls.get_history_path()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

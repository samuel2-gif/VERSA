import io
import os
import re
import requests
from PIL import Image

ASSETS_REAL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets",
    "samples",
    "real_web_photos",
)


class RealImageFetcher:
    """
    v10.54 — Buscador de Fotografías Reales vía Wikimedia Commons API (100% gratis, sin API key):
    - Desactiva la generación sintética con IA (`AI_GENERATION_ALLOWED = False`).
    - Normaliza cada resultado con: `title`, `author`, `license`, `source_url`, `preview_url` y `download_url`.
    - Incluye User-Agent válido de VERSA, timeout corto (`<= 8s`) y manejo seguro offline.
    """

    AI_GENERATION_ALLOWED = False

    SYNTHETIC_REJECT_TERMS = (
        "ai-generated",
        "ai generated",
        "artificial intelligence",
        "midjourney",
        "dall-e",
        "dalle",
        "stable diffusion",
        "sdxl",
        "synthetic",
        "3d render",
        "blender",
        "cgi",
        "vector",
        "clipart",
        "icon",
        "logo",
        "diagram",
        "cartoon",
        "illustration",
        "neon",
        "cyberpunk",
    )

    CURATED_SEARCH_TOPICS = {
        "Tecnología y Trabajo Real": "office workspace architecture",
        "Ciencia y Laboratorio": "laboratory microscope research",
        "Naturaleza y Sostenibilidad": "forest landscape photography",
        "Arquitectura y Ciudad": "modern architecture building photography",
        "Educación y Biblioteca": "library books university photography",
    }

    USER_AGENT = "VERSA/1.0 (Desktop Editorial & Research App; Python/Requests)"

    @staticmethod
    def _strip_html(val: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(val or ""))).strip()

    @classmethod
    def verify_not_synthetic_metadata(cls, title: str, description: str = "", mime: str = "image/jpeg") -> tuple[bool, str]:
        """Descarta cualquier resultado web que sea vectorial o contenga etiquetas de IA/render."""
        if mime and mime.lower() not in ("image/jpeg", "image/jpg", "image/png", "image/webp"):
            return False, f"Formato no fotográfico descartado ({mime})"
        combined = f"{title} {description}".lower()
        for banned in cls.SYNTHETIC_REJECT_TERMS:
            if banned in combined:
                return False, f"Descartado por huella sintética/vectorial ('{banned}')"
        return True, "Fotografía real verificada"

    @classmethod
    def search_wikimedia_photos(cls, query: str, limit: int = 8, timeout_sec: float = 8.0) -> dict:
        """
        Consulta Wikimedia Commons API (`generator=search`, `prop=imageinfo`, `iiprop=url|extmetadata`)
        y devuelve `{"results": [...], "offline": bool, "message": str}`.
        Cada resultado incluye: `title`, `author`, `license`, `source_url`, `preview_url`, `download_url`.
        """
        search_q = (query or "architecture photography").strip()
        api_url = "https://commons.wikimedia.org/w/api.php"
        eff_timeout = min(8.0, max(2.0, float(timeout_sec or 8.0)))
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {search_q}",
            "gsrnamespace": 6,
            "gsrlimit": max(12, limit * 2),
            "prop": "imageinfo",
            "iiprop": "url|dimensions|mime|extmetadata",
            "iiurlwidth": 480,
        }
        results: list[dict] = []
        try:
            resp = requests.get(
                api_url,
                params=params,
                headers={"User-Agent": cls.USER_AGENT},
                timeout=eff_timeout,
            )
            if resp.status_code != 200:
                return {
                    "results": [],
                    "offline": False,
                    "message": f"Wikimedia Commons respondió con estado HTTP {resp.status_code}.",
                }
            pages = (resp.json() or {}).get("query", {}).get("pages", {}) or {}
            for _, pdata in pages.items():
                title_raw = str(pdata.get("title") or "")
                iinfo_list = pdata.get("imageinfo") or []
                if not iinfo_list:
                    continue
                iinfo = iinfo_list[0]
                mime = str(iinfo.get("mime") or "")
                w = int(iinfo.get("width") or 0)
                h = int(iinfo.get("height") or 0)
                if w < 400 or h < 280:
                    continue

                ext = iinfo.get("extmetadata") or {}
                desc = cls._strip_html(ext.get("ImageDescription", {}).get("value", ""))
                categories = cls._strip_html(ext.get("Categories", {}).get("value", ""))
                author = cls._strip_html(ext.get("Artist", {}).get("value", "")) or "Autor no especificado"
                lic = (
                    cls._strip_html(ext.get("LicenseShortName", {}).get("value", ""))
                    or cls._strip_html(ext.get("License", {}).get("value", ""))
                    or "Wikimedia Commons"
                )

                is_real, reason = cls.verify_not_synthetic_metadata(title_raw, f"{desc} {categories}", mime)
                if not is_real:
                    continue

                preview_url = str(iinfo.get("thumburl") or iinfo.get("url") or "").strip()
                download_url = str(iinfo.get("url") or preview_url).strip()
                source_url = str(iinfo.get("descriptionurl") or "https://commons.wikimedia.org").strip()
                if not preview_url or not download_url:
                    continue

                clean_title = title_raw.replace("File:", "").strip()
                results.append({
                    "title": clean_title,
                    "author": author[:70],
                    "license": lic[:48],
                    "source_url": source_url,
                    "preview_url": preview_url,
                    "download_url": download_url,
                    # Alias retrocompatibles
                    "url": download_url,
                    "source_page": source_url,
                    "artist": author[:70],
                    "width": w,
                    "height": h,
                    "mime": mime,
                    "verification": reason,
                    "provider": "Wikimedia Commons",
                })
                if len(results) >= limit:
                    break

            msg = (
                f"{len(results)} fotografías reales encontradas en Wikimedia Commons."
                if results
                else "No se encontraron fotografías reales para esa búsqueda."
            )
            return {"results": results, "offline": False, "message": msg}
        except requests.RequestException:
            return {
                "results": [],
                "offline": True,
                "message": "Sin conexión a internet o Wikimedia Commons no respondió a tiempo.",
            }
        except Exception:
            return {
                "results": [],
                "offline": True,
                "message": "No fue posible consultar Wikimedia Commons en este momento.",
            }

    @classmethod
    def search_wikimedia_real_photos(cls, query: str, limit: int = 8) -> list[dict]:
        """Wrapper retrocompatible que devuelve únicamente la lista de resultados normalizados."""
        return cls.search_wikimedia_photos(query=query, limit=limit).get("results", [])

    @classmethod
    def download_photo_bytes(cls, download_url: str, timeout_sec: float = 8.0) -> bytes | None:
        """Descarga una imagen en memoria con User-Agent VERSA y timeout corto sin escribir a disco."""
        if not download_url:
            return None
        try:
            r = requests.get(
                download_url,
                headers={"User-Agent": cls.USER_AGENT},
                timeout=min(8.0, max(2.0, float(timeout_sec or 8.0))),
            )
            if r.status_code == 200 and len(r.content) > 1024:
                return r.content
        except Exception:
            pass
        return None

    @classmethod
    def fetch_real_internet_photo(
        cls,
        query: str = "architecture workspace photography",
        save_filename: str | None = None,
        result_index: int = 0,
    ) -> dict:
        """Busca y descarga una fotografía real de Wikimedia Commons."""
        os.makedirs(ASSETS_REAL_DIR, exist_ok=True)
        candidates = cls.search_wikimedia_real_photos(query, limit=6)
        chosen_meta = None
        img_bytes = None

        if candidates:
            idx = result_index % len(candidates)
            for attempt_cand in (candidates[idx:] + candidates[:idx]):
                raw_b = cls.download_photo_bytes(attempt_cand.get("download_url") or attempt_cand.get("preview_url"))
                if raw_b:
                    try:
                        im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                        out_buf = io.BytesIO()
                        im.save(out_buf, format="JPEG", quality=92)
                        img_bytes = out_buf.getvalue()
                        chosen_meta = attempt_cand
                        break
                    except Exception:
                        continue

        if img_bytes is None:
            raise RuntimeError("No fue posible descargar la fotografía real desde Wikimedia Commons. Verifica tu conexión.")

        safe_name = save_filename or f"real_photo_{re.sub(r'[^a-zA-Z0-9]+', '_', query.lower()).strip('_')[:28]}.jpg"
        dest_path = os.path.join(ASSETS_REAL_DIR, safe_name)
        with open(dest_path, "wb") as f:
            f.write(img_bytes)

        return {
            "path": dest_path,
            "jpeg_bytes": img_bytes,
            "query": query,
            "metadata": chosen_meta,
            "ai_generation_used": False,
            "policy_status": "POLÍTICA ACTIVA: Generación IA desactivada • Wikimedia Commons verificado",
        }


def search_wikimedia_photos(query: str, limit: int = 8, timeout_sec: float = 8.0) -> dict:
    return RealImageFetcher.search_wikimedia_photos(query=query, limit=limit, timeout_sec=timeout_sec)

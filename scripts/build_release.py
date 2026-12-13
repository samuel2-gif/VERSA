"""
VERSA v1.0 — Script de Build Final y Auditoría de Privacidad.
Ensambla `dist/VERSA_v1.0_candidate/` excluyendo backups, cachés, logs, entrenamientos LoRA,
GIFs/MP4 obsoletos y PDFs de terceros; verifica estado de fábrica (`versa-3b-v2` con fallback
automático a `qwen2.5:3b`, telemetría off) y comprueba que `assets/brand/`, `assets/fonts/` y
`assets/animations/stickman_loader_silent.webp` queden incluidos con rutas relativas seguras.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
DIST_CANDIDATE = ROOT / "dist" / "VERSA_v1.0_candidate"

EXCLUDED_DIRS = {
    "backups",
    "__pycache__",
    "logs",
    "lora_training",
    "Proyecto_Humanizacion_IA",
    "raw",
    "processed",
    "tmp_pdf_inspection",
    ".venv",
    "venv",
    ".git",
    "dist",
    "build",
    "rules_vector_db",
}
EXCLUDED_EXTS = {".pyc", ".pyo", ".log", ".jsonl", ".bak", ".tmp", ".gif", ".mp4"}
EXCLUDED_FILENAMES = {"learning_data.backup.json", ".carousel_state.json"}


def audit_factory_state() -> dict:
    cfg = APP_DIR / "config"
    ld = json.loads((cfg / "learning_data.json").read_text(encoding="utf-8"))
    hist = json.loads((cfg / "history.json").read_text(encoding="utf-8"))
    draft = json.loads((cfg / "draft_autosave.json").read_text(encoding="utf-8"))
    hre = json.loads((cfg / "human_reference_examples.json").read_text(encoding="utf-8"))

    assert ld.get("ollama_model") in {"versa-3b-v2", "qwen2.5:3b"}, f"Modelo no permitido en release: {ld.get('ollama_model')}"
    assert ld.get("debug_telemetry_enabled") is False, "Telemetría de depuración debe estar desactivada"
    assert ld.get("total_tests_recorded") == 0, "learning_data.json conserva pruebas previas"
    assert len(ld.get("feedback_history") or []) == 0, "feedback_history no vacío"
    assert len(ld.get("paragraph_feedback_history") or []) == 0, "paragraph_feedback_history no vacío"
    assert hist == [], "history.json no vacío"
    assert not str(draft.get("text") or "").strip(), "draft_autosave.json contiene borrador"
    assert len(hre.get("examples") or []) == 0, "human_reference_examples.json no vacío"
    assert not (cfg / "learning_data.backup.json").exists(), "learning_data.backup.json aún existe"

    return {
        "ollama_model": ld["ollama_model"],
        "debug_telemetry_enabled": ld["debug_telemetry_enabled"],
        "history_items": len(hist),
        "draft_len": len(str(draft.get("text") or "")),
        "reference_examples": len(hre.get("examples") or []),
    }


def _copy_clean_app(src_root: Path, dst_root: Path) -> int:
    copied = 0
    for p in src_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(src_root)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in EXCLUDED_EXTS:
            continue
        if p.name in EXCLUDED_FILENAMES or p.name.endswith(".backup.json"):
            continue
        # Excluir PDFs de muestra o terceros del paquete de distribución
        if p.suffix.lower() == ".pdf":
            continue
        target = dst_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        copied += 1
    return copied


def audit_candidate_bundle(bundle_dir: Path) -> dict:
    assert (bundle_dir / "app" / "assets" / "brand" / "versa_icon.ico").exists(), "Falta assets/brand/versa_icon.ico"
    assert (bundle_dir / "app" / "assets" / "fonts").is_dir(), "Falta assets/fonts/"
    assert (bundle_dir / "app" / "assets" / "animations" / "stickman_loader_silent.webp").exists(), (
        "Falta assets/animations/stickman_loader_silent.webp"
    )
    assert (bundle_dir / "app" / "config" / "learning_data.json").exists(), "Falta config/learning_data.json"

    leaks: list[str] = []
    file_count = 0
    total_bytes = 0
    gif_count = 0
    for p in bundle_dir.rglob("*"):
        if p.is_dir() and p.name in EXCLUDED_DIRS:
            leaks.append(f"DIR:{p.relative_to(bundle_dir)}")
        elif p.is_file():
            file_count += 1
            total_bytes += p.stat().st_size
            if p.suffix.lower() == ".gif":
                gif_count += 1
            if p.suffix.lower() in EXCLUDED_EXTS or p.suffix.lower() == ".pdf":
                leaks.append(f"FILE:{p.relative_to(bundle_dir)}")
            if p.name in EXCLUDED_FILENAMES:
                leaks.append(f"NAME:{p.relative_to(bundle_dir)}")

    assert gif_count == 0, f"Se encontraron {gif_count} archivo(s) .gif en el bundle"
    assert not leaks, f"Fugas detectadas en build candidato: {leaks[:10]}"
    return {
        "file_count": file_count,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "gif_count": gif_count,
        "stickman_webp_present": True,
        "leaks": 0,
    }


def main() -> int:
    factory_info = audit_factory_state()
    if DIST_CANDIDATE.exists():
        shutil.rmtree(DIST_CANDIDATE)
    DIST_CANDIDATE.mkdir(parents=True, exist_ok=True)

    copied = _copy_clean_app(APP_DIR, DIST_CANDIDATE / "app")
    shutil.copy2(ROOT / "versa.spec", DIST_CANDIDATE / "versa.spec")

    readme = (
        "VERSA v1.0 — Build Final Limpio\n"
        "===============================\n\n"
        "Requisitos opcionales para generacion local con IA:\n"
        "  1. Instala Ollama desde https://ollama.com\n"
        "  2. Modelo principal configurado: versa-3b-v2 (con soporte para versa-3b y fallback\n"
        "     automatico a qwen2.5:3b si versa-3b-v2 no esta instalado).\n"
        "     Para usar el modelo base publico ejecuta: ollama pull qwen2.5:3b\n"
        "  3. Inicia VERSA. Si Ollama no esta instalado o activo, la aplicacion arranca\n"
        "     en modo offline con aviso claro y permite auditoria local, PDF e Imagen sin bloqueos.\n\n"
        "Nota de Windows SmartScreen:\n"
        "  Al distribuir un ejecutable sin firma digital comercial, Windows SmartScreen\n"
        "  puede mostrar una advertencia preventiva ('Mas informacion' -> 'Ejecutar de todas formas').\n"
    )
    (DIST_CANDIDATE / "README_INSTALACION.txt").write_text(readme, encoding="utf-8")

    audit = audit_candidate_bundle(DIST_CANDIDATE)

    pyinstaller_available = importlib.util.find_spec("PyInstaller") is not None
    exe_built = False
    if pyinstaller_available and "--exe" in sys.argv:
        r = subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", str(ROOT / "versa.spec")], cwd=str(ROOT))
        exe_built = r.returncode == 0

    manifest = {
        "version": "1.0-candidate",
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "factory_state": factory_info,
        "bundle_audit": audit,
        "files_copied": copied,
        "pyinstaller_available": pyinstaller_available,
        "exe_built": exe_built,
    }
    (DIST_CANDIDATE / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("BUILD_CANDIDATE_OK:", json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

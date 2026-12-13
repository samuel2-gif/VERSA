# -*- mode: python ; coding: utf-8 -*-
"""
VERSA v1.0 — Especificación de empaquetado PyInstaller (Release Limpio).
Excluye explícitamente: backups/, __pycache__/, *.pyc, *.pyo, logs/, lora_training/,
Proyecto_Humanizacion_IA/, rules_vector_db/, GIFs/MP4 obsoletos y archivos temporales.
Incluye con rutas relativas seguras: app/assets/brand/, app/assets/fonts/,
app/assets/animations/stickman_loader_silent.webp y app/config/ (estado de fábrica).
"""

import os
from pathlib import Path

block_cipher = None
ROOT = Path(SPECPATH).resolve()
APP_DIR = ROOT / "app"

EXCLUDED_DIRS = {"backups", "__pycache__", "logs", "lora_training", "Proyecto_Humanizacion_IA", "rules_vector_db", "processed", "raw", "tmp_pdf_inspection", ".venv", "venv", "dist", "build"}
EXCLUDED_EXTS = {".pyc", ".pyo", ".log", ".jsonl", ".bak", ".tmp", ".gif", ".mp4"}


def _collect_clean_tree(src_dir: Path, dest_prefix: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if not src_dir.exists():
        return items
    for p in src_dir.rglob("*"):
        if not p.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in EXCLUDED_EXTS:
            continue
        if p.name.endswith(".backup.json") or p.name == ".carousel_state.json":
            continue
        rel_parent = p.parent.relative_to(src_dir)
        dest_dir = str(Path(dest_prefix) / rel_parent) if str(rel_parent) != "." else dest_prefix
        items.append((str(p), dest_dir))
    return items


datas = []
datas += _collect_clean_tree(APP_DIR / "assets" / "brand", "assets/brand")
datas += _collect_clean_tree(APP_DIR / "assets" / "fonts", "assets/fonts")
loader_webp = APP_DIR / "assets" / "animations" / "stickman_loader_silent.webp"
if loader_webp.exists():
    datas.append((str(loader_webp), "assets/animations"))
sample_txt = APP_DIR / "assets" / "samples" / "muestra_texto_ia.txt"
if sample_txt.exists():
    datas.append((str(sample_txt), "assets/samples"))
datas += _collect_clean_tree(APP_DIR / "config", "config")

icon_file = APP_DIR / "assets" / "brand" / "versa_icon.ico"

a = Analysis(
    [str(APP_DIR / "main.py")],
    pathex=[str(APP_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "flet",
        "flet_desktop",
        "flet_platform_assets",
        "fitz",
        "pymupdf",
        "numpy",
        "PIL",
        "docx",
        "pptx",
        "requests",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "unittest",
        "tkinter",
        "matplotlib",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VERSA",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(icon_file) if icon_file.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VERSA_v1.0",
)

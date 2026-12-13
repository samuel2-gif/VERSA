"""
v10.51 — Preparación de Video Silencioso de Pelea de Stickmans para VERSA.

- Elimina completamente la pista de audio (`-an`) y exporta:
  1. `app/assets/animations/stickman_loader_silent.mp4` (<= 640x360, H.264 yuv420p, 0 pistas de audio).
  2. `app/assets/animations/stickman_loader_silent.webp` (bucle animado nativo para Flet 1.1.2 `ft.Image`,
     sin plugins externos, 0 pistas de audio, tamaño compacto).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # lazy import
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "No se encontró ffmpeg en PATH ni imageio-ffmpeg instalado."
        ) from exc


def _probe_media_info(ffmpeg_exe: str, media_path: Path) -> dict:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr = proc.stderr or ""
    has_audio = bool(re.search(r"Stream #\d+:\d+.*:\s*Audio:", stderr))
    has_video = bool(re.search(r"Stream #\d+:\d+.*:\s*Video:", stderr))
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    dur_sec = 0.0
    if m_dur:
        dur_sec = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    return {
        "has_video": has_video,
        "has_audio": has_audio,
        "duration_sec": round(dur_sec, 2),
        "size_bytes": media_path.stat().st_size if media_path.exists() else 0,
    }


def prepare_loader_video(src_path: Path, out_dir: Path) -> dict:
    if not src_path.exists():
        raise FileNotFoundError(f"Video origen no encontrado: {src_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()

    out_mp4 = out_dir / "stickman_loader_silent.mp4"
    out_webp = out_dir / "stickman_loader_silent.webp"

    # 1. MP4 silencioso (<= 640x360, H.264 yuv420p, -an sin audio)
    vf_mp4 = "scale='min(640,iw)':'min(360,ih)':force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2"
    cmd_mp4 = [
        ffmpeg_exe,
        "-y",
        "-i", str(src_path),
        "-an",
        "-vf", vf_mp4,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res_mp4 = subprocess.run(cmd_mp4, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if res_mp4.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"Error generando MP4 silencioso:\n{res_mp4.stderr[-800:]}")

    # 2. Bucle animado WebP nativo para Flet 1.1.2 (ft.Image, 0 plugins, 0 audio, fluido y compacto)
    # Limitamos a <= 480x270 @ 16 fps, calidad 68 para mantener peso compacto en el build v1.0
    vf_webp = "fps=16,scale='min(480,iw)':'min(270,ih)':force_original_aspect_ratio=decrease:flags=lanczos"
    cmd_webp = [
        ffmpeg_exe,
        "-y",
        "-i", str(out_mp4),
        "-an",
        "-vf", vf_webp,
        "-vcodec", "libwebp",
        "-lossless", "0",
        "-compression_level", "4",
        "-q:v", "68",
        "-loop", "0",
        "-preset", "picture",
        str(out_webp),
    ]
    res_webp = subprocess.run(cmd_webp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if res_webp.returncode != 0 or not out_webp.exists():
        raise RuntimeError(f"Error generando WebP animado:\n{res_webp.stderr[-800:]}")

    mp4_info = _probe_media_info(ffmpeg_exe, out_mp4)
    webp_size = out_webp.stat().st_size if out_webp.exists() else 0

    return {
        "ffmpeg": ffmpeg_exe,
        "mp4_path": str(out_mp4),
        "mp4_info": mp4_info,
        "webp_path": str(out_webp),
        "webp_size_bytes": webp_size,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepara el video silencioso del loader de VERSA.")
    parser.add_argument("--src", required=True, help="Ruta al video MP4 origen.")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "app" / "assets" / "animations"),
        help="Directorio de salida en app/assets/animations",
    )
    args = parser.parse_args()
    info = prepare_loader_video(Path(args.src), Path(args.out_dir))
    print("PREPARE_LOADER_VIDEO_OK")
    print(f"  MP4 : {info['mp4_path']} ({info['mp4_info']['size_bytes'] / 1024:.1f} KB, "
          f"dur={info['mp4_info']['duration_sec']}s, audio={info['mp4_info']['has_audio']})")
    print(f"  WEBP: {info['webp_path']} ({info['webp_size_bytes'] / 1024:.1f} KB, audio=False)")
    if info["mp4_info"]["has_audio"]:
        print("ERROR: El MP4 de salida aún contiene audio!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

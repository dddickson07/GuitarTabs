# video_source.py
# ============================================================================
# Universal input handler for the chord detector. Accepts:
#   • Local file paths (.mp4, .mov, .mkv, .wav, .mp3, ...)
#   • YouTube URLs (downloaded to a working .mp4 via yt-dlp)
#
# Returns a path to a usable .mp4 (or the original audio file) the rest of
# the pipeline can read with VideoReader / extract_audio.
# ============================================================================

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


YOUTUBE_RE = re.compile(
    r"^(https?://)?(www\.)?(youtube\.com|youtu\.be|m\.youtube\.com)/", re.I
)


def is_youtube_url(s: str) -> bool:
    return bool(YOUTUBE_RE.match(s.strip()))


def is_url(s: str) -> bool:
    return s.lower().startswith(("http://", "https://"))


def resolve_input(
    src: str,
    cache_dir: Optional[str] = None,
    audio_only: bool = False,
) -> str:
    """
    Take a user-supplied input — local path or URL — and return a path to a
    file ready for the pipeline.

    For YouTube URLs, downloads to cache_dir (or a temp dir if not given).
    Subsequent calls with the same URL re-use the cached file.

    Args:
        src:        Local path or YouTube URL.
        cache_dir:  Where to put downloaded files. Defaults to a stable
                    temp dir so repeated runs don't re-download.
        audio_only: If True (and downloading), pull only the bestaudio
                    track and convert to .wav — faster, no video bytes.
    """
    if not is_url(src):
        # Local file
        p = Path(src).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {p}")
        return str(p)

    if not is_youtube_url(src):
        raise ValueError(f"Only YouTube URLs are supported for now; got: {src}")

    # Download via yt-dlp
    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "guitar_chord_cache")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    return _download_youtube(src, cache_dir, audio_only=audio_only)


# ── yt-dlp wrapper ───────────────────────────────────────────────────────────

def _download_youtube(url: str, cache_dir: str, audio_only: bool) -> str:
    """
    Use yt-dlp as a Python module so we don't depend on it being on PATH.
    Caches by video id; returns the local file path.
    """
    import yt_dlp

    # Probe video id for cache key
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    video_id = info.get("id", "video")
    title    = info.get("title", "video")
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:80]

    if audio_only:
        out_template = os.path.join(cache_dir, f"{safe_title}_{video_id}.%(ext)s")
        target_ext = "wav"
        existing = list(Path(cache_dir).glob(f"*_{video_id}.{target_ext}"))
        if existing:
            return str(existing[0])

        opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }],
        }
    else:
        out_template = os.path.join(cache_dir, f"{safe_title}_{video_id}.%(ext)s")
        existing = list(Path(cache_dir).glob(f"*_{video_id}.mp4"))
        if existing:
            return str(existing[0])

        opts = {
            # Pick a reasonable resolution — we don't need 4K for chord detection
            "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]",
            "merge_output_format": "mp4",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
        }

    print(f"  Downloading: {title}  ({video_id})")
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    # Find the produced file
    if audio_only:
        files = list(Path(cache_dir).glob(f"*_{video_id}.wav"))
    else:
        files = list(Path(cache_dir).glob(f"*_{video_id}.mp4"))
    if not files:
        raise RuntimeError(f"yt-dlp finished but produced no output for {video_id}")
    return str(files[0])


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Local path or YouTube URL")
    ap.add_argument("--audio-only", action="store_true")
    args = ap.parse_args()

    p = resolve_input(args.src, audio_only=args.audio_only)
    print(p)

"""split_media.py: split each clip into a muted-video version and an audio-only version.

For a clip <id>.mp4 this writes (with ffmpeg, no re-encoding when possible):
    <out_dir>/<id>/video_muted.mp4      video stream copied, audio dropped
    <out_dir>/<id>/audio_only.<ext>     audio stream copied; ext chosen by codec

Existing non-empty outputs are reused, so re-running is cheap.
Requires ffmpeg + ffprobe on PATH (macOS: `brew install ffmpeg`).

Usage:
    python split_media.py data/tiktok/clip.mp4             # one file
    python split_media.py data/tiktok --out media/tiktok   # every video in a folder
"""
import argparse
import json
import subprocess
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

# audio codec -> extension it can be stream-copied into. Anything else is re-encoded to FLAC (lossless).
AUDIO_COPY = {"aac": "m4a", "mp3": "mp3", "flac": "flac", "vorbis": "ogg", "opus": "ogg"}


def probe(path):
    """Return {"video": stream_info, "audio": stream_info} (first stream of each type)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
         "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    streams = {}
    for s in json.loads(out)["streams"]:
        streams.setdefault(s["codec_type"], s)
    return streams


def _ffmpeg(args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _done(p):
    return p.exists() and p.stat().st_size > 0


def split(src, out_dir="media", overwrite=False):
    """Split one clip. Returns {"av": original, "video": muted video, "audio": audio only}."""
    src = Path(src)
    streams = probe(src)
    if "video" not in streams or "audio" not in streams:
        raise ValueError(f"{src} needs both a video and an audio stream, found {sorted(streams)}")

    dest = Path(out_dir) / src.stem
    dest.mkdir(parents=True, exist_ok=True)

    video = dest / "video_muted.mp4"
    if overwrite or not _done(video):
        # hvc1 tag keeps HEVC playable in QuickTime/Safari after the copy.
        tag = ["-tag:v", "hvc1"] if streams["video"]["codec_name"] == "hevc" else []
        _ffmpeg(["-i", str(src), "-map", "0:v:0", "-c:v", "copy", *tag, "-an", str(video)])

    codec = streams["audio"]["codec_name"]
    audio = dest / f"audio_only.{AUDIO_COPY.get(codec, 'flac')}"
    if overwrite or not _done(audio):
        acodec = ["-c:a", "copy"] if codec in AUDIO_COPY else ["-c:a", "flac"]
        _ffmpeg(["-i", str(src), "-map", "0:a:0", *acodec, "-vn", str(audio)])

    return {"av": str(src), "video": str(video), "audio": str(audio)}


def split_items(items, out_dir="media"):
    """Add "video" and "audio" paths to each item ({"id", "path", ...}) from data.py loaders."""
    for item in items:
        paths = split(item["path"], Path(out_dir))
        item["video"], item["audio"] = paths["video"], paths["audio"]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a video file or a folder of videos")
    ap.add_argument("--out", default="media", help="output folder (default: media)")
    ap.add_argument("--overwrite", action="store_true", help="re-create existing outputs")
    args = ap.parse_args()

    src = Path(args.src)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXTS) if src.is_dir() else [src]
    for f in files:
        try:
            r = split(f, args.out, args.overwrite)
            print(f"ok   {f.name} -> {r['video']}, {r['audio']}")
        except (ValueError, subprocess.CalledProcessError) as e:
            print(f"FAIL {f.name}: {e}")


if __name__ == "__main__":
    main()

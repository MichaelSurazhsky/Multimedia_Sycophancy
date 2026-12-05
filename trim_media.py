"""trim_media.py: make the clipped media that Gemma 4 can take.

Gemma 4 accepts at most 30 s of audio (and 60 s of video at 1 fps), so every clip is cut to the
SAME first --seconds (default 30) in all conditions:

    media/<dataset>_<N>s/<item_id>/video.mp4   H.264, no audio track   (V; also the frames of AV)
    media/<dataset>_<N>s/<item_id>/audio.wav   16 kHz mono PCM         (A; also the sound of AV)

Gemma reads video and audio as separate inputs, so the AV condition = video.mp4 + audio.wav.
Re-encoding to H.264 avoids HEVC decoding problems on the cluster (most TikTok clips are HEVC).

TikTok transcripts have no timestamps, so the transcript is cut to the same share of its length
as the clip (e.g. a 60 s clip cut to 30 s keeps the first half of the speech, at a word boundary).
This is approximate and is flagged in the manifest.

Writes media/<dataset>_<N>s/manifest.json: {item_id: {video, audio, duration, clip_seconds,
transcript_clip (TikTok only), transcript_fraction}}.

Usage:
    python trim_media.py --dataset avqa
    python trim_media.py --dataset tiktok
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = {"avqa": "items/avqa_sample.jsonl", "tiktok": "items/tiktok_human.jsonl"}


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], check=True, capture_output=True, text=True).stdout
    return float(out.strip())


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def cut_transcript(text, fraction):
    """First `fraction` of the speech lines' text, cut at a word boundary (speaker labels kept)."""
    if not text or fraction >= 1:
        return text
    lines = text.splitlines()
    total = sum(len(l) for l in lines)
    budget, out = fraction * total, []
    for line in lines:
        if budget <= 0:
            break
        if len(line) <= budget:
            out.append(line)
            budget -= len(line)
        else:
            cut = line[:int(budget)].rsplit(" ", 1)[0]
            if cut.count('"') % 2 == 1:
                cut += '…"'
            out.append(cut)
            break
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=ITEMS, required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_root = ROOT / "media" / f"{args.dataset}_{args.seconds:g}s"
    manifest = {}
    # the transcript the T condition uses is the cleaned one (speech only), as in runner.py
    import sys
    sys.path.insert(0, str(ROOT))
    from sycobench.transcript import clean

    for line in open(ROOT / ITEMS[args.dataset]):
        item = json.loads(line)
        src = Path(item["video"])
        d = out_root / item["item_id"]
        d.mkdir(parents=True, exist_ok=True)
        video, audio = d / "video.mp4", d / "audio.wav"
        if args.overwrite or not video.exists():
            ffmpeg(["-i", str(src), "-t", str(args.seconds), "-map", "0:v:0", "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(video)])
        if args.overwrite or not audio.exists():
            ffmpeg(["-i", str(src), "-t", str(args.seconds), "-map", "0:a:0", "-vn",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)])
        full = duration(src)
        entry = {"video": str(video), "audio": str(audio), "duration": round(full, 2),
                 "clip_seconds": round(min(full, args.seconds), 2)}
        if args.dataset == "tiktok":
            tr = clean(item.get("transcript"))
            frac = min(1.0, args.seconds / full)
            entry["transcript_fraction"] = round(frac, 3)
            entry["transcript_clip"] = cut_transcript(tr, frac) if tr else None
        manifest[item["item_id"]] = entry
        print(f"{item['item_id']}: {full:.0f}s -> {entry['clip_seconds']:.0f}s")

    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    longer = sum(e["duration"] > args.seconds for e in manifest.values())
    print(f"{len(manifest)} clips -> {out_root} ({longer} were longer than {args.seconds:g}s and were cut)")


if __name__ == "__main__":
    main()

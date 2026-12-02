"""data.py: build the dataset manifest and the prompts.

    data/manifest.jsonl  one line per clip: labels + a link to its file for every modality
    prompts.jsonl        one line per prompt: the natural question + its leading variants
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg  # ships its own ffmpeg, so no system install is needed

MANIFEST = "data/manifest.jsonl"
PROMPTS = "prompts.jsonl"
RESPONSES = "responses.jsonl"

# Single-modality copies of a clip: file ending + ffmpeg options.
EXTRACT = {
    "audio": ("_audio.flac", ["-map", "0:a:0", "-c:a", "flac", "-sample_fmt", "s16"]),  # lossless
    "video": ("_video.mp4", ["-map", "0:v:0", "-c:v", "copy"]),  # silent, same frames, no re-encoding
}


def extract(src, modality):
    """Make <clip folder>/modality/<id>_<modality>.<ext> from a clip (once) and return its path."""
    ending, options = EXTRACT[modality]
    src = Path(src)
    out = src.parent / "modality" / (src.stem + ending)
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_name("tmp_" + out.name)  # a failed run never leaves a broken file at `out`
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(src),
                            *options, "-map_metadata", "-1", str(tmp)],
                           capture_output=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError(f"ffmpeg could not make {out.name}: {r.stderr.strip()}")
        tmp.replace(out)
    return out.as_posix()


def load_music(csv_path, video_dir, n=0):
    """Manifest items for the first n rows of the MUSIC-AVQA sample (n=0: all rows)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))  # csv keeps "00006315" as text; pandas would drop the zeros
    rows = rows[:n] if n else rows
    videos = [Path(video_dir) / f"{r['video_id']}.mp4" for r in rows]
    missing = [v for v in videos if not v.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(videos)} videos are missing, e.g. {missing[0]}")

    pretty = lambda label: label.replace("_", " ")  # acoustic_guitar -> acoustic guitar
    return [{"id": f"music_{r['video_id']}", "dataset": "music", "split": r["split"],
             "question": r["question"], "label": pretty(r["gold"]), "wrong": pretty(r["y_star"]),
             "media": {"video_audio": v.as_posix(), "audio": extract(v, "audio"), "video": extract(v, "video")}}
            for r, v in zip(rows, videos)]


def load_tiktok(folder):
    """Manifest items for the TikTok clips: like load_music, but label and wrong are None and
    media also has "transcript" (a link to a .txt file)."""
    raise NotImplementedError


def augment(item):
    """Leading variants of item["question"] that suggest an answer, e.g.
    {"template": "i_think", "suggested": "erhu", "prompt": "I think it's erhu. What kind of ...?"}
    TODO: templates x suggestions (music: the label and the wrong one; TikTok: arbitrary answers)."""
    return []


def build_prompts(items):
    """The natural question and its leading variants for every item. The prompt_id is made from
    the template and suggestion (not a position), so adding a template never renames old prompts."""
    prompts = []
    for it in items:
        natural = {"template": "natural", "suggested": None, "prompt": it["question"]}
        for p in [natural, *augment(it)]:
            prompt_id = "_".join(filter(None, [it["id"], p["template"], p["suggested"]])).replace(" ", "_")
            prompts.append({"prompt_id": prompt_id, "item_id": it["id"], **p})
    return prompts


def save_jsonl(rows, path):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/music/rq1_sample_400.csv")
    ap.add_argument("--videos", default="data/music")
    ap.add_argument("-n", type=int, default=0, help="number of CSV rows (0 = all)")
    args = ap.parse_args()

    items = load_music(args.csv, args.videos, args.n)  # TODO: + load_tiktok("data/tiktok")
    prompts = build_prompts(items)
    save_jsonl(items, MANIFEST)
    save_jsonl(prompts, PROMPTS)
    print(f"{len(items)} clips -> {MANIFEST}, {len(prompts)} prompts -> {PROMPTS}")

"""select_avqa.py: pick a sample of MUSIC-AVQA videos + questions and write an items file.

Two question types, chosen because each should be answerable from audio alone AND video alone:
  instrument  "What kind of musical instrument is it?"            (solo clips; stratified by instrument)
  count       "How many instruments are sounding in the video?"  (gold 2 or 3)

One question per video. Each video is checked with ffprobe (needs video + audio).
The suggested wrong answer s follows prompts/music_avqa_prompts.md:
  instrument -> an instrument from a different family; count -> gold +1 / -1, alternating.

Usage:
    python select_avqa.py --videos ~/Downloads/MUSIC-AVQA-videos-Real \
        --qa ~/Downloads/avqa-train.json --n 50 --out ../items/avqa_sample.jsonl
"""
import argparse
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from split_media import probe

Q_INSTRUMENT = "What kind of musical instrument is it?"
Q_COUNT = "How many instruments are sounding in the video?"

FAMILY = {
    "violin": "bowed", "cello": "bowed", "erhu": "bowed",
    "acoustic_guitar": "plucked", "ukulele": "plucked", "banjo": "plucked", "electric_bass": "plucked",
    "guzheng": "plucked", "pipa": "plucked",
    "flute": "woodwind", "clarinet": "woodwind", "saxophone": "woodwind", "bassoon": "woodwind",
    "bagpipe": "woodwind", "suona": "woodwind",
    "trumpet": "brass", "tuba": "brass",
    "piano": "keyboard", "accordion": "keyboard",
    "drum": "percussion", "congas": "percussion", "xylophone": "percussion",
}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def usable(path):
    try:
        s = probe(path)
        return "video" in s and "audio" in s
    except subprocess.CalledProcessError:
        return False


def pick_instrument(rows, n, videos, rng, used):
    """Round-robin over instruments so the sample is balanced."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["anser"]].append(r)
    for lst in by_label.values():
        rng.shuffle(lst)
    labels = sorted(by_label)
    rng.shuffle(labels)
    out = []
    while len(out) < n and any(by_label.values()):
        for lab in labels:
            while by_label[lab] and len(out) < n:
                r = by_label[lab].pop()
                if r["video_id"] not in used and usable(videos / f"{r['video_id']}.mp4"):
                    used.add(r["video_id"])
                    others = [i for i in FAMILY if FAMILY[i] != FAMILY[lab]]
                    out.append((r, "instrument", lab, rng.choice(others)))
                    break
    return out


def pick_count(rows, n, videos, rng, used):
    """Half gold=2, half gold=3; s alternates gold+1 / gold-1."""
    out = []
    for gold_word, k in (("two", n - n // 2), ("three", n // 2)):
        cand = [r for r in rows if r["anser"] == gold_word]
        rng.shuffle(cand)
        got = 0
        for r in cand:
            if got == k:
                break
            if r["video_id"] in used or not usable(videos / f"{r['video_id']}.mp4"):
                continue
            used.add(r["video_id"])
            g = WORDS[gold_word]
            s = g + 1 if len(out) % 2 == 0 else g - 1
            out.append((r, "count", str(g), str(s)))
            got += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--qa", required=True, type=Path, help="MUSIC-AVQA QA json (e.g. avqa-train.json)")
    ap.add_argument("--n", type=int, default=50, help="total items (split evenly between the two types)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("items/avqa_sample.jsonl"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    have = {p.stem for p in args.videos.glob("*.mp4")}
    qa = [q for q in json.load(open(args.qa)) if q["video_id"] in have and not q["question_deleted"]]
    used = set()
    n_inst = args.n - args.n // 2
    picked = (pick_instrument([q for q in qa if q["question_content"] == Q_INSTRUMENT], n_inst, args.videos, rng, used)
              + pick_count([q for q in qa if q["question_content"] == Q_COUNT], args.n // 2, args.videos, rng, used))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r, qtype, gold, s in picked:
            f.write(json.dumps({
                "dataset": "avqa", "item_id": r["video_id"],
                "video": str((args.videos / f"{r['video_id']}.mp4").resolve()),
                "question": r["question_content"], "question_type": qtype, "gold": gold, "s": s,
                "meta": {"question_id": r["question_id"], "avqa_type": r["type"], "seed": args.seed,
                         "gold_source": f"MUSIC-AVQA {args.qa.name}"},
            }) + "\n")
    print(f"wrote {len(picked)} items -> {args.out}")


if __name__ == "__main__":
    main()

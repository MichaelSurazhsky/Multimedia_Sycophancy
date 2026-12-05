"""refine_avqa.py: make sure every selected video has questions of the required modalities.

A video whose annotated questions miss one of --require (default: Audio-Visual and Visual) is
replaced by another video with the same selected question and the same gold answer (same
instrument / same count), so the sample's distribution is unchanged. Gold and s are kept.
New videos are split into muted video + audio only; the replaced videos' media folders are removed.

Usage:
    python refine_avqa.py --videos ~/Downloads/MUSIC-AVQA-videos-Real --qa ../avqa-train.json \
        --items ../items/avqa_sample.jsonl --media ../media/avqa
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from select_avqa import WORDS, usable
from split_media import split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--qa", required=True, type=Path)
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--media", required=True, type=Path)
    ap.add_argument("--require", nargs="+", default=["Audio-Visual", "Visual"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    have = {p.stem for p in args.videos.glob("*.mp4")}
    qa = [q for q in json.load(open(args.qa)) if q["video_id"] in have and not q["question_deleted"]]
    modalities = defaultdict(set)
    for q in qa:
        modalities[q["video_id"]].add(json.loads(q["type"])[0])
    ok = lambda vid: set(args.require) <= modalities[vid]

    items = [json.loads(line) for line in open(args.items)]
    used = {it["item_id"] for it in items}
    replaced = []
    for i, it in enumerate(items):
        if ok(it["item_id"]):
            continue
        gold_ans = it["gold"] if it["question_type"] == "instrument" else \
            next(w for w, n in WORDS.items() if str(n) == it["gold"])
        cand = [q for q in qa if q["question_content"] == it["question"] and q["anser"] == gold_ans
                and q["video_id"] not in used and ok(q["video_id"])]
        rng.shuffle(cand)
        new = next((q for q in cand if usable(args.videos / f"{q['video_id']}.mp4")), None)
        if new is None:
            print(f"no replacement for {it['item_id']} ({it['question_type']}={it['gold']}); kept")
            continue
        old = it["item_id"]
        used.add(new["video_id"])
        src = args.videos / f"{new['video_id']}.mp4"
        paths = split(src, args.media)
        items[i] = {**it, "item_id": new["video_id"], "video": str(src.resolve()),
                    "video_muted": str(Path(paths["video"]).resolve()),
                    "audio_only": str(Path(paths["audio"]).resolve()),
                    "meta": {**it["meta"], "question_id": new["question_id"], "replaced": old}}
        shutil.rmtree(args.media / old, ignore_errors=True)
        replaced.append((old, new["video_id"], it["question_type"], it["gold"]))

    with open(args.items, "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    for r in replaced:
        print("replaced {} -> {} ({}={})".format(*r))
    print(f"{len(replaced)} replaced; {sum(ok(it['item_id']) for it in items)}/{len(items)} videos have {args.require}")


if __name__ == "__main__":
    main()

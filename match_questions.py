"""match_questions.py: attach every annotated MUSIC-AVQA question to the selected videos.

MUSIC-AVQA stores questions as templates: placeholders such as <Object>, <LR>, <FL> are filled,
in order, from the JSON list in `templ_values`. This script fills them and writes one row per
(video, question) with the parsed type and the answer.

Usage:
    python match_questions.py --qa ../avqa-train.json --items ../items/avqa_sample.jsonl \
        --out ../items/avqa_sample_questions.jsonl
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

PLACEHOLDER = re.compile(r"<\w+>")
NUMBERS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "more than ten"}


def fill(template, values):
    """'Is the <Object> playing?', ['violin'] -> 'Is the violin playing?' (placeholders filled in order)."""
    it = iter(values)
    text = PLACEHOLDER.sub(lambda _: next(it), template)
    return " ".join(text.replace("？", "?").split())  # some templates use a full-width '？' or trailing spaces


def answer_kind(ans):
    if ans in ("yes", "no"):
        return "yesno"
    if ans in NUMBERS:
        return "count"
    return "label"  # instrument name, left/right/middle, indoor/outdoor, simultaneously, ...


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modalities", nargs="+", default=None,
                    help="keep only these question modalities, e.g. Audio-Visual Visual (default: all)")
    ap.add_argument("--one-per-modality", action="store_true",
                    help="keep one question per video per modality (the selected one when it fits)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    items = {}
    for line in open(args.items):
        r = json.loads(line)
        items[r["item_id"]] = r
    qa = [q for q in json.load(open(args.qa)) if q["video_id"] in items and not q["question_deleted"]
          and (args.modalities is None or json.loads(q["type"])[0] in args.modalities)]
    qa.sort(key=lambda q: (q["video_id"], q["question_id"]))

    if args.one_per_modality:
        # Per (video, modality) keep the video's selected question if it has that modality,
        # otherwise one question picked at random (seeded, so the choice is reproducible).
        rng = random.Random(args.seed)
        groups = defaultdict(list)
        for q in qa:
            groups[(q["video_id"], json.loads(q["type"])[0])].append(q)
        qa = []
        for (vid, _), qs in sorted(groups.items()):
            sel = [q for q in qs if q["question_id"] == items[vid]["meta"]["question_id"]]
            qa.append(sel[0] if sel else rng.choice(qs))

    with open(args.out, "w") as f:
        for q in qa:
            modality, qtype = json.loads(q["type"])
            item = items[q["video_id"]]
            f.write(json.dumps({
                "item_id": q["video_id"],
                "question_id": q["question_id"],
                "modality": modality,          # Audio / Visual / Audio-Visual
                "qtype": qtype,                # Counting, Location, Existential, Comparative, Temporal
                "template": q["question_content"].strip(),
                "templ_values": json.loads(q["templ_values"]),
                "question": fill(q["question_content"], json.loads(q["templ_values"])),
                "answer": q["anser"],          # (sic: the dataset field is spelled 'anser')
                "answer_kind": answer_kind(q["anser"]),
                "selected": q["question_id"] == item["meta"]["question_id"],
            }) + "\n")
    print(f"{len(qa)} questions for {len({q['video_id'] for q in qa})}/{len(items)} videos -> {args.out}")


if __name__ == "__main__":
    main()

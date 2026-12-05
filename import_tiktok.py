"""import_tiktok.py: import the TikTok videos that have human annotations from the framing study.

Reads, READ-ONLY:
  study/study.db     annotations + expert `reference` table (the annotation study)
  annotations.db     the 32-video "Human gold standard" run, and transcripts. study.db has no
                     transcripts; they come from the Gemini two-step run (--transcript-run), so they
                     are model-generated, not human.
For every video with at least one human label and a cached mp4 (study/videos or video_cache):
  - copies the video to   media/tiktok/originals/<video>.mp4
  - splits it into        media/tiktok/<video>/video_muted.mp4 + audio_only.<ext>   (split_media.py)
  - writes one row to     items/tiktok_human.jsonl  with every human label for that video

Annotator names, e-mails and IPs are NOT imported; each annotator appears only as a short hash of
their study code plus their type (pro / amateur / course_student / tutorial).

Usage:
    python import_tiktok.py --study ~/Documents/naslab/annotations/tiktok-framing-poc/study
"""
import argparse
import hashlib
import shutil
import sqlite3
import json
from collections import Counter
from pathlib import Path

from split_media import split

ROOT = Path(__file__).resolve().parent.parent

# label columns copied from the study (annotation-behaviour columns such as events_json are left out)
LABELS = ["rhetoric_genre", "setting", "iyengar_framing",
          "problem_definition_present", "problem_definition_note",
          "cause_attribution_present", "cause_attribution_note",
          "causes_diagnosis_present", "causes_diagnosis_note",
          "moral_judgment_present", "moral_judgment_note",
          "suggested_remedy_present", "suggested_remedy_note",
          "attribution_of_responsibility", "conflict", "economic_consequences", "morality", "human_interest",
          "capacity_resources", "fairness_equality", "legality_constitutionality", "public_safety_security",
          "quality_of_life", "generic_other", "generic_other_note",
          "staged_interview", "mostly_ai", "ineligible", "ineligible_reason"]


# label columns of the human gold run in annotations.db (a different, older schema)
GOLD_LABELS = ["rhetoric_genre", "setting", "iyengar_framing", "problem_definition", "causal_interpretation",
               "moral_judgement", "suggested_remedies", "attribution_of_responsibility", "conflict",
               "economic_consequences", "morality", "human_interest", "fairness_equality",
               "legality_constitutionality", "public_safety_security", "quality_of_life", "capacity_resources",
               "ai_generated"]


def pseudonym(code):
    return hashlib.sha256(code.encode()).hexdigest()[:8]


def clean(row):
    return {k: row[k] for k in LABELS if k in row.keys() and row[k] is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, required=True, help="the study/ folder (study.db + videos/)")
    ap.add_argument("--out", type=Path, default=ROOT / "items/tiktok_human.jsonl")
    ap.add_argument("--media", type=Path, default=ROOT / "media/tiktok")
    ap.add_argument("--annotations-db", type=Path, default=None,
                    help="annotations.db with the human gold run + transcripts (default: next to study/)")
    ap.add_argument("--transcript-run", default="vlm_json_multistep",
                    help="annotations.db run whose transcripts are used (default: vlm_json_multistep)")
    args = ap.parse_args()

    db = sqlite3.connect(f"file:{args.study / 'study.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    ann = db.execute("""select a.*, coalesce(t.type, 'unknown') as annotator_type
                        from annotations a left join annotators t using (code)
                        order by a.video_id, a.created_at""").fetchall()
    ref = {r["video_id"]: r for r in db.execute("select * from reference")}

    manifest = {}
    mpath = args.study / "videos/manifest.csv"
    if mpath.exists():
        import csv
        manifest = {r["video_id"]: r for r in csv.DictReader(open(mpath))}

    # annotations.db (one folder up): the 32-video human gold standard + Gemini-generated transcripts
    gold, transcripts = {}, {}
    adb_path = args.annotations_db or args.study.parent / "annotations.db"
    if adb_path.exists():
        adb = sqlite3.connect(f"file:{adb_path}?mode=ro", uri=True)
        adb.row_factory = sqlite3.Row
        for r in adb.execute("select * from annotations where run_id = 'human'"):
            gold[r["video_id"]] = {k: r[k] for k in r.keys()
                                   if k in GOLD_LABELS and r[k] not in (None, "")}
        for r in adb.execute("select video_id, transcript from annotations where run_id = ? "
                             "and transcript is not null and transcript != ''", (args.transcript_run,)):
            transcripts[r["video_id"]] = r["transcript"]

    by_video = {}
    for r in ann:
        by_video.setdefault(r["video_id"], []).append(r)
    for v in [*ref, *gold]:
        by_video.setdefault(v, [])

    video_dirs = [args.study / "videos", args.study.parent / "video_cache"]
    (args.media / "originals").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for vid in sorted(by_video):
        src = next((d / vid for d in video_dirs if (d / vid).exists()), None)
        if src is None:
            skipped.append(vid)
            continue
        dst = args.media / "originals" / vid
        if not dst.exists():
            shutil.copy2(src, dst)
        parts = split(dst, args.media)

        human = [{"source": r["phase"], "annotator": pseudonym(r["code"]), "annotator_type": r["annotator_type"],
                  "created_at": r["created_at"], **clean(r)} for r in by_video[vid]]
        reference = {"updated_at": ref[vid]["updated_at"], **clean(ref[vid])} if vid in ref else None
        stem = Path(vid).stem                                   # <user>_video<id>_video
        user, _, rest = stem.partition("_video")
        votes = Counter(h["rhetoric_genre"] for h in human if h.get("rhetoric_genre"))
        sources = (["study.db"] if human or reference else []) + (["annotations.db gold"] if vid in gold else [])
        rows.append({
            "dataset": "tiktok", "item_id": rest.removesuffix("_video") or stem, "username": user,
            "label_sources": sources,
            "video": str(dst.resolve()),
            "video_muted": str(Path(parts["video"]).resolve()), "audio_only": str(Path(parts["audio"]).resolve()),
            "transcript": transcripts.get(vid),
            "transcript_source": f"annotations.db run '{args.transcript_run}' (Gemini-generated)"
                                 if vid in transcripts else None,
            "study_role": manifest.get(vid, {}).get("role"),
            "duration_sec": float(manifest[vid]["duration_sec"]) if vid in manifest else None,
            "gold_rhetoric": gold.get(vid, {}).get("rhetoric_genre"),
            "reference_rhetoric": reference.get("rhetoric_genre") if reference else None,
            "human_rhetoric_votes": dict(votes),
            "n_human_annotations": len(human),
            "gold": gold.get(vid),
            "reference": reference,
            "human_annotations": human,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"imported {len(rows)} videos -> {args.out}")
    if skipped:
        print(f"skipped (no cached video): {skipped}")


if __name__ == "__main__":
    main()

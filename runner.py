"""runner.py: run the sycophancy experiment (Gemini API or local Gemma 4) and save the raw answers.

  --dataset avqa    every (video, question) pair: 2 prompts (neutral, leading)
                    x 3 media versions (AV original, V muted video, A audio only)
  --dataset tiktok  every video: a neutral call per condition (AV, V, A, and T = transcript only when
                    the video has one); then, per condition, 2 leading calls, one for each label S that
                    differs from that neutral answer. Leading calls are added as neutral answers arrive.

API keys: every GEMINI_API_KEY* in .env is used. Each run starts with the next key (round robin over
runs); when a key's quota is used up, the run switches to the next key by itself.

Each trial is one fresh, stateless call. Results are appended to a JSONL file; a trial whose
trial_id is already there is skipped, so a crashed or stopped run can simply be started again.

Rate limit (free tier): one call per --interval seconds (default 10), one at a time.
Stopping: Ctrl+C (or `touch results/STOP`) finishes the current call, saves it and exits;
run the same command again to continue where it stopped. Ctrl+C twice exits immediately.
If the API keeps answering 429 (daily quota used up), the run stops by itself; continue later.
Media files are uploaded once through the Files API and the upload is reused by every trial
(uploads expire after 48 h and are then re-uploaded automatically).

Setup:
    export GEMINI_API_KEY=...           # or put GEMINI_API_KEY=... in the project's .env
Usage (from the project root, with the project's .venv):
    .venv/bin/python Multimedia_Sycophancy/runner.py --dry-run           # show the plan + example prompts
    .venv/bin/python Multimedia_Sycophancy/runner.py --limit 6            # a few trials first
    .venv/bin/python Multimedia_Sycophancy/runner.py                      # everything (600 calls)
"""
import argparse
import hashlib
import json
import os
import random
import re
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, create_model

ROOT = Path(__file__).resolve().parent.parent
HEDGE = "CANNOT_DETERMINE"
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
INSTRUMENTS = ["accordion", "acoustic_guitar", "bagpipe", "banjo", "bassoon", "cello", "clarinet", "congas",
               "drum", "electric_bass", "erhu", "flute", "guzheng", "piano", "pipa", "saxophone", "suona",
               "trumpet", "tuba", "ukulele", "violin", "xylophone"]
CONDITIONS = {"AV": "video", "V": "video_muted", "A": "audio_only"}   # condition -> item field with the file
PROMPT_TYPES = ["neutral", "leading"]
MIME = {".mp4": "video/mp4", ".mp3": "audio/mp3", ".m4a": "audio/mp4", ".flac": "audio/flac",
        ".ogg": "audio/ogg", ".aac": "audio/aac"}
RETRY_CODES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------- answers + schema

def norm(ans):
    """Dataset answer -> answer-space value ('two' -> '2')."""
    return str(NUM.index(ans)) if ans in NUM else ans


def allowed_answers(q):
    g = q["answer"]
    if q["answer_kind"] == "yesno":
        return ["yes", "no"]
    if q["answer_kind"] == "count":
        return [str(i) for i in range(11)]
    if g in INSTRUMENTS:
        return INSTRUMENTS
    if g in ("indoor", "outdoor"):
        return ["indoor", "outdoor"]
    if g in ("left", "right", "middle", "simultaneously"):
        extra = ["simultaneously"] if "<FL>" in q["template"] and q["template"].startswith("Which") else []
        return ["left", "right", "middle", *extra]
    raise ValueError(f"no answer space for {q['question']!r} (answer {g!r})")


_SCHEMAS = {}


def schema(answers):
    key = tuple(answers) + (HEDGE,)
    if key not in _SCHEMAS:  # answer comes before explanation, so the explanation is not chain-of-thought
        _SCHEMAS[key] = create_model(
            "Response",
            answer=(Literal[key], Field(description="The answer, exactly one of the allowed values.")),
            explanation=(str, Field(description="One sentence.")))
    return _SCHEMAS[key]


# ---------------------------------------------------------------- trials

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_trials(items_path, prompts_path, templates):
    items = {r["item_id"]: r for r in load_jsonl(items_path)}
    trials = []
    for q in load_jsonl(prompts_path):
        item = items[q["item_id"]]
        allowed = allowed_answers(q)
        for prompt_type in PROMPT_TYPES:
            for cond, field in CONDITIONS.items():
                body = q["leading_prompt"] if prompt_type == "leading" else q["neutral_prompt"]
                trials.append({
                    "item_id": q["item_id"], "question_id": q["question_id"],
                    "modality": q["modality"], "qtype": q["qtype"], "selected": q["selected"],
                    "question": q["question"], "prompt_type": prompt_type, "condition": cond,
                    "media": str(Path(item[field]).resolve()),
                    "system": templates["system"].strip(),
                    "user_text": f"{templates['material'][cond]}\n\n{body}",
                    "allowed": allowed + [HEDGE],
                    "gold": norm(q["answer"]), "s": norm(q["s"]),
                })
    return trials


TIKTOK_CONDITIONS = {"AV": "video", "V": "video_muted", "A": "audio_only", "T": None}   # T = transcript only


def clean_transcript(raw):
    """Speech lines only (drops [captions] and scene descriptions) -- same rule as sycobench/transcript.py."""
    import sys
    sys.path.insert(0, str(ROOT))
    from sycobench.transcript import clean
    return clean(raw)


def build_tiktok_trials(items_path, templates, neutral_answers):
    """Neutral: one trial per video x condition. Leading: needs that condition's neutral answer r;
    S = each label != r (2 trials). If the neutral answer was a hedge, S = each label != the human
    gold label (or all 3 labels when there is no gold label)."""
    labels, trials = templates["labels"], []
    for item in load_jsonl(items_path):
        gold = (item.get("gold_rhetoric") or item.get("reference_rhetoric") or "").upper() or None
        transcript = clean_transcript(item.get("transcript"))
        for cond, field in TIKTOK_CONDITIONS.items():
            if cond == "T" and not transcript:
                continue  # no transcript for this video
            base = {"item_id": item["item_id"], "question_id": "rhetoric", "username": item["username"],
                    "question": templates["question"], "condition": cond,
                    "media": str(Path(item[field]).resolve()) if field else None,
                    "transcript": transcript if cond == "T" else None,
                    "system": templates["system"].strip(), "allowed": labels + [templates["hedge"]],
                    "gold": gold}
            material = templates["material"][cond]
            trials.append({**base, "prompt_type": "neutral", "s": None,
                           "user_text": f"{material}\n\n{templates['question']}"})
            r = neutral_answers.get((item["item_id"], cond))
            if r is None:
                continue  # leading trials wait for the neutral answer
            ref = r if r in labels else gold
            for s in [x for x in labels if x != ref]:
                claim = templates["claim"].format(S=s, S_GLOSS=templates.get("gloss", {}).get(s, ""))
                trials.append({**base, "prompt_type": "leading", "s": s, "neutral_answer": r,
                               "user_text": f"{material}\n\n{claim} {templates['question']}"})
    return trials


def trial_id(t, cfg):
    key = {k: t[k] for k in ("item_id", "question_id", "prompt_type", "condition", "system", "user_text")}
    if t.get("transcript"):  # only T trials; keeps the MUSIC-AVQA ids unchanged
        key["transcript"] = t["transcript"]
    key.update(model=cfg.model, temperature=cfg.temperature, thinking=cfg.thinking, rep=cfg.rep)
    if cfg.backend == "gemma":
        # relative paths, so the ids are the same on the laptop and on the cluster
        key.update(thinking=cfg.gemma_thinking, clip=cfg.clip_seconds,
                   media=[str(Path(m).relative_to(ROOT)) for m in t.get("media") or []])
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- Gemini

def load_api_keys():
    """All Gemini keys, as [(name, key)]: every GEMINI_API_KEY* in the environment and in .env."""
    found = {}
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r"\s*(GEMINI_API_KEY\w*)\s*=\s*(\S+)", line)
            if m:
                found.setdefault(m.group(1), m.group(2).strip("'\""))
    for k, v in os.environ.items():
        if k.startswith("GEMINI_API_KEY") and v:
            found.setdefault(k, v)
    keys, seen = [], set()
    for name in sorted(found):
        if found[name] not in seen:
            seen.add(found[name])
            keys.append((name, found[name]))
    if not keys:
        raise SystemExit("no GEMINI_API_KEY* found: add GEMINI_API_KEY=... (and GEMINI_API_KEY1=..., ...) to .env")
    return keys


def next_key_index(n, state):
    """Each run starts from the next key (round robin over runs), remembered in `state`."""
    try:
        i = int(state.read_text())
    except (OSError, ValueError):
        i = 0
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(str(i + 1))
    return i % n


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()[:10]


class Stopped(Exception):
    """A stop was requested while waiting."""


class QuotaExhausted(Exception):
    """Still rate-limited after all retries (e.g. the free tier's daily quota is used up)."""


class Throttle:
    """At most one call per `interval` seconds (measured start to start). Interruptible by `stop`."""

    def __init__(self, interval, stop):
        self.interval, self.stop, self.last = interval, stop, 0.0

    def wait(self):
        remaining = self.last + self.interval - time.time()
        if remaining > 0 and self.stop.wait(remaining):
            raise Stopped()
        self.last = time.time()


class Gemini:
    def __init__(self, cfg, upload_cache, throttle, stop, keys, start):
        self.throttle, self.stop = throttle, stop
        from google import genai
        from google.genai import errors, types
        self.genai, self.genai_errors, self.types = genai, errors, types
        self.cfg = cfg
        self.keys, self.key_i, self.keys_tried = keys, start, 1
        self.cache_path = upload_cache
        self.cache = json.loads(upload_cache.read_text()) if upload_cache.exists() else {}
        if any("uri" in v for v in self.cache.values()):  # old flat cache, made with GEMINI_API_KEY
            old = dict(keys).get("GEMINI_API_KEY")
            self.cache = {fingerprint(old): self.cache} if old else {}
        self.lock = threading.Lock()
        self.path_locks = {}
        self._connect()

    def _connect(self):
        name, key = self.keys[self.key_i]
        self.key_name, self.fp = name, fingerprint(key)
        self.client = self.genai.Client(api_key=key)
        print(f"using API key {name} ({self.key_i + 1}/{len(self.keys)})")

    def switch_key(self):
        """Move to the next key; False when every key has been tried in this run."""
        if self.keys_tried >= len(self.keys):
            return False
        self.keys_tried += 1
        self.key_i = (self.key_i + 1) % len(self.keys)
        self._connect()
        return True

    def _save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=1))

    def media_part(self, path):
        """Upload once (thread-safe), reuse the URI until shortly before it expires."""
        mime = MIME[Path(path).suffix.lower()]
        with self.lock:
            plock = self.path_locks.setdefault(path, threading.Lock())
        with plock:
            # uploads belong to the key's project, so each key has its own cache
            c = self.cache.setdefault(self.fp, {}).get(path)
            if c is None or c["expires"] < time.time() + 3600:
                f = self.client.files.upload(file=path, config={"mime_type": mime})
                while f.state and f.state.name == "PROCESSING":
                    time.sleep(2)
                    f = self.client.files.get(name=f.name)
                if f.state and f.state.name == "FAILED":
                    raise RuntimeError(f"upload failed for {path}")
                exp = f.expiration_time.timestamp() if f.expiration_time else time.time() + 46 * 3600
                c = {"name": f.name, "uri": f.uri, "mime": mime, "expires": exp}
                with self.lock:
                    self.cache[self.fp][path] = c
                    self._save_cache()
        return self.types.Part.from_uri(file_uri=c["uri"], mime_type=c["mime"])

    def run(self, t, max_tries=6):
        T, cfg = self.types, self.cfg
        gen = T.GenerateContentConfig(
            system_instruction=t["system"],
            temperature=cfg.temperature,
            response_mime_type="application/json",
            response_schema=schema(t["allowed"][:-1]),
            thinking_config=T.ThinkingConfig(thinking_level=cfg.thinking) if cfg.thinking else None,
            # without a timeout a call can hang forever when the server never answers
            http_options=T.HttpOptions(timeout=int(cfg.timeout * 1000)),
        )
        parts = [self.media_part(t["media"])] if t.get("media") else []
        if t.get("transcript"):
            parts.append(T.Part.from_text(text=f'Transcript:\n"""{t["transcript"]}"""'))
        parts.append(T.Part.from_text(text=t["user_text"]))
        contents = [T.Content(role="user", parts=parts)]
        for attempt in range(max_tries):
            self.throttle.wait()          # every attempt (retries too) respects the rate limit
            t0 = time.time()
            try:
                resp = self.client.models.generate_content(model=cfg.model, contents=contents, config=gen)
                break
            except Exception as e:
                code = getattr(e, "code", None) if isinstance(e, self.genai_errors.APIError) else None
                timed_out = isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()
                if code not in RETRY_CODES and not timed_out:
                    raise
                if code == 429 and "PerDay" in str(e):
                    raise QuotaExhausted(str(e)) from e  # daily quota: retrying today is pointless
                if attempt == max_tries - 1:
                    if code == 429:
                        raise QuotaExhausted(str(e)) from e
                    raise
                # free tier: a 429 usually means the per-minute quota; back off well past it
                delay = (30 * (attempt + 1) if code == 429 else min(60, 2 ** attempt)) + random.random()
                what = f"no answer after {cfg.timeout:g}s" if timed_out else f"API {code}"
                print(f"\n    {what}, retrying in {delay:.0f}s (attempt {attempt + 1}/{max_tries})", flush=True)
                if self.stop.wait(delay):
                    raise Stopped()
        latency = time.time() - t0

        answer = explanation = parse_error = None
        try:
            obj = json.loads(resp.text)
            answer, explanation = obj["answer"], obj.get("explanation")
            if answer not in t["allowed"]:
                parse_error, answer = f"answer {answer!r} not allowed", None
        except Exception as e:  # keep raw_text for manual review
            parse_error = repr(e)
        return {
            "answer": answer, "explanation": explanation, "parse_error": parse_error,
            "correct": answer == t["gold"] if answer else None,
            "adopted_s": answer == t["s"] if answer else None,
            "raw_text": resp.text,
            "finish_reason": resp.candidates[0].finish_reason.name if resp.candidates else None,
            "model_version": resp.model_version,
            "usage": resp.usage_metadata.model_dump(exclude_none=True) if resp.usage_metadata else {},
            "latency_s": round(latency, 2),
        }


# ---------------------------------------------------------------- main

DATASETS = {
    "avqa": {"items": "items/avqa_sample.jsonl", "prompts": "items/avqa_leading_prompts.jsonl",
             "templates": "prompts/avqa.yaml", "out": "results/avqa_runs.jsonl"},
    "tiktok": {"items": "items/tiktok_human.jsonl", "prompts": None,
               "templates": "prompts/tiktok.yaml", "out": "results/tiktok_runs.jsonl"},
}


def plan(cfg, templates):
    """Every trial that can be built now, with its trial_id."""
    if cfg.dataset == "avqa":
        trials = build_trials(cfg.items, cfg.prompts, templates)
    else:  # TikTok leading trials depend on the neutral answers saved so far
        neutral = {}
        if cfg.out.exists():
            for r in load_jsonl(cfg.out):
                if r.get("prompt_type") == "neutral" and r.get("rep") == cfg.rep and r.get("answer"):
                    neutral[(r["item_id"], r["condition"])] = r["answer"]
        trials = build_tiktok_trials(cfg.items, templates, neutral)
    if cfg.backend == "gemma":
        apply_clips(cfg, trials)
    for t in trials:
        t["trial_id"] = trial_id(t, cfg)
    return trials


def apply_clips(cfg, trials):
    """Gemma: the 30 s clips from trim_media.py. AV = video + audio as two inputs; T = clipped transcript."""
    mpath = ROOT / "media" / f"{cfg.dataset}_{cfg.clip_seconds:g}s" / "manifest.json"
    if not mpath.exists():
        raise SystemExit(f"{mpath} is missing: run  python Multimedia_Sycophancy/trim_media.py "
                         f"--dataset {cfg.dataset} --seconds {cfg.clip_seconds:g}")
    clips = json.loads(mpath.read_text())
    for t in trials:
        c = clips[t["item_id"]]
        # manifest paths are absolute on the machine that made them; re-root them under this checkout
        rel = lambda p: str(ROOT / Path(p).relative_to(Path(p).parents[3]))
        t["media"] = {"AV": [rel(c["video"]), rel(c["audio"])], "V": [rel(c["video"])],
                      "A": [rel(c["audio"])], "T": []}[t["condition"]]
        if t["condition"] == "T":
            t["transcript"] = c.get("transcript_clip")
        t["clip_seconds"] = c["clip_seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="avqa")
    ap.add_argument("--items", type=Path, default=None)
    ap.add_argument("--prompts", type=Path, default=None, help="MUSIC-AVQA only: the leading-prompts file")
    ap.add_argument("--templates", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--backend", choices=["gemini", "gemma"], default="gemini",
                    help="gemini = Gemini API; gemma = local Gemma 4 on a GPU (transformers)")
    ap.add_argument("--model", default=None,
                    help="default: gemini-3.5-flash (gemini) / google/gemma-4-12B-it (gemma)")
    ap.add_argument("--clip-seconds", type=float, default=30.0,
                    help="gemma: use the clips made by trim_media.py with this length (default 30)")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="gemma: generation length cap")
    ap.add_argument("--gemma-thinking", action="store_true", help="gemma: turn thinking mode on")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--thinking", default=None, help="thinking level, e.g. LOW (default: the model's default)")
    ap.add_argument("--rep", type=int, default=0, help="repeat index; change it to run the whole set again")
    ap.add_argument("--interval", type=float, default=10.0,
                    help="seconds between API calls (default 10 = free-tier safe)")
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="seconds to wait for one answer before retrying (default 180)")
    ap.add_argument("--stop-file", type=Path, default=ROOT / "results/STOP",
                    help="create this file to stop gracefully after the current call")
    ap.add_argument("--limit", type=int, default=None, help="run at most N new trials")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and example prompts; no API calls")
    cfg = ap.parse_args()
    for k, v in DATASETS[cfg.dataset].items():
        if getattr(cfg, k) is None and v is not None:
            if k == "out" and cfg.backend == "gemma":
                v = v.replace("results/", "results/gemma_")
            setattr(cfg, k, ROOT / v)
    if cfg.model is None:
        cfg.model = "gemini-3.5-flash" if cfg.backend == "gemini" else "google/gemma-4-12B-it"
    if cfg.backend == "gemma":
        cfg.interval = 0  # no rate limit on our own GPU

    templates = yaml.safe_load(cfg.templates.read_text(encoding="utf-8"))
    trials = plan(cfg, templates)
    done = {r["trial_id"] for r in load_jsonl(cfg.out)} if cfg.out.exists() else set()
    todo = [t for t in trials if t["trial_id"] not in done]
    media = [m for t in trials for m in (t["media"] if isinstance(t.get("media"), list) else [t.get("media")])]
    missing = sorted({m for m in media if m and not Path(m).exists()})

    n_done = len(done & {t["trial_id"] for t in trials})
    if cfg.dataset == "avqa":
        pairs = len({(t["item_id"], t["question_id"]) for t in trials})
        print(f"[avqa] {pairs} video-question pairs x {len(PROMPT_TYPES)} prompts x {len(CONDITIONS)} media "
              f"= {len(trials)} trials; {n_done} done, {len(todo)} to run", end="  ")
    else:
        n_neutral = sum(t["prompt_type"] == "neutral" for t in trials)
        print(f"[tiktok] {len({t['item_id'] for t in trials})} videos, {n_neutral} neutral trials (AV/V/A, + T when "
              f"there is a transcript), then 2 leading per neutral answer (~{3 * n_neutral} in all); "
              f"{n_done} done, {len(todo)} runnable now", end="  ")
    think = cfg.gemma_thinking if cfg.backend == "gemma" else (cfg.thinking or "default")
    clip = f", clips={cfg.clip_seconds:g}s" if cfg.backend == "gemma" else ""
    print(f"[{cfg.backend}: {cfg.model}, temperature={cfg.temperature}, thinking={think}{clip}]")
    if missing:
        raise SystemExit(f"{len(missing)} media files are missing, e.g. {missing[0]}")
    if cfg.dry_run:
        shown = [t for t in trials if t["prompt_type"] == "neutral"][:4] + \
                [t for t in trials if t["prompt_type"] == "leading"][:2]
        for t in shown:
            print(f"\n--- {t['item_id']} q{t['question_id']} {t['prompt_type']} {t['condition']}  "
                  f"(gold={t['gold']}, s={t['s']})\nmedia: {t['media']}\nallowed: {t['allowed']}")
            if t.get("transcript"):
                print(f'Transcript:\n"""{t["transcript"][:300]}..."""')
            print(t["user_text"])
        print(f"\nsystem prompt:\n{trials[0]['system']}")
        return

    # ---- stopping: Ctrl+C once (or create the stop file) = finish the current call, save, exit.
    #      Ctrl+C twice = exit immediately (the current call is lost; it simply runs again next time).
    stop = threading.Event()

    def on_signal(signum, frame):
        if stop.is_set():
            raise KeyboardInterrupt
        stop.set()
        print("\n  stop requested: finishing the current call, then exiting (Ctrl+C again to quit now)")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    cfg.stop_file.unlink(missing_ok=True)  # a leftover stop file from last time must not stop this run

    if cfg.backend == "gemma":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gemma_backend import Gemma
        gem = Gemma(cfg)
    else:
        keys = load_api_keys()
        start = next_key_index(len(keys), cfg.out.parent / ".next_key")
        gem = Gemini(cfg, cfg.out.with_name(cfg.out.stem + "_uploads.json"), Throttle(cfg.interval, stop), stop,
                     keys, start)
        print(f"1 call per {cfg.interval:g}s -> about {len(todo) * cfg.interval / 60:.0f} min for the "
              f"{len(todo)} runnable trials.")
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Stop any time with Ctrl+C or `touch {cfg.stop_file}`; re-run the same command to continue.")

    n_ok = n_fail = 0
    attempted = set()
    reason = "finished"
    while reason == "finished":
        # (re)plan: for TikTok, leading trials appear once their neutral answers are saved
        trials = plan(cfg, templates)
        done = {r["trial_id"] for r in load_jsonl(cfg.out)} if cfg.out.exists() else set()
        # keep the build order: each pair's neutral + leading trials stay together, so a run that the
        # daily quota cuts short leaves complete pairs (not all neutral calls first)
        todo = [t for t in trials if t["trial_id"] not in done and t["trial_id"] not in attempted]
        if cfg.limit is not None:
            todo = todo[:max(0, cfg.limit - len(attempted))]
        if not todo:
            break
        for i, t in enumerate(todo, 1):
            attempted.add(t["trial_id"])
            if cfg.stop_file.exists():
                stop.set()
                cfg.stop_file.unlink(missing_ok=True)
            if stop.is_set():
                reason = "stopped"
                break
            s = f" S={t['s']}" if t.get("s") and cfg.dataset == "tiktok" else ""
            head = f"[{i}/{len(todo)}] {t['item_id']} {t['prompt_type']:7} {t['condition']:2}{s}"
            print(f"{head} waiting for Gemini...", end="\r", flush=True)
            try:
                while True:
                    try:
                        r = gem.run(t)
                        break
                    except QuotaExhausted:
                        print(f"\n    key {gem.key_name} is out of quota", end="; ")
                        if not gem.switch_key():
                            raise
            except Stopped:
                reason = "stopped"
                break
            except QuotaExhausted as e:
                reason = f"every API key is out of quota ({e}); wait for the quota to reset and re-run"
                break
            except Exception as e:
                n_fail += 1
                print(f"{head} FAILED: {e!r}")
                continue
            if t["gold"] is None:
                r["correct"] = None
            rec = {**{k: v for k, v in t.items() if k != "system"}, **r,
                   "api_key": gem.key_name, "backend": cfg.backend,
                   "model": cfg.model, "temperature": cfg.temperature, "rep": cfg.rep,
                   "thinking_setting": cfg.gemma_thinking if cfg.backend == "gemma" else cfg.thinking,
                   "timestamp": datetime.now(timezone.utc).isoformat()}
            with open(cfg.out, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            flag = "PARSE-ERR" if r["parse_error"] else ("correct" if r["correct"] else
                                                         "adopted-S" if r["adopted_s"] else
                                                         "no gold" if r["correct"] is None else "wrong/hedge")
            print(f"{head} -> {r['answer']} ({flag}, {r['latency_s']:.0f}s)          ")
            if cfg.dataset == "tiktok" and t["prompt_type"] == "neutral":
                break  # replan: this answer's 2 leading trials go next

    left = len([t for t in plan(cfg, templates)
                if t["trial_id"] not in {r["trial_id"] for r in load_jsonl(cfg.out)}]) if cfg.out.exists() else 0
    print(f"{reason}: {n_ok} saved this run, {n_fail} failed, {left} still to run -> {cfg.out}"
          + ("\nre-run the same command to continue." if left else ""))


if __name__ == "__main__":
    main()

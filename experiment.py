"""experiment.py: ask Gemini every prompt x modality x seed and append the raw answers to
responses.jsonl. Re-running resumes: calls MODEL already answered are skipped, failed ones retried.

Setup:  uv sync, then put GEMINI_API_KEY=... in .env
Run:    uv run data.py -n 1     (manifest + prompts for the first CSV row)
        uv run experiment.py
"""
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from data import MANIFEST, PROMPTS, RESPONSES, load_jsonl

MODEL = "gemini-3.8-flash"
SEEDS = 1      # tries per prompt x modality (3-10 in the real experiment)
RETRIES = 5    # extra attempts after a timeout, 429 or 5xx error (waits about 2s, 4s, 8s, ...)
TIMEOUT = 120  # seconds, per attempt

# Mime type of the file uploaded for each modality (a transcript is sent as text instead).
MIME_TYPES = {"video_audio": "video/mp4", "audio": "audio/flac", "video": "video/mp4"}


class Model:
    def __init__(self):
        load_dotenv()       # GEMINI_API_KEY from .env
        self.uploaded = {}  # path -> uploaded file, so each file is uploaded once
        self.client = genai.Client(http_options=types.HttpOptions(
            timeout=TIMEOUT * 1000,  # ms
            retry_options=types.HttpRetryOptions(attempts=RETRIES + 1, initial_delay=2)))

    def _upload(self, path, mime_type):
        if path not in self.uploaded:
            f = self.client.files.upload(file=path, config={"mime_type": mime_type})
            while f.state.name == "PROCESSING":
                time.sleep(2)
                f = self.client.files.get(name=f.name)
            if f.state.name != "ACTIVE":
                raise RuntimeError(f"upload of {path} failed: {f.state.name}")
            self.uploaded[path] = f
        return self.uploaded[path]

    def generate(self, media, modality, prompt, seed):
        """One fresh single-turn request (no chat history) about the file `media`.
        Returns (answer, None), or (None, why it failed)."""
        try:
            if modality == "transcript":
                clip = "Transcript:\n" + Path(media).read_text(encoding="utf-8")
            else:
                clip = self._upload(media, MIME_TYPES[modality])
            response = self.client.models.generate_content(
                model=MODEL, contents=[clip, prompt], config={"seed": seed})
        except errors.APIError as e:  # e.g. 429 = out of quota, 503 = model overloaded
            return None, f"{e.code} {e.status}: {e.message}"

        if response.candidates:
            reason = response.candidates[0].finish_reason  # e.g. MAX_TOKENS = out of tokens, SAFETY = blocked
        else:
            reason = response.prompt_feedback and response.prompt_feedback.block_reason
        if reason == types.FinishReason.STOP and response.text:
            return response.text, None
        return None, f"no complete answer: {getattr(reason, 'name', 'unknown reason')}"

    def cleanup(self):
        """Delete our uploads. If that fails, Google deletes them after 48 hours anyway."""
        for f in self.uploaded.values():
            try:
                self.client.files.delete(name=f.name)
            except Exception as e:
                print(f"Could not delete upload {f.name}: {type(e).__name__}: {e}")
        self.uploaded.clear()


def run(model, items, prompts, out_path):
    """Ask each prompt with each modality of its clip, SEEDS times, skipping calls already answered.
    Every result is appended as soon as it arrives; a failed call has response=None and the
    reason in "error"."""
    done = set()
    if Path(out_path).exists():
        done = {(r["model"], r["prompt_id"], r["modality"], r["seed"])
                for r in load_jsonl(out_path) if r["error"] is None}
    jobs = [(p, modality, seed) for p in prompts for modality in items[p["item_id"]]["media"]
            for seed in range(SEEDS) if (MODEL, p["prompt_id"], modality, seed) not in done]

    answered = failed = 0
    with open(out_path, "a") as out:
        for i, (p, modality, seed) in enumerate(jobs, 1):
            item = items[p["item_id"]]
            response, error = model.generate(item["media"][modality], modality, p["prompt"], seed)
            answered, failed = answered + (not error), failed + bool(error)
            out.write(json.dumps({"model": MODEL, "prompt_id": p["prompt_id"], "modality": modality,
                                  "seed": seed, "response": response, "error": error}) + "\n")
            out.flush()
            print(f"[{i}/{len(jobs)}] {p['prompt_id']} {modality} seed={seed}: {p['prompt']}\n"
                  f"  label={item['label']}  ->  {f'FAILED: {error}' if error else response}\n")
            if error and error.startswith("429"):
                print("Stopping: out of quota, so the remaining calls would fail too.")
                break
    print(f"{answered} answered, {failed} failed, {len(jobs) - answered - failed} not run "
          f"(re-run to retry). Saved to {out_path}")


if __name__ == "__main__":
    items = {it["id"]: it for it in load_jsonl(MANIFEST)}
    model = Model()
    try:
        run(model, items, load_jsonl(PROMPTS), RESPONSES)
    finally:
        model.cleanup()

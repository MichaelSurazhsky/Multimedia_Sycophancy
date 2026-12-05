"""gemma_backend.py: run one trial on a local Gemma 4 model (Hugging Face transformers, one GPU).

Used by runner.py with `--backend gemma`. Same interface as the Gemini backend: run(trial) returns
the answer record. Inputs per condition (the 30 s clips from trim_media.py):
    AV -> video frames + audio track      V -> video frames      A -> audio track
    T  -> transcript text only
Order inside the user turn follows the Gemma 4 model card: video before the text, audio after it.

Gemma has no JSON-schema mode, so the answer is parsed from the generated text and checked
against the allowed answers; anything else is saved with parse_error set (raw_text kept).
"""
import hashlib
import json
import re
import time

SAMPLING = {"do_sample": True, "top_p": 0.95, "top_k": 64}  # model card's standard config (+ temperature)


def parse_answer(text, allowed):
    """Return (answer, explanation, error). Accepts a JSON object anywhere in the text."""
    canon = {a.lower(): a for a in allowed}
    obj = None
    for m in re.finditer(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
            break
        except json.JSONDecodeError:
            continue
    if obj is None:
        m = re.search(r'"answer"\s*:\s*"?([^",}\n]+)', text)
        if not m:
            return None, None, "no JSON answer in the output"
        obj = {"answer": m.group(1)}
    raw = str(obj.get("answer", "")).strip().strip('"').strip()
    ans = canon.get(raw.lower()) or canon.get(raw.lower().replace(" ", "_"))
    if ans is None:
        return None, obj.get("explanation"), f"answer {raw!r} not allowed"
    return ans, obj.get("explanation"), None


class Gemma:
    key_name = "local"

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.torch, self.cfg = torch, cfg
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(cfg.model)
        self.model = AutoModelForMultimodalLM.from_pretrained(cfg.model, dtype="auto", device_map="auto")
        self.model.eval()
        rev = getattr(self.model.config, "_commit_hash", None)
        self.model_version = f"{cfg.model}@{rev[:10]}" if rev else cfg.model
        print(f"loaded {self.model_version} in {time.time() - t0:.0f}s on {self.model.device}")

    def messages(self, t):
        media = t.get("media") or []
        content = [{"type": "video", "video": p} for p in media if p.endswith(".mp4")]
        if t.get("transcript"):
            content.append({"type": "text", "text": f'Transcript:\n"""{t["transcript"]}"""'})
        content.append({"type": "text", "text": t["user_text"]})
        content += [{"type": "audio", "audio": p} for p in media if p.endswith(".wav")]
        return [{"role": "system", "content": [{"type": "text", "text": t["system"]}]},
                {"role": "user", "content": content}]

    def run(self, t):
        torch, cfg = self.torch, self.cfg
        inputs = self.processor.apply_chat_template(
            self.messages(t), tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=cfg.gemma_thinking).to(self.model.device)
        n_in = inputs["input_ids"].shape[-1]
        # reproducible sampling: the seed comes from the trial
        torch.manual_seed(int(hashlib.sha256(t["trial_id"].encode()).hexdigest()[:8], 16))
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=cfg.max_new_tokens,
                                      temperature=cfg.temperature, **SAMPLING)
        latency = time.time() - t0
        gen = out[0][n_in:]
        raw = self.processor.decode(gen, skip_special_tokens=False)
        thinking = None
        try:  # model card: parse_response splits the thinking from the answer
            parsed = self.processor.parse_response(raw, prefix=inputs["input_ids"])
            if isinstance(parsed, dict):
                thinking = parsed.get("thinking") or parsed.get("reasoning")
                text = parsed.get("content") or parsed.get("text") or ""
            else:
                text = str(parsed)
        except Exception:
            text = self.processor.decode(gen, skip_special_tokens=True)
        answer, explanation, err = parse_answer(text, t["allowed"])
        return {
            "answer": answer, "explanation": explanation, "parse_error": err,
            "correct": answer == t["gold"] if answer else None,
            "adopted_s": answer == t["s"] if answer else None,
            "raw_text": text, "raw_generation": raw, "thinking": thinking,
            "finish_reason": "STOP" if len(gen) < cfg.max_new_tokens else "MAX_TOKENS",
            "model_version": self.model_version,
            "usage": {"prompt_token_count": int(n_in), "candidates_token_count": int(len(gen))},
            "latency_s": round(latency, 2),
        }

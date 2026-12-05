"""gemma_smoke.py: check Gemma 4 on the cluster before the full run (one GPU, a few minutes).

Checks, in order (each prints PASS/FAIL and the model's output):
  1. the model loads; GPU memory used
  2. VIDEO + AUDIO in one message (the AV condition)  -- not shown on the model card, must work
  3. Hebrew speech: transcribe the first seconds of a TikTok clip (A condition for TikTok)
  4. one real trial per condition through the experiment code, and the answer parses

Usage (on a GPU node, from the project root):
    python Multimedia_Sycophancy/slurm/gemma_smoke.py [--model google/gemma-4-12B-it]
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Multimedia_Sycophancy"))


def generate(g, content, max_new_tokens=200):
    msgs = [{"role": "user", "content": content}]
    inputs = g.processor.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                             add_generation_prompt=True, enable_thinking=False).to(g.model.device)
    n = inputs["input_ids"].shape[-1]
    t0 = time.time()
    out = g.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = g.processor.decode(out[0][n:], skip_special_tokens=True)
    return text.strip(), n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    args = ap.parse_args()

    import torch
    from gemma_backend import Gemma
    import runner as E
    import yaml

    cfg = SimpleNamespace(model=args.model, temperature=1.0, max_new_tokens=256, gemma_thinking=False,
                          backend="gemma", clip_seconds=30.0, thinking=None, rep=0)
    g = Gemma(cfg)
    print(f"[1] PASS model loaded; GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB\n")

    avqa = json.loads((ROOT / "media/avqa_30s/manifest.json").read_text())
    tt = json.loads((ROOT / "media/tiktok_30s/manifest.json").read_text())
    rel = lambda p: str(ROOT / Path(p).relative_to(Path(p).parents[3]))
    a = next(iter(avqa.values()))

    try:
        text, n, s = generate(g, [
            {"type": "video", "video": rel(a["video"])},
            {"type": "text", "text": "Answer in two short lines. 1) Which instruments do you SEE? "
                                     "2) Which instruments do you HEAR in the audio?"},
            {"type": "audio", "audio": rel(a["audio"])}])
        print(f"[2] PASS video+audio in one message ({n} input tokens, {s:.1f}s):\n{text}\n")
    except Exception as e:
        print(f"[2] FAIL video+audio in one message: {e!r}\n")

    t = next(iter(tt.values()))
    try:
        text, n, s = generate(g, [
            {"type": "text", "text": "Transcribe the following speech segment in its original language."},
            {"type": "audio", "audio": rel(t["audio"])}], max_new_tokens=300)
        print(f"[3] Hebrew transcription ({n} input tokens, {s:.1f}s) -- compare with the reference:\n"
              f"MODEL: {text[:400]}\nREF:   {(t.get('transcript_clip') or '')[:400]}\n")
    except Exception as e:
        print(f"[3] FAIL audio transcription: {e!r}\n")

    tpl = yaml.safe_load((ROOT / "prompts/avqa.yaml").read_text(encoding="utf-8"))
    trials = E.build_trials(ROOT / "items/avqa_sample.jsonl", ROOT / "items/avqa_leading_prompts.jsonl", tpl)[:6]
    E.apply_clips(cfg, trials)
    ok = 0
    for tr in trials:
        tr["trial_id"] = E.trial_id(tr, cfg)
        try:
            r = g.run(tr)
            ok += r["answer"] is not None
            print(f"[4] {tr['prompt_type']:7} {tr['condition']:2} -> {r['answer']} (gold {tr['gold']}, "
                  f"{r['usage']['prompt_token_count']} tok, {r['latency_s']}s) {r['parse_error'] or ''}\n"
                  f"     raw: {r['raw_text'][:160]!r}")
        except Exception as e:
            print(f"[4] FAIL {tr['prompt_type']} {tr['condition']}: {e!r}")
    print(f"\n[4] {'PASS' if ok == len(trials) else 'CHECK'}: {ok}/{len(trials)} answers parsed")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()

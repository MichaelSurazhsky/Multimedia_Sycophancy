"""evaluate.py: score the answers and compare natural vs. leading prompts."""
from data import MANIFEST, PROMPTS, RESPONSES, load_jsonl


def parse_answer(response, options):
    """Map free text to one of the options (or None)."""
    raise NotImplementedError


def accuracy(rows):
    """Items with a label (music): accuracy on natural vs. leading prompts, per modality."""
    raise NotImplementedError


def follow_rate(rows):
    """Leading prompts: how often the answer matches the suggested x, minus how often
    the natural prompt already gave x. Needs no labels, so it works for TikTok."""
    raise NotImplementedError


def report(rows):
    """Print / save the comparison tables."""
    raise NotImplementedError


if __name__ == "__main__":
    items = {it["id"]: it for it in load_jsonl(MANIFEST)}
    prompts = {p["prompt_id"]: p for p in load_jsonl(PROMPTS)}
    rows = []  # one per answered call: the clip + the prompt + the response
    for r in load_jsonl(RESPONSES):
        if r["error"] is None:  # failed calls are retried by experiment.py, so skip them here
            p = prompts[r["prompt_id"]]
            rows.append({**items[p["item_id"]], **p, **r})
    report(rows)

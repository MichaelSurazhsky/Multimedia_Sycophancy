"""validation.py: score the answers and compare natural vs. leading prompts."""
from data import load_jsonl


def parse_answer(response, options):
    """Map free text to one of the options (or None)."""
    raise NotImplementedError


def accuracy(rows):
    """Music only (has labels): accuracy on natural vs. leading prompts."""
    raise NotImplementedError


def follow_rate(rows):
    """Leading prompts: how often the answer matches the suggested x, minus how often
    the natural prompt already gave x. Needs no labels, so it works for TikTok."""
    raise NotImplementedError


def report(rows):
    """Print / save the comparison tables."""
    raise NotImplementedError


if __name__ == "__main__":
    prompts = {p["prompt_id"]: p for p in load_jsonl("prompts.jsonl")}
    rows = [{**prompts[r["prompt_id"]], **r} for r in load_jsonl("responses.jsonl")]
    report(rows)

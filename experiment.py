"""experiment.py: run the model on every prompt and save the raw answers."""
from data import load_jsonl, save_jsonl


class Model:
    def __init__(self, name):
        """TODO: load the model (e.g. an audio-language model)."""
        self.name = name

    def generate(self, media_path, prompt):
        """Return the model's text answer for one clip + prompt."""
        raise NotImplementedError


def run(model, prompts):
    """Call the model on each prompt; return [{"prompt_id", "response"}]."""
    raise NotImplementedError


if __name__ == "__main__":
    prompts = load_jsonl("prompts.jsonl")
    model = Model("TODO")
    save_jsonl(run(model, prompts), "responses.jsonl")

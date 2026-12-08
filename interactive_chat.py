"""
Weird AI — interactive parody generator.

Loads Qwen3 0.6B base, prompts for a topic, generates 4 candidates
via best-of-N, evaluates them, and prints the best one.

Run:
    python chat.py
"""

from functools import partial

import torch

from reasoning_from_scratch.ch02 import get_device
from reasoning_from_scratch.ch03 import load_model_and_tokenizer
from reasoning_from_scratch.ch04 import top_p_filter
from reasoning_from_scratch.qwen3 import KVCache

from weird_ai.evaluate import evaluate_parody
from weird_ai.generator import generate_best


NUM_CANDIDATES = 4
TEMPERATURE = 0.9
TOP_P = 0.9
MAX_NEW_TOKENS = 256
LINE_COUNT = 8


FEW_SHOT_EXAMPLE = """Write a 4-line emo parody song about a car.

I drive into the night
The engine burns so bright
I grip the wheel and cry
This car will be my lullaby

"""


def build_prompt(topic: str, line_count: int = LINE_COUNT) -> str:
    return (
        f"{FEW_SHOT_EXAMPLE}"
        f"Now write a {line_count}-line parody song about {topic}.\n\n"
    )


def make_generation_func(model, tokenizer, device):
    def _generate(prompt, temperature=1.0, top_p=None,
                  max_new_tokens=MAX_NEW_TOKENS, **_):
        input_ids = torch.tensor(
            tokenizer.encode(prompt), device=device
        ).unsqueeze(0)
        cache = KVCache(n_layers=model.cfg["n_layers"])
        model.reset_kv_cache()
        logits = model(input_ids, cache=cache)[:, -1]

        gen_ids = []
        for _ in range(max_new_tokens):
            if temperature and temperature != 1.0:
                logits = logits / temperature
            probas = torch.softmax(logits, dim=-1)
            if top_p is not None and top_p < 1.0:
                probas = top_p_filter(probas, top_p)
            next_id = torch.multinomial(probas.cpu(), num_samples=1).to(device)
            gen_ids.append(next_id.item())
            if next_id.item() == tokenizer.eos_token_id:
                break
            logits = model(next_id, cache=cache)[:, -1]

        return tokenizer.decode(gen_ids)
    return _generate


def clean_output(text: str) -> str:
    """Strip special tokens and any leading preamble."""
    for tok in ("<|endoftext|>", "<|im_end|>", "<|im_start|>",
                "<|endofprompt|>"):
        text = text.replace(tok, "")
    lines = text.splitlines()
    preamble = ("here is", "here's", "sure,", "okay,", "below is",
                "this is", "certainly")
    while lines and lines[0].strip().lower().startswith(preamble):
        lines.pop(0)
    return "\n".join(lines).strip()


def main():
    device = get_device()

    print("Loading the model in")
    model, tokenizer = load_model_and_tokenizer(
        which_model="base", device=device, use_compile=False
    )
    model.eval()

    gen_func = make_generation_func(model, tokenizer, device)
    eval_func = partial(evaluate_parody, target_line_count=LINE_COUNT)

    print()
    print("weird ai IS FINALLY HERE, PERFORMING FOR YOU    IF YOU KNOW ALL THE WORDS YOU CAN JOIN IN TOO")
    print("Type a topic and press Enter; type 'quit' to quit")

    while True:
        try:
            topic = input("\nTopic: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not topic:
            continue
        if topic.lower() in ("quit", "exit", "q"):
            break

        print(f"\nGenerating {NUM_CANDIDATES} candidates now!")
        result = generate_best(
            build_prompt(topic),
            generation_func=gen_func,
            evaluation_func=eval_func,
            num_candidates=NUM_CANDIDATES,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        best_text = clean_output(result["best_text"])
        analysis = eval_func(best_text)

        print()
        print(f"BEST OF {NUM_CANDIDATES}  (raw score: {result['best_score']:.3f})")
        print(best_text)
        print()
        print(f"Rhyme scheme:   {analysis.get('rhyme_scheme', [])}")
        print(f"Syllables:      {analysis.get('syllable_counts', [])}")
        print(f"Rhyme score:    {analysis.get('rhyme_score', 0.0):.3f}")
        print(f"Structure:      {analysis.get('structure_score', 0.0):.3f}")

        print(f"\nAll {NUM_CANDIDATES} candidates:")
        for c in result["candidates"]:
            preview = clean_output(c.text)[:60].replace("\n", " / ")
            print(f"  [{c.index}] score={c.score:.3f} - {preview}")

    print("\nbye now")


if __name__ == "__main__":
    main()
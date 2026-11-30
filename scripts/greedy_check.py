#!/usr/bin/env python3
"""Send N fixed prompts with greedy decoding and save the completions as JSON.

    python3 scripts/greedy_check.py --out DIR/system.json [--base-url URL] [--n 16]
    python3 scripts/greedy_check.py --compare DIR/a.json DIR/b.json ...
"""
import argparse
import json
import sys
import urllib.request

PROMPTS = [
    "The capital of France is", "def fibonacci(n):", "Explain why the sky is blue.",
    "List three prime numbers greater than 100:", "Once upon a time in a small village,",
    "The mitochondria is", "Translate 'good morning' into Spanish:", "SELECT * FROM users WHERE",
    "The theory of relativity states that", "Write a haiku about autumn:",
    "In 1969, astronauts", "The quick brown fox", "To make a cup of tea, first",
    "import numpy as np\n", "The three branches of the US government are",
    "A mixture-of-experts model routes each token to",
]


def generate(base_url, model, n):
    out = []
    for prompt in PROMPTS[:n]:
        body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 64,
                           "temperature": 0, "seed": 42}).encode()
        req = urllib.request.Request(f"{base_url}/v1/completions", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            out.append(json.load(resp)["choices"][0]["text"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--compare", nargs="+")
    a = p.parse_args()
    if a.compare:
        runs = {f: json.load(open(f)) for f in a.compare}
        ref_name, ref = next(iter(runs.items()))
        for name, texts in runs.items():
            same = sum(x == y for x, y in zip(ref, texts))
            print(f"{name}: {same}/{len(ref)} identical to {ref_name}")
        return
    texts = generate(a.base_url, a.model, a.n)
    json.dump(texts, open(a.out, "w"), indent=1)
    print(f"greedy check: wrote {len(texts)} completions to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

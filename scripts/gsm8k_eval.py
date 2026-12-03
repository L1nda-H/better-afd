#!/usr/bin/env python3
"""GSM8K accuracy against a running server: 8-shot, greedy, exact match on the final number.

Exemplars are the first 8 train problems (fixed), test is the full 1319-problem
split (or --limit). Answers are the number after "####", else the last number
in the completion. Same prompt and decoding for every system, so differences
come from the system (quantization, transport), not the eval.

    python3 scripts/gsm8k_eval.py --out DIR/system.json [--limit N] [--concurrency 64]
    python3 scripts/gsm8k_eval.py --compare DIR/a.json DIR/b.json
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request

DATA = os.path.expandvars("$AFD_WORK/datasets/gsm8k")
NUM = re.compile(r"-?[\d,]*\.?\d+")


def load(name):
    with open(f"{DATA}/{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def number(text):
    text = text.split("####")[1] if "####" in text else text
    found = NUM.findall(text.replace("$", ""))
    if not found:
        return None
    v = found[0] if "####" in text else found[-1]
    try:
        return float(v.replace(",", "").rstrip("."))
    except ValueError:
        return None


def prompt(shots, question):
    head = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    return head + f"Question: {question}\nAnswer:"


def complete(base_url, model, text):
    body = json.dumps({"model": model, "prompt": text, "max_tokens": 320, "temperature": 0,
                       "seed": 42, "stop": ["\n\nQuestion:", "Question:"]}).encode()
    req = urllib.request.Request(f"{base_url}/v1/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)["choices"][0]["text"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--compare", nargs="+")
    a = p.parse_args()
    if a.compare:
        runs = {f: json.load(open(f)) for f in a.compare}
        ref_name, ref = next(iter(runs.items()))
        for name, r in runs.items():
            agree = sum(x["pred"] == y["pred"] for x, y in zip(ref["items"], r["items"]))
            print(f"{name}: accuracy {r['accuracy']:.4f} ({r['correct']}/{r['n']}), "
                  f"same answer as {os.path.basename(ref_name)} on {agree}/{r['n']}")
        return
    shots = load("train")[:8]
    test = load("test")[:a.limit]
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.concurrency) as pool:
        texts = list(pool.map(lambda ex: complete(a.base_url, a.model, prompt(shots, ex["question"])), test))
    items = []
    for ex, text in zip(test, texts):
        gold, pred = number(ex["answer"]), number(text)
        items.append({"gold": gold, "pred": pred, "correct": pred is not None and abs(pred - gold) < 1e-6,
                      "text": text})
    correct = sum(i["correct"] for i in items)
    result = {"accuracy": correct / len(items), "correct": correct, "n": len(items),
              "seconds": round(time.time() - t0, 1), "items": items}
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"gsm8k: {correct}/{len(items)} = {result['accuracy']:.4f} "
          f"({result['seconds']} s) -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

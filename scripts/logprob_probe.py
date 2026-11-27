#!/usr/bin/env python3
"""Numerical-agreement probe: do two serving systems compute the same model?

Exact-match of greedy outputs on random-token prompts is a weak check: those
outputs are full of near-ties, so even the same system run twice agrees on
only ~80% of requests. This probe measures agreement directly, one request at
a time (no batching effects):

  score     teacher-forced: echo fixed passages with logprobs=5, so every
            system is scored on the *same* tokens (no divergence cascade)
  generate  greedy, 128 tokens, logprobs=5, on short real prompts

  run      python3 scripts/logprob_probe.py run --out probe/afd.json [--base-url ...] [--server-pid PID]
  compare  python3 scripts/logprob_probe.py compare probe/colocated.json probe/afd.json probe/dc.json

compare treats the first file as the reference and reports, per system:
  lp_mean / lp_p99 / lp_max  |logprob(token) - reference| on the scored tokens
  top1_agree                 fraction of positions where the argmax matches
  flip_gap_max               largest reference top1-top2 gap where argmax flips
                             (small = only near-ties flip; large = a real error)
  gen_same / first_div       generated sequences identical, median divergence index
"""
import argparse
import json
import os
import statistics as st
import sys
import time
import urllib.error
import urllib.request

MODEL = "deepseek-ai/DeepSeek-V2-Lite"

# Short real prompts for greedy generation (the first 8 match Dalton's
# runs/dc-overlays-rerun/greedy_*.json probe).
PROMPTS = [
    "The capital of France is",
    "Q: What is 17 * 23? A: Let's compute step by step.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Explain why the sky is blue in two sentences.",
    "Translate to German: 'The weather is nice today.'",
    "List three prime numbers greater than 100.",
    "Once upon a time, in a small village by the sea,",
    "A train leaves at 3pm traveling 60 mph. Another leaves at 4pm traveling 80 mph. When does the second catch up?",
    "The main difference between TCP and UDP is",
    "import numpy as np\n\ndef softmax(x):\n",
    "Write a haiku about autumn leaves.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "SELECT name, COUNT(*) FROM orders",
    "The derivative of sin(x) * x^2 is",
    "Three tips for writing clear technical documentation:",
    "In 1969, the Apollo 11 mission",
]

# Fixed passages scored teacher-forced (prompt logprobs). Prose, code, math
# and a list, so the probe covers confident and uncertain tokens.
PASSAGES = [
    "Photosynthesis is the process by which green plants, algae and some bacteria convert light energy into "
    "chemical energy. During the light-dependent reactions, chlorophyll absorbs light, water molecules are split, "
    "and oxygen is released as a by-product. The energy captured is stored in ATP and NADPH, which then power the "
    "Calvin cycle, where carbon dioxide from the air is fixed into sugars. Because nearly every food chain starts "
    "with organisms that photosynthesize, the process supports almost all life on Earth.",
    "def binary_search(items, target):\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n        if items[mid] == target:\n            return mid\n"
    "        if items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n"
    "    return -1\n\n\nif __name__ == \"__main__\":\n    data = [1, 3, 5, 7, 9, 11]\n"
    "    print(binary_search(data, 7))\n",
    "To solve 3x + 7 = 22, first subtract 7 from both sides, which gives 3x = 15. Then divide both sides by 3, "
    "so x = 5. We can check the answer by substituting it back: 3 times 5 is 15, and 15 plus 7 is 22, which "
    "matches the right-hand side. Therefore the solution is x = 5.",
    "The city council met on Tuesday evening to discuss the proposed bike lanes on Main Street. Supporters said "
    "the lanes would make cycling safer and reduce traffic, while several shop owners worried that removing "
    "parking spaces would hurt their business. After two hours of public comment, the council voted to run a "
    "six-month trial and collect data before making a final decision.",
    "Packing list for a weekend hiking trip:\n1. A waterproof jacket\n2. Two pairs of wool socks\n"
    "3. A refillable water bottle\n4. Trail snacks such as nuts and dried fruit\n5. A small first-aid kit\n"
    "6. A headlamp with spare batteries\n7. A paper map and a compass\n",
    "Large language models are trained to predict the next token in a sequence. Given a long context, the model "
    "assigns a probability to every token in its vocabulary, and decoding chooses one of them. With greedy "
    "decoding the most likely token is always selected, so two runs on identical hardware usually produce "
    "identical text, but tiny numerical differences can change the choice when two candidates are nearly tied.",
]


def post(base_url, body, timeout=300):
    req = urllib.request.Request(base_url + "/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(base_url, server_pid, timeout):
    deadline = time.monotonic() + timeout
    last = "not ready"
    while time.monotonic() < deadline:
        if server_pid:
            try:
                os.kill(server_pid, 0)
            except ProcessLookupError:
                raise RuntimeError(f"server PID {server_pid} exited before becoming ready")
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=5) as r:
                if MODEL in [m["id"] for m in json.load(r).get("data", [])]:
                    return
        except (urllib.error.URLError, OSError, ValueError) as e:
            last = str(e)
        time.sleep(2)
    raise RuntimeError(f"readiness timeout: {last}")


def lp_record(lp):
    return dict(tokens=lp["tokens"], token_logprobs=lp["token_logprobs"], top=lp["top_logprobs"])


def run(a):
    wait_ready(a.base_url, a.server_pid, a.ready_timeout)
    common = dict(model=MODEL, temperature=0, top_p=1, seed=42, logprobs=5)
    out = dict(base_url=a.base_url, label=a.label, score=[], generate=[], errors=[])
    for text in PASSAGES:
        try:
            r = post(a.base_url, dict(common, prompt=text, echo=True, max_tokens=1))
            lp = r["choices"][0]["logprobs"]
            n = r["usage"]["prompt_tokens"]
            rec = lp_record(lp)
            out["score"].append({k: v[:n] for k, v in rec.items()} | dict(text=text))
        except Exception as e:  # keep going: generation still answers the question
            out["errors"].append(f"score: {type(e).__name__}: {e}")
    for prompt in PROMPTS:
        try:
            r = post(a.base_url, dict(common, prompt=prompt, max_tokens=128, ignore_eos=True))
            c = r["choices"][0]
            out["generate"].append(lp_record(c["logprobs"]) | dict(prompt=prompt, text=c["text"]))
        except Exception as e:
            out["errors"].append(f"generate: {type(e).__name__}: {e}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{a.out}: {len(out['score'])}/{len(PASSAGES)} scored, "
          f"{len(out['generate'])}/{len(PROMPTS)} generated, {len(out['errors'])} errors")
    for e in out["errors"]:
        print("  ", e)
    # Scoring may be unsupported by a connector; generation alone still answers the question,
    # so only an empty run counts as a failure (compare reports the errors either way).
    return 0 if out["generate"] or out["score"] else 1


def argmax(top):
    return max(top, key=top.get) if top else None


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def compare_pair(ref, sys_):
    diffs, agree, flips = [], 0, []
    positions = 0
    for pr, ps in zip(ref["score"], sys_["score"]):
        if pr["tokens"] != ps["tokens"]:
            raise ValueError(f"{sys_.get('label')}: scored passages tokenized differently from "
                             f"{ref.get('label')}; not the same model/tokenizer")
        for lr, ls, tr, ts in zip(pr["token_logprobs"], ps["token_logprobs"], pr["top"], ps["top"]):
            if lr is None or ls is None or not tr or not ts:
                continue  # first prompt token has no logprob
            positions += 1
            diffs.append(abs(lr - ls))
            if argmax(tr) == argmax(ts):
                agree += 1
            else:
                v = sorted(tr.values(), reverse=True)
                flips.append(v[0] - v[1] if len(v) > 1 else float("inf"))
    same, divs, div_gaps = 0, [], []
    for gr, gs in zip(ref["generate"], sys_["generate"]):
        if gr["tokens"] == gs["tokens"]:
            same += 1
            continue
        i = next((i for i, (x, y) in enumerate(zip(gr["tokens"], gs["tokens"])) if x != y), None)
        if i is None:  # one is a prefix of the other (stopped early): diverges at the shorter end
            divs.append(min(len(gr["tokens"]), len(gs["tokens"])))
            continue
        divs.append(i)
        v = sorted(gr["top"][i].values(), reverse=True)
        div_gaps.append(v[0] - v[1] if len(v) > 1 else float("inf"))
    return dict(positions=positions,
                lp_mean=st.mean(diffs) if diffs else float("nan"),
                lp_p99=pct(diffs, .99), lp_max=max(diffs) if diffs else float("nan"),
                top1_agree=agree / positions if positions else float("nan"),
                flips=len(flips), flip_gap_max=max(flips) if flips else 0.0,
                gen_same=f"{same}/{min(len(ref['generate']), len(sys_['generate']))}",
                first_div=st.median(divs) if divs else None,
                div_gap_max=max(div_gaps) if div_gaps else 0.0)


def compare(a):
    runs = []
    for p in a.files:
        with open(p) as f:
            d = json.load(f)
        d["label"] = d.get("label") or os.path.splitext(os.path.basename(p))[0]
        if d["errors"]:
            print(f"WARNING {p}: {len(d['errors'])} errors, e.g. {d['errors'][0]}", file=sys.stderr)
        runs.append(d)
    ref = runs[0]
    cols = ["positions", "lp_mean", "lp_p99", "lp_max", "top1_agree", "flips", "flip_gap_max",
            "gen_same", "first_div", "div_gap_max"]
    print(f"reference: {ref['label']}")
    print(f"{'system':14s}" + "".join(f"{c:>13s}" for c in cols))
    for r in runs[1:]:
        m = compare_pair(ref, r)
        cells = []
        for c in cols:
            v = m[c]
            cells.append(f"{v:13.4f}" if isinstance(v, float) else f"{str(v):>13s}")
        print(f"{r['label']:14s}" + "".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--label")
    r.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    r.add_argument("--server-pid", type=int, default=0)
    r.add_argument("--ready-timeout", type=float, default=900)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+", help="reference first")
    a = ap.parse_args()
    sys.exit(run(a) if a.cmd == "run" else compare(a))


if __name__ == "__main__":
    main()

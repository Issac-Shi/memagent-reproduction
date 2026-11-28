"""Does a vLLM server compute the model the same way as another one? Greedy decoding on fixed prompts.

Run only against a server that nothing else is using. (A first version asked for prompt log-probabilities of
5,000-token prompts; that needs a full-vocabulary buffer per prompt token and ran a 24 GB GPU out of memory.)
Each prompt is an ordinary request (normal size, default sampling penalties), sent one at a time so that batching
does not differ between servers: temperature 0, 64 new tokens, log-probabilities of the top 5 tokens per step.

  extract <serve log> <from> <to> <out prompts.json> <n>   first n first-update prompts ("No previous memory") of a
                                                            time window of a serve log ("MM-DD HH:MM:SS")
  probe <prompts.json> <out.json> <served model name> [port]
  compare <a.json> <b.json>                                 per prompt: same greedy text, first differing token,
                                                            |difference| of the chosen tokens' log-probabilities
                                                            before that point
"""
import ast
import json
import re
import sys
import urllib.request

TS = re.compile(r"^INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[logger\.py:\d+\] Received request (\S+): prompt: ")


def extract(log, t0, t1, out, n):
    prompts = []
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line)
            if not m or not (t0 <= m.group(1) < t1):
                continue
            p = ast.literal_eval(line[m.end():].rsplit(", params: SamplingParams(", 1)[0])
            if "<memory>\nNo previous memory\n</memory>" in p:
                prompts.append(p)
                if len(prompts) == n:
                    break
    json.dump(prompts, open(out, "w", encoding="utf-8"))
    print(f"{len(prompts)} prompts, {sum(map(len, prompts))} characters -> {out}")


def probe(prompts_path, out, model, port=8000):
    prompts = json.load(open(prompts_path, encoding="utf-8"))
    res = []
    for p in prompts:
        body = json.dumps(dict(model=model, prompt=p, max_tokens=64, temperature=0, logprobs=5)).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            ch = json.load(r)["choices"][0]
        lp = ch["logprobs"]
        res.append(dict(text=ch["text"], tokens=lp["tokens"], token_logprobs=lp["token_logprobs"],
                        top_logprobs=lp["top_logprobs"]))
    json.dump(res, open(out, "w"))
    print(f"{len(res)} prompts probed -> {out}")


def compare(a_path, b_path):
    A, B = json.load(open(a_path)), json.load(open(b_path))
    same_text, alld = 0, []
    for k, (a, b) in enumerate(zip(A, B)):
        n = min(len(a["tokens"]), len(b["tokens"]))
        first = next((i for i in range(n) if a["tokens"][i] != b["tokens"][i]), None)
        upto = n if first is None else first + 1  # the differing step still has the same context
        d = [abs(x - y) for x, y in zip(a["token_logprobs"][:upto], b["token_logprobs"][:upto])]
        # at the first differing step, how close were the top two candidates?
        gap = None
        if first is not None:
            top = sorted(a["top_logprobs"][first].values(), reverse=True)
            gap = top[0] - top[1] if len(top) > 1 else None
        same = a["text"] == b["text"]
        same_text += same
        alld += d
        print(f"  prompt {k:2d}: same text {same}; first differing token {first}"
              + (f" (top-2 gap there {gap:.3f})" if gap is not None else "")
              + f"; max |d logprob| before {max(d):.4f}, mean {sum(d) / len(d):.5f}")
    print(f"overall: same greedy text on {same_text}/{len(A)}; max |d| {max(alld):.4f}, "
          f"mean |d| {sum(alld) / len(alld):.5f} over {len(alld)} steps")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract":
        extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
    elif cmd == "probe":
        probe(sys.argv[2], sys.argv[3], sys.argv[4], *(int(x) for x in sys.argv[5:6]))
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3])

"""Did every request of a full-read run equal what the authors' original loop would send? (run on the server)

For each question of a time window in a vLLM serve log, rebuilds the requests of the authors' utils/recurrent.py
(original TEMPLATE / TEMPLATE_FINAL, same chunking and decoding) and checks every logged prompt byte for byte:
  - the chat wrapper (system prompt, user turn, assistant start) is the Qwen default;
  - update k is TEMPLATE with the question and chunk k exactly, and the k-th update has the k-th chunk (all
    chunks, in order, one request each), followed by one final request with TEMPLATE_FINAL;
  - the memory in update 1 is "No previous memory"; the memory in update k+1 and in the final prompt equals the
    memory recorded in the run's trace after update k (the model's reply after extract_solution), if a trace file
    is given.
Usage (from MemAgent/taskutils/memory_eval):
  python verify_prompts.py <eval json> <tokenizer dir> <serve log> <from> <to> [trace jsonl]
"""
import ast
import json
import re
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from transformers import AutoTokenizer  # noqa: E402
from utils.envs import RECURRENT_CHUNK_SIZE  # noqa: E402
from utils.recurrent import NO_MEMORY, TEMPLATE, TEMPLATE_FINAL  # noqa: E402

eval_path, tok_dir, log, t0, t1 = sys.argv[1:6]
trace_path = sys.argv[6] if len(sys.argv) > 6 else None
assert RECURRENT_CHUNK_SIZE == 5000, RECURRENT_CHUNK_SIZE
tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
items = json.load(open(eval_path, encoding="utf-8"))
q2i = {it["input"].strip(): i for i, it in enumerate(items)}
traces = {}
if trace_path:
    traces = {t["_id"]: t for t in map(json.loads, open(trace_path, encoding="utf-8"))}
PRE = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
SUF = "<|im_end|>\n<|im_start|>assistant\n"
TS = re.compile(r"^INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[logger\.py:\d+\] Received request (\S+): prompt: ")
cut_u, cut_f = TEMPLATE.index("{memory}"), TEMPLATE_FINAL.index("{memory}")

per_q = defaultdict(list)
with open(log, encoding="utf-8", errors="replace") as f:
    for line in f:
        m = TS.match(line)
        if m and t0 <= m.group(1) < t1:
            p = ast.literal_eval(line[m.end():].rsplit(", params: SamplingParams(", 1)[0])
            q = p.split("<problem> \n", 1)[1].split("\n</problem>", 1)[0].strip()
            per_q[q2i[q]].append(p)

bad = defaultdict(list)
n_req = 0
for i in sorted(per_q):
    it, reqs = items[i], per_q[i]
    prompt = it["input"].strip()
    ids = tok.encode(it["context"].strip())
    chunks = [tok.decode(ids[k:k + RECURRENT_CHUNK_SIZE]) for k in range(0, len(ids), RECURRENT_CHUNK_SIZE)]
    n_req += len(reqs)
    if len(reqs) != len(chunks) + 1:
        bad["number of requests"].append(i)
        continue
    mems = []
    for k, p in enumerate(reqs):
        if not (p.startswith(PRE) and p.endswith(SUF)):
            bad["chat wrapper"].append(i)
            break
        u = p[len(PRE):len(p) - len(SUF)]
        if k < len(chunks):
            head = TEMPLATE[:cut_u].format(prompt=prompt)
            tail = TEMPLATE[cut_u + len("{memory}"):].format(chunk=chunks[k])
        else:
            head = TEMPLATE_FINAL[:cut_f].format(prompt=prompt)
            tail = TEMPLATE_FINAL[cut_f + len("{memory}"):]
        if not (u.startswith(head) and u.endswith(tail) and len(u) >= len(head) + len(tail)):
            bad["template / question / chunk" if k < len(chunks) else "final template"].append(i)
            break
        mems.append(u[len(head):len(u) - len(tail)])
    else:
        if mems[0] != NO_MEMORY:
            bad["first memory"].append(i)
        if i in traces:
            rec = [u["memory"] for u in traces[i]["updates"]]
            if rec != mems[1:]:
                bad["memory differs from the model's recorded reply"].append(i)
print(f"{log} [{t0}, {t1}): {len(per_q)} questions, {n_req} requests; trace checked: {bool(traces)}")
print("  all requests identical to the original loop" if not bad else
      "  problems: " + "; ".join(f"{k}: {len(v)} questions {v[:5]}" for k, v in bad.items()))

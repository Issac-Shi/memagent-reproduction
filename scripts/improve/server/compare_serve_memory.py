"""Compare what the model wrote in two runs, from the prompts recorded in vLLM serve logs (run on the server).

Each update prompt holds the memory written by the previous call, and the final prompt holds the last memory, so a
serve log gives every memory of every question. For two time windows (e.g. the reproduction's B 28K and this run's
B 28K full read) this prints, on the same questions:
  - request counts (updates / finals per question);
  - memory length (characters) after update 1, 2, 3, ... and of the final memory;
  - the first update: identical prompts in both runs, so its output is two samples of the same distribution;
  - answer capture / retention (answer string in the memory, yes/no questions left out);
  - odd output: CJK characters, very short memories, memories identical to "No previous memory".
Usage (from MemAgent/taskutils/memory_eval, for utils.normalize_answer):
  python compare_serve_memory.py <eval json> <log1> <from1> <to1> <log2> <from2> <to2>
  times are "MM-DD HH:MM:SS" as in the vLLM log.
"""
import ast
import json
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from utils import normalize_answer  # noqa: E402

eval_path = sys.argv[1]
runs = [(sys.argv[2], sys.argv[3], sys.argv[4]), (sys.argv[5], sys.argv[6], sys.argv[7])]
dump = sys.argv[8] if len(sys.argv) > 8 else None  # optional: write each question's case per run to this json
items = json.load(open(eval_path, encoding="utf-8"))
q2i = {it["input"].strip(): i for i, it in enumerate(items)}
TS = re.compile(r"^INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[logger\.py:\d+\] Received request (\S+): prompt: ")
CJK = re.compile(r"[\u4e00-\u9fff]")


def between(s, a, b):
    i = s.index(a) + len(a)
    j = s.rindex(b)
    return s[i:j]


def parse(path, t0, t1):
    per_q = defaultdict(list)  # question index -> [(kind, memory)] in time order
    unknown = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line)
            if not m or not (t0 <= m.group(1) < t1):
                continue
            lit = line[m.end():].rsplit(", params: SamplingParams(", 1)[0]
            prompt = ast.literal_eval(lit)
            user = between(prompt, "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")
            q = between(user, "<problem> \n", "\n</problem>").strip()
            if q not in q2i:
                unknown += 1
                continue
            if "\n</section>\n\nUpdated memory:\n" in user:
                kind, mem = "update", between(user, "<memory>\n", "\n</memory>\n\n<section>")
            elif user.endswith("Your answer:\n"):
                kind, mem = "final", between(user, "<memory>\n", "\n</memory>\n\nYour answer:")
            else:
                kind, mem = "other", None
            per_q[q2i[q]].append((kind, mem))
    return per_q, unknown


def summarize(name, per_q):
    n_up = [sum(k == "update" for k, _ in v) for v in per_q.values()]
    n_fin = [sum(k == "final" for k, _ in v) for v in per_q.values()]
    print(f"== {name}: {len(per_q)} questions, {sum(n_up)} update + {sum(n_fin)} final requests; "
          f"finals per question {sorted(set(n_fin))}, other kinds {sum(k == 'other' for v in per_q.values() for k, _ in v)}")
    mems = {}  # question -> memories after update 1..n (from the next prompt)
    for i, v in per_q.items():
        seq = [m for k, m in v if k in ("update", "final")]
        mems[i] = seq[1:]  # seq[0] is "No previous memory"
    return mems


parsed = []
for path, t0, t1 in runs:
    per_q, unknown = parse(path, t0, t1)
    parsed.append(per_q)
    print(f"{path} [{t0}, {t1}): {sum(len(v) for v in per_q.values())} requests matched, {unknown} not matched")
M = [summarize(f"run {k + 1}", p) for k, p in enumerate(parsed)]
common = sorted(set(M[0]) & set(M[1]))
print(f"common questions: {len(common)}")

print("\nmemory length in characters after update k (mean / median), common questions:")
for k in range(8):
    row = []
    for mems in M:
        L = [len(mems[i][k]) for i in common if len(mems[i]) > k]
        row.append(f"{st.mean(L):7.0f} / {st.median(L):6.0f} (n={len(L)})" if L else "-")
    print(f"  after update {k + 1}: run1 {row[0]}   run2 {row[1]}")
for r, mems in enumerate(M):
    fin = [len(mems[i][-1]) for i in common if mems[i]]
    print(f"  final memory run{r + 1}: mean {st.mean(fin):.0f}, median {st.median(fin):.0f}")

# first update: same prompt in both runs
d = [len(M[1][i][0]) - len(M[0][i][0]) for i in common if M[0][i] and M[1][i]]
longer = sum(x > 0 for x in d)
print(f"\nfirst update (identical prompts): run2 - run1 length, mean {st.mean(d):+.0f} chars, median {st.median(d):+.0f}; "
      f"run2 longer on {longer}/{len(d)}")

print("\nanswer in memory (yes/no left out):")
cases = [{}, {}]
for r, mems in enumerate(M):
    cnt = defaultdict(int)
    first_has = 0
    n = 0
    for i in common:
        ans = normalize_answer(items[i]["answers"][0])
        if ans in ("yes", "no") or not ans or not mems[i]:
            continue
        n += 1
        seen = [ans in normalize_answer(m) for m in mems[i]]
        case = "captured, retained" if seen[-1] else "captured, then lost" if any(seen) else "never captured"
        cnt[case] += 1
        cases[r][i] = case
        first_has += seen[0]
    print(f"  run{r + 1} (n={n}): " + ", ".join(f"{k} {v} ({100 * v / n:.1f}%)" for k, v in sorted(cnt.items()))
          + f"; answer already in memory after update 1: {first_has}")
if dump:
    json.dump(cases, open(dump, "w"))

print("\nodd output (share of all memories):")
for r, mems in enumerate(M):
    allm = [m for i in common for m in mems[i]]
    cjk = sum(bool(CJK.search(m)) for m in allm)
    short = sum(len(m.strip()) < 20 for m in allm)
    nomem = sum(m.strip() == "No previous memory" for m in allm)
    print(f"  run{r + 1}: {len(allm)} memories; with CJK characters {cjk}; shorter than 20 chars {short}; "
          f"'No previous memory' {nomem}")
    ex = [m for m in allm if CJK.search(m)][:2]
    for e in ex:
        print("    CJK example:", repr(e[:200]))

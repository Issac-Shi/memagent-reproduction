"""Compute every number used in the final report from the result files (single source for its tables and figures).

Inputs: results/ of this repository, and three public files that are not in the repository:
  <data>/hotpotqa_eval/eval_{200,400,800}.json             test documents (BytedTsinghua-SIA/hotpotqa)
  <data>/hotpot_dev/validation-00000-of-00001.parquet      HotpotQA dev set, distractor setting (supporting facts)
  <data>/qwen_tokenizer/tokenizer.json                     tokenizer of Qwen2.5-7B-Instruct
Statistics
  accuracy   sub_em of the authors' code, per question; with two runs, the mean of the two runs per question
  change     mean per-question difference to the full read of the same group and length
  interval   95% paired bootstrap over questions (10,000 draws)
  p          exact two-sided sign-flip test on the per-question differences (for one run: the exact McNemar test)
Usage (repository root): python -I scripts/report/report_data.py <data dir> <output dir>
Writes <output dir>/report_data.json and prints a summary.
"""
import json
import os
import random
import re
import sys
from collections import Counter
from itertools import combinations
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "scripts", "improve", "local"), os.path.join(REPO, "improvements"),
                os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")]
from chunk_scoring import n_reads                                                            # noqa: E402
from evidence import QwenTokenizer, chunk_offsets, evidence_chunks, load_dev, load_json, supporting_sentences  # noqa: E402
from mhm_metrics import answer_heads, gold, memory_states, trace_metrics                     # noqa: E402
from utils import normalize_answer                                                           # noqa: E402

N = 128
DOCS = {"7K": 50, "14K": 100, "28K": 200, "56K": 400, "112K": 800}
PAPER = {"A": {"7K": 82.03, "14K": 79.69, "28K": 78.91, "56K": 77.34, "112K": 79.69},    # arXiv v1, Table 2
         "B": {"7K": 59.38, "14K": 52.34, "28K": 51.56, "56K": 47.66},                   # arXiv v1, Figure 5
         "C": {"7K": 52.34, "14K": 57.03, "28K": 51.56}}                                 # ICLR version, Table 1
REPRO = {"A": "MemoryAgent-7B-5k-1k-infty", "B": "Qwen-7B-5k-1k-infty", "C": "Qwen-7B-120k+10k"}
PREFIX = {"A": "MemoryAgent-7B-", "B": "Qwen-7B-"}
CFGS = {"28K": ["full", "q30", "q50", "q70", "qm30", "qm50", "qm70", "h4", "q30h4"],
        "56K": ["full", "q30", "q50", "q70", "qm30", "qm50", "qm70", "h4", "q30h4"],
        "112K": ["full", "q30", "q50", "q70", "h4"]}
SETTINGS = [("A", "28K"), ("A", "56K"), ("A", "112K"), ("B", "28K"), ("B", "56K")]


def run_dirs(g, L, c):
    if g == "A":
        if L == "112K":
            return ["2026-11-29_A_mhm-112K" if c in ("full", "h4") else "2026-12-08_A_skip-112K"]
        return ["2026-11-29_A_mhm" if "h4" in c else "2026-11-28_AB_skip"]
    return ["2026-11-29_B_mhm-1", "2026-11-29_B_mhm-2"] if "h4" in c else ["2026-11-28_AB_skip", "2026-11-29_B_skip-842"]


def rows_by_id(*path):
    d = {r["_id"]: r for r in load_json(os.path.join(REPO, "results", *path))}
    assert sorted(d) == list(range(N)), path
    return d


def manifest(run):
    return json.load(open(os.path.join(REPO, "results", run, "manifest.json"), encoding="utf-8"))


def strict(r):
    return float(bool(r["pred"]) and normalize_answer(r["answer"]) in normalize_answer(r["pred"]))


def sign_flip_p(diffs):
    """Exact two-sided p; the differences are multiples of 1/2."""
    v = [round(abs(x) * 2) for x in diffs if x]
    obs = abs(round(sum(2 * x for x in diffs)))
    dist = Counter({0: 1})
    for a in v:
        nxt = Counter()
        for s, n in dist.items():
            nxt[s + a] += n
            nxt[s - a] += n
        dist = nxt
    return sum(n for s, n in dist.items() if abs(s) >= obs) / 2 ** len(v)


def boot(x, reps=10000, seed=0):
    rng, n = random.Random(seed), len(x)
    b = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return 100 * b[int(0.025 * reps)], 100 * b[int(0.975 * reps) - 1]


def compare(a, b):
    """Change b -> a on the same questions (dicts by question id)."""
    d = [a[q] - b[q] for q in sorted(b)]
    lo, hi = boot(d)
    return dict(delta=100 * sum(d) / len(d), lo=lo, hi=hi, p=sign_flip_p(d))


def random_keeps_all(ev, n, k):
    """Probability that k of n chunks drawn at random include, for every supporting sentence, a chunk it overlaps."""
    u = sorted(set().union(*ev))
    hit = sum(comb(n - len(u), k - j) for j in range(min(k, len(u)) + 1) for s in combinations(u, j)
              if all(e & set(s) for e in ev))
    return hit / comb(n, k)


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def main():
    data, out = sys.argv[1], sys.argv[2]
    D = {}

    # ---------------------------------------------------------------- reproduction
    rep = {g: {} for g in "ABC"}
    for g, name in REPRO.items():
        for L in ("7K", "14K", "28K", "56K"):
            if (g, L) == ("C", "56K"):
                continue
            run = "2026-11-12_A_trial-7k" if (g, L) == ("A", "7K") else "2026-11-12_ABC_run-all"
            r = rows_by_id(run, f"ruler_hqa_{DOCS[L]}", f"{name}.jsonl")
            sec = manifest(run)["eval_seconds"]
            key = "50" if run.endswith("trial-7k") else f"{g}_{DOCS[L]}"
            rep[g][L] = dict(sub_em=100 * mean(x["judge_sub_em"] for x in r.values()), strict=100 * mean(map(strict, r.values())),
                             no_answer=sum(not x["pred"] for x in r.values()), minutes=sec[key] / 60, paper=PAPER[g][L])
    gaps = [abs(v["sub_em"] - v["paper"]) for g in rep.values() for v in g.values()]
    D["reproduction"] = dict(cells=rep, n_cells=len(gaps), max_gap=max(gaps))
    r = rows_by_id("2026-11-12_A_boxed-7k", "ruler_hqa_50", "MemoryAgent-7B-boxed.jsonl")
    D["boxed_7K"] = dict(sub_em=100 * mean(x["judge_sub_em"] for x in r.values()), strict=100 * mean(map(strict, r.values())))

    # ---------------------------------------------------------------- documents and evidence
    tok = QwenTokenizer(os.path.join(data, "qwen_tokenizer", "tokenizer.json"))
    dev = load_dev(os.path.join(data, "hotpot_dev", "validation-00000-of-00001.parquet"))
    items, ev, docs = {}, {}, {}
    for L in ("28K", "56K", "112K"):
        items[L] = load_json(os.path.join(data, "hotpotqa_eval", f"eval_{DOCS[L]}.json"))
        ev[L], own, nch, rnd = {}, [], [], {0.3: [], 0.5: [], 0.7: []}
        for q, it in enumerate(items[L]):
            row = dev[it["index"]]
            assert row["question"].strip() == it["input"].strip() and len(row["paragraphs"]) == 10, (L, q)
            spans = chunk_offsets(it["context"], tok)
            nch.append(len(spans))
            ev[L][q] = [s for s in evidence_chunks(it, row, tok) if s]
            ctx = it["context"].strip()
            start = [ctx.index(f":\n{t}\n{''.join(s)}") + 2 for t, s in row["paragraphs"].items()]
            own.append(len({i for i, (a, b) in enumerate(spans) for p in start if a <= p < b}))
            for rate, v in rnd.items():
                v.append(random_keeps_all(ev[L][q], len(spans), n_reads(len(spans), rate)))
        docs[L] = dict(chunks=mean(nch), evidence_chunks=mean(len(set().union(*e)) for e in ev[L].values()),
                       own_chunks=mean(own), sentences=sum(map(len, ev[L].values())),
                       random_all_evidence={f"{round(100 * r)}": 100 * mean(v) for r, v in rnd.items()})
        print(L, {k: v if isinstance(v, dict) else round(v, 2) for k, v in docs[L].items()})
    D["documents"] = docs

    # ---------------------------------------------------------------- improvement runs
    R, runs = {}, {}
    for g, L in SETTINGS:
        for c in CFGS[L]:
            rs = []
            for d in run_dirs(g, L, c):
                name = PREFIX[g] + c
                rows = rows_by_id(d, f"ruler_hqa_{DOCS[L]}", f"{name}.jsonl")
                tr = rows_by_id(d, f"ruler_hqa_{DOCS[L]}", "traces", f"{name}.jsonl")
                rs.append((rows, tr, manifest(d)["eval_seconds"][f"{name}_{DOCS[L]}"] / 60))
            runs[g, L, c] = rs
            acc = {q: mean(r[q]["judge_sub_em"] for r, _, _ in rs) for q in range(N)}
            st = {q: mean(strict(r[q]) for r, _, _ in rs) for q in range(N)}
            tr_all = [t for _, t, _ in rs for t in t.values()]
            e = dict(runs=len(rs), sub_em=100 * mean(acc.values()), strict=100 * mean(st.values()),
                     per_run=[100 * mean(x["judge_sub_em"] for x in r.values()) for r, _, _ in rs],
                     no_answer=sum(not x["pred"] for r, _, _ in rs for x in r.values()),
                     calls=mean(len(t["calls"]) for t in tr_all), reads=mean(len(t["updates"]) for t in tr_all),
                     skipped=100 * (1 - sum(len(t["updates"]) for t in tr_all) / sum(len(t["chunks"]) for t in tr_all)),
                     prompt_tokens=mean(sum(x["prompt_tokens"] for x in t["calls"]) for t in tr_all),
                     completion_tokens=mean(sum(x["completion_tokens"] for x in t["calls"]) for t in tr_all),
                     minutes=mean(m for _, _, m in rs))
            # evidence: is every supporting sentence in at least one chunk that was read?
            kept = [[all(s & {i for i, ch in enumerate(t[q]["chunks"]) if ch["read"]} for s in ev[L][q]) for q in range(N)]
                    for _, t, _ in rs]
            e["all_evidence"] = 100 * mean(x for k in kept for x in k)
            e["_kept"] = kept
            # memory: the gold answer as the marker of the key fact (yes/no answers left out)
            m = [(trace_metrics(t[q], gold(items[L][q])), r[q]["judge_sub_em"]) for r, t, _ in rs for q in range(N)
                 if gold(items[L][q])]
            cap = [x for x, _ in m if x["captured"]]
            ret = [(x, y) for x, y in m if x["retained"]]
            e.update(n_memory=len(m), captured=100 * len(cap) / len(m), retained_of_captured=100 * len(ret) / len(cap),
                     forgotten=100 * (len(cap) - len(ret)) / len(m),
                     loss_per_update=100 * sum(x["drop"] for x, _ in m) / max(1, sum(x["risk"] for x, _ in m)),
                     updates_after_capture=mean(x["updates_after_capture"] for x in cap),
                     in_memory_but_wrong=100 * sum(1 - y for _, y in ret) / len(ret))
            e["_acc"], e["_strict"] = acc, st
            R[g, L, c] = e
        full = R[g, L, "full"]
        for c in CFGS[L]:
            e = R[g, L, c]
            e["prompt_pct"] = 100 * e["prompt_tokens"] / full["prompt_tokens"]
            e["minutes_pct"] = 100 * e["minutes"] / full["minutes"]
            if c != "full":
                e.update(compare(e["_acc"], full["_acc"]))
                e["strict_change"] = compare(e["_strict"], full["_strict"])
            if c.startswith("qm"):
                e["vs_q"] = compare(e["_acc"], R[g, L, "q" + c[2:]]["_acc"])
            if c == "q30h4":
                e["vs_q30"] = compare(e["_acc"], R[g, L, "q30"]["_acc"])

    # ---------------------------------------------------------------- skipping: all evidence read vs. some evidence missed
    split = {}
    for g in "AB":
        for L in [x for y, x in SETTINGS if y == g]:
            s = {}
            for c in ("q30", "q50", "q70"):
                k = dict(n_kept=0, kept_full=0, kept_skip=0, n_missed=0, missed_full=0, missed_skip=0)
                for (fr, _, _), (sr, _, _), kept in zip(runs[g, L, "full"], runs[g, L, c], R[g, L, c]["_kept"]):
                    for q in range(N):
                        w = "kept" if kept[q] else "missed"
                        k["n_" + w] += 1
                        k[w + "_full"] += fr[q]["judge_sub_em"]
                        k[w + "_skip"] += sr[q]["judge_sub_em"]
                s[c] = k
            split[f"{g}-{L}"] = s
        tot = Counter()
        for L in [x for y, x in SETTINGS if y == g]:
            for k in split[f"{g}-{L}"].values():
                tot.update(k)
        split[g] = dict(tot, **{f"{w}_{m}_pct": 100 * tot[f"{w}_{m}"] / tot["n_" + w]
                                for w in ("kept", "missed") for m in ("full", "skip")})
    D["evidence_split"] = split

    # 112K: expected accuracy, fixed before the run. Questions that keep all evidence keep their full-read outcome; the
    # others are correct with the probability measured on the skip runs at 28K and 56K, given their full-read outcome.
    cal = {0.0: [], 1.0: []}
    for L in ("28K", "56K"):
        for c in ("q30", "q50", "q70"):
            (fr, _, _), (sr, _, _), kept = runs["A", L, "full"][0], runs["A", L, c][0], R["A", L, c]["_kept"][0]
            for q in range(N):
                if not kept[q]:
                    cal[fr[q]["judge_sub_em"]].append(sr[q]["judge_sub_em"])
    pred, fr = {}, runs["A", "112K", "full"][0][0]
    for c in ("q30", "q50", "q70"):
        kept = R["A", "112K", c]["_kept"][0]
        miss = sum(mean(cal[fr[q]["judge_sub_em"]]) for q in range(N) if not kept[q])
        keep = sum(fr[q]["judge_sub_em"] for q in range(N) if kept[q])
        pred[c] = dict(expected_change=100 * (miss + keep) / N - R["A", "112K", "full"]["sub_em"], missed_expected_correct=miss)
    D["predicted_112K"] = pred

    # ---------------------------------------------------------------- question + memory query: does it find the second hop?
    base = lambda t: re.sub(r"\s*\([^)]*\)$", "", t).strip().lower()                          # noqa: E731
    hop = {}
    for L in ("28K", "56K"):
        first = []
        for q, it in enumerate(items[L]):
            row = dev[it["index"]]
            titles = list(dict.fromkeys(t for t, _ in row["sf"]))
            inq = [t for t in titles if base(t) in row["question"].lower()]
            where = {}
            for (t, _, _, _), e in zip(supporting_sentences(it, row), evidence_chunks(it, row, tok)):
                if e:
                    where[t] = min(where.get(t, 99), min(e))
            if row["type"] == "bridge" and len(titles) == 2 and len(inq) == 1 and len(where) == 2:
                c1, c2 = where[inq[0]], where[[t for t in titles if t != inq[0]][0]]
                if c1 < c2:
                    first.append((q, c2))
        hop[L] = dict(n=len(first), **{c: sum(runs["A", L, c][0][1][q]["chunks"][c2]["read"] for q, c2 in first)
                                       for c in ("q50", "qm50", "q70", "qm70")})
        named = {"evidence": [], "other": []}                          # paragraph titles in the memory before that chunk
        for q, c2 in first:
            mem = [u["memory"] for u in runs["A", L, "qm50"][0][1][q]["updates"] if u["chunk"] < c2]
            if mem:
                low, titles = mem[-1].lower(), {base(t) for t, _ in dev[items[L][q]["index"]]["sf"]}
                others = {base(t) for t in re.findall(r"Document \d+:\n(.+)\n", items[L][q]["context"])} - titles
                named["evidence"].append(sum(t in low for t in titles))
                named["other"].append(sum(t in low for t in others if len(t) >= 4))
        hop[L].update({f"{k}_titles_in_memory": mean(v) for k, v in named.items()})
    D["second_hop_A"] = hop

    # ---------------------------------------------------------------- multi-head memory
    h4 = {}
    f = {q: mean(1.0 * (x["captured"] and not x["retained"]) for x in
                 (trace_metrics(t[q], gold(items["56K"][q])) for _, t, _ in runs["B", "56K", "full"]))
         for q in range(N) if gold(items["56K"][q])}
    h = {q: mean(1.0 * (x["captured"] and not x["retained"]) for x in
                 (trace_metrics(t[q], gold(items["56K"][q])) for _, t, _ in runs["B", "56K", "h4"])) for q in f}
    p1, p2 = compare(h, f), {k: R["B", "56K", "h4"][k] for k in ("delta", "lo", "hi", "p")}
    a, b = sorted([p1["p"], p2["p"]])
    holm = {a: min(1, 2 * a), b: max(min(1, 2 * a), b)}
    h4["primary_tests_B56K"] = dict(forgotten=dict(p1, holm_p=holm[p1["p"]]), sub_em=dict(p2, holm_p=holm[p2["p"]]))

    def parts(rs, L):
        n = cap = ret = 0
        acc = {"kept": [], "lost": [], "never": []}
        for rows, tr, _ in rs:
            for q in range(N):
                ans = gold(items[L][q])
                if ans:
                    m = trace_metrics(tr[q], ans)
                    n, cap, ret = n + 1, cap + m["captured"], ret + m["retained"]
                    acc["kept" if m["retained"] else "lost" if m["captured"] else "never"].append(rows[q]["judge_sub_em"])
        av = [mean(v) if v else 0.0 for v in acc.values()]
        return [cap / n, ret / cap] + av

    total = lambda c, r, k, l, v: 100 * (c * (r * k + (1 - r) * l) + (1 - c) * v)             # noqa: E731, E741
    h4["decomposition"], heads = {}, {"A": {}, "B": {}}
    for g, L in SETTINGS:
        pf, ph = parts(runs[g, L, "full"], L), parts(runs[g, L, "h4"], L)
        s0, s1, s2, s3 = total(*pf), total(pf[0], ph[1], *pf[2:]), total(ph[0], ph[1], *pf[2:]), total(*ph)
        h4["decomposition"][f"{g}-{L}"] = dict(change=s3 - s0, retention=s1 - s0, capture=s2 - s1, final_step=s3 - s2,
                                               kept_acc_full=100 * pf[2], kept_acc_h4=100 * ph[2])
        for rows, tr, _ in runs[g, L, "h4"]:
            for q in range(N):
                ans = gold(items[L][q])
                k = len(answer_heads(memory_states(tr[q])[-1], ans)) if ans else 0
                if k:
                    heads[g].setdefault(k, []).append(rows[q]["judge_sub_em"])
    h4["by_heads"] = {g: {k: dict(n=len(v), share=100 * len(v) / sum(map(len, heads[g].values())), acc=100 * mean(v))
                          for k, v in sorted(heads[g].items())} for g in heads}
    D["multi_head"] = h4
    D["updates_over_256_tokens"] = {
        f"A-{L}": 100 * mean(x["completion_tokens"] > 256 for t in runs["A", L, "full"][0][1].values()
                             for x in t["calls"] if x["kind"] == "update") for L in ("28K", "56K", "112K")}

    # ---------------------------------------------------------------- repeated full reads of group B at 28K
    files = [("2026-11-12_ABC_run-all", "Qwen-7B-5k-1k-infty"), ("2026-11-28_AB_skip", "Qwen-7B-full"),
             ("2026-11-29_B_skip-842", "Qwen-7B-full")]
    for d in ("2026-11-29_B_diag-040", "2026-11-29_B_diag-842", "2026-11-29_B_full-repeat"):
        for rel in manifest(d)["results"]:
            if rel.startswith("ruler_hqa_200/"):
                files.append((d, rel.split("/")[1][:-6]))
    v = [100 * mean(x["judge_sub_em"] for x in rows_by_id(d, "ruler_hqa_200", n + ".jsonl").values()) for d, n in files]
    D["B_28K_full_reads"] = dict(values=v, mean=mean(v), sd=(sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5)

    D["runs"] = {"-".join(k): {a: b for a, b in e.items() if not a.startswith("_")} for k, e in R.items()}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report_data.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(D, fh, indent=1)
    for k, e in D["runs"].items():
        print(f"{k:12s} sub_em {e['sub_em']:6.2f} strict {e['strict']:6.2f}"
              + (f" d {e['delta']:+7.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] p={e['p']:.4f}" if "delta" in e else " " * 40)
              + f" reads {e['reads']:5.2f} calls {e['calls']:5.2f} prompt {e['prompt_pct']:5.1f}% min {e['minutes']:5.1f}"
                f" ({e['minutes_pct']:5.1f}%) allev {e['all_evidence']:5.1f} forgot {e['forgotten']:4.1f} loss/upd {e['loss_per_update']:.1f}"
                f" wrong {e['in_memory_but_wrong']:.1f}")
    for k in ("reproduction", "boxed_7K", "evidence_split", "predicted_112K", "second_hop_A", "multi_head", "updates_over_256_tokens", "B_28K_full_reads"):
        print(k, json.dumps(D[k], default=str)[:3000])


if __name__ == "__main__":
    main()

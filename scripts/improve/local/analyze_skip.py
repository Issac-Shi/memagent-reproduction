"""Analyze a chunk-skipping run (scripts/improve/server/run_skip.sh) after downloading it.

For every group, length and configuration:
  - accuracy: sub_em and strict with 95% Wilson intervals;
  - paired comparison with the full-read run of the same group and length (same questions): difference with a 95%
    paired-bootstrap interval and an exact McNemar test; also question-only vs question+memory at the same rate;
  - efficiency: share of chunks skipped, model calls, prompt and completion tokens per question, wall-clock time,
    each also relative to full reading;
  - evidence: share of HotpotQA supporting sentences in chunks that were read (sentence recall) and share of
    questions with all supporting sentences read, from the reading traces; accuracy split by whether all evidence
    was read.
Optionally compares the full-read run with an earlier run of the same model on the same questions (run-to-run
variation, e.g. the reproduction).

Usage (repository root):
  python -I scripts/improve/local/analyze_skip.py <run dir> <eval dir> <HotpotQA dev parquet> <Qwen tokenizer.json>
         [--earlier <dir with ruler_hqa_<L>/<file>.jsonl>] [--json <output json>]
<run dir> is a downloaded run directory or results/<run id>; for the latter, wall-clock times come from its
manifest.json, which leaves out attempts that produced no results.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")]
from evidence import QwenTokenizer, chunk_offsets, evidence_chunks, load_dev, load_json  # noqa: E402
from mhm_metrics import cfg_sort_key, parse_cfg  # noqa: E402
from utils import normalize_answer  # noqa: E402

LABEL = {50: "7K", 100: "14K", 200: "28K", 400: "56K", 800: "112K"}
GROUP = {"MemoryAgent-7B": "A", "Qwen-7B": "B"}
EARLIER_FILE = {"A": "MemoryAgent-7B-5k-1k-infty", "B": "Qwen-7B-5k-1k-infty"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def paired(a, b, reps=10000, seed=0):
    """Difference of means b - a (in points) with a 95% paired-bootstrap interval, and the exact McNemar p-value."""
    n = len(a)
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    lo, hi = boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]
    gain = sum(1 for x, y in zip(a, b) if y > x)
    loss = sum(1 for x, y in zip(a, b) if y < x)
    m = gain + loss
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(0, min(gain, loss) + 1)) / 2 ** m) if m else 1.0
    return 100 * sum(diffs) / n, 100 * lo, 100 * hi, gain, loss, p


def strict(r):
    return 1.0 if r["pred"] and normalize_answer(r["answer"]) in normalize_answer(r["pred"]) else 0.0


def load_run(run_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "ruler_hqa_*", "*.jsonl"))):
        L = int(os.path.basename(os.path.dirname(f)).split("_")[-1])
        name = os.path.basename(f)[:-6]
        prefix, cfg = name.rsplit("-", 1)
        rows = {r["_id"]: r for r in load_json(f)}
        tpath = os.path.join(os.path.dirname(f), "traces", os.path.basename(f))
        traces = {t["_id"]: t for t in load_json(tpath)} if os.path.isfile(tpath) else {}
        runs[(GROUP.get(prefix, prefix), L, cfg)] = dict(rows=rows, traces=traces, name=name)
    timing = defaultdict(float)
    tpath = os.path.join(run_dir, "logs", "timing.tsv")
    mpath = os.path.join(run_dir, "manifest.json")
    if os.path.isfile(mpath):  # results/<run>: attempts that produced nothing (e.g. a crashed server) are left out
        for key, sec in json.load(open(mpath, encoding="utf-8")).get("eval_seconds", {}).items():
            name, L = key.rsplit("_", 1)
            timing[(name, int(L))] = float(sec)
    elif os.path.isfile(tpath):
        for line in open(tpath, encoding="utf-8"):
            name, L, _, t0, t1, _, _ = line.rstrip("\n").split("\t")
            timing[(name, int(L))] += int(t1) - int(t0)
    return runs, timing


def cfg_key(cfg):
    """Sort key of a configuration name (full, q30, qm30, ..., h4, q30h4): see mhm_metrics.cfg_sort_key."""
    return cfg_sort_key(cfg)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("eval_dir")
    ap.add_argument("dev")
    ap.add_argument("tokenizer")
    ap.add_argument("--earlier", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    runs, timing = load_run(a.run_dir)
    tok, dev = QwenTokenizer(a.tokenizer), load_dev(a.dev)
    lengths = sorted({L for _, L, _ in runs})
    items = {L: load_json(os.path.join(a.eval_dir, f"eval_{L}.json")) for L in lengths}
    ev = {}                                  # (L, _id) -> list of chunk sets, one per supporting sentence
    for L in lengths:
        for i, it in enumerate(items[L]):
            if any(i in r["rows"] for (g, LL, c), r in runs.items() if LL == L):
                ev[(L, i)] = (evidence_chunks(it, dev[it["index"]], tok), len(chunk_offsets(it["context"], tok)))

    out = []
    for g in sorted({g for g, _, _ in runs}):
        for L in lengths:
            cfgs = sorted([c for gg, LL, c in runs if gg == g and LL == L], key=cfg_key)
            if not cfgs:
                continue
            full = runs.get((g, L, "full"))
            print(f"\n## Group {g}, {LABEL.get(L, L)} (eval_{L})\n")
            print("| config | n | sub_em [95% CI] | strict | Δ sub_em vs full [95% CI] (gain/loss, McNemar p) | "
                  "skipped | calls/q | prompt tok/q | compl. tok/q | wall min | evidence recall | all evidence | "
                  "sub_em if all / not all evidence |")
            print("|" + "---|" * 13)
            base_eff = None
            for c in cfgs:
                r = runs[(g, L, c)]
                ids = sorted(r["rows"])
                n = len(ids)
                sub = [r["rows"][i]["judge_sub_em"] for i in ids]
                st = [strict(r["rows"][i]) for i in ids]
                lo, hi = wilson(sum(sub), n)
                calls = sum(r["rows"][i]["n_calls"] for i in ids) / n
                ptok = sum(r["rows"][i]["prompt_tokens"] for i in ids) / n
                ctok = sum(r["rows"][i]["completion_tokens"] for i in ids) / n
                nch = sum(r["rows"][i]["n_chunks"] for i in ids)
                nrd = sum(r["rows"][i]["n_read"] for i in ids)
                wall = timing.get((r["name"], L), 0) / 60
                hit = tot = allev = 0
                acc_all, acc_not = [], []
                for i, s in zip(ids, sub):
                    sets, n_chunks = ev[(L, i)]
                    t = r["traces"][i]
                    assert len(t["chunks"]) == n_chunks, f"chunking differs for {r['name']} question {i}"
                    read = {k for k, ch in enumerate(t["chunks"]) if ch["read"]}
                    h = [bool(e & read) for e in sets if e]
                    hit, tot = hit + sum(h), tot + len(h)
                    allev += all(h)
                    (acc_all if all(h) else acc_not).append(s)
                eff = dict(calls=calls, ptok=ptok, wall=wall)
                if c == "full":
                    base_eff = eff
                    delta = "—"
                else:
                    common = [i for i in ids if full and i in full["rows"]]
                    if common:
                        d, dlo, dhi, gain, loss, p = paired([full["rows"][i]["judge_sub_em"] for i in common],
                                                            [r["rows"][i]["judge_sub_em"] for i in common])
                        delta = f"{d:+.2f} [{dlo:+.2f}, {dhi:+.2f}] ({gain}/{loss}, p={p:.3f})"
                    else:  # no full read in this run directory (multi-head runs: see analyze_mhm.py)
                        delta = "—"
                rel = (lambda k: f" ({100 * eff[k] / base_eff[k]:.0f}%)" if base_eff and base_eff[k] else "")
                split = (f"{100 * sum(acc_all) / len(acc_all):.1f} / "
                         f"{(100 * sum(acc_not) / len(acc_not)) if acc_not else float('nan'):.1f} (n={len(acc_not)})")
                print(f"| {c} | {n} | {100 * sum(sub) / n:.2f} [{lo:.1f}, {hi:.1f}] | {100 * sum(st) / n:.2f} | {delta} | "
                      f"{100 * (1 - nrd / nch):.1f}% | {calls:.2f}{rel('calls')} | {ptok:,.0f}{rel('ptok')} | "
                      f"{ctok:,.0f} | {wall:.1f}{rel('wall')} | {100 * hit / tot:.1f}% | {100 * allev / n:.1f}% | {split} |")
                out.append(dict(group=g, length=L, config=c, n=n, sub_em=100 * sum(sub) / n, strict=100 * sum(st) / n,
                                skipped=100 * (1 - nrd / nch), calls=calls, prompt_tokens=ptok,
                                completion_tokens=ctok, wall_min=wall, sentence_recall=100 * hit / tot,
                                all_evidence=100 * allev / n))
            # question-only vs question + memory at the same rate
            rates = sorted({round(100 * parse_cfg(c)["skip_rate"]) for c in cfgs
                            if parse_cfg(c)["skip_query"] != "none" and parse_cfg(c)["heads"] == 1})
            lines = []
            for rate in rates:
                q, qm = runs.get((g, L, f"q{rate}")), runs.get((g, L, f"qm{rate}"))
                if q and qm:
                    common = sorted(set(q["rows"]) & set(qm["rows"]))
                    d, dlo, dhi, gain, loss, p = paired([q["rows"][i]["judge_sub_em"] for i in common],
                                                        [qm["rows"][i]["judge_sub_em"] for i in common])
                    lines.append(f"- {rate}% skip: question + memory minus question only = {d:+.2f} points "
                                 f"[{dlo:+.2f}, {dhi:+.2f}] ({gain} gained, {loss} lost, McNemar p={p:.3f})")
            if lines:
                print("\nQuestion + memory vs question only (paired, sub_em):")
                print("\n".join(lines))
            if a.earlier and full:
                f = os.path.join(a.earlier, f"ruler_hqa_{L}", EARLIER_FILE[g] + ".jsonl")
                if os.path.isfile(f):
                    old = {r["_id"]: r for r in load_json(f)}
                    common = sorted(set(old) & set(full["rows"]))
                    d, dlo, dhi, gain, loss, p = paired([old[i]["judge_sub_em"] for i in common],
                                                        [full["rows"][i]["judge_sub_em"] for i in common])
                    agree = sum(old[i]["judge_sub_em"] == full["rows"][i]["judge_sub_em"] for i in common)
                    print(f"\nFull read vs the earlier run on the same {len(common)} questions: "
                          f"{100 * sum(old[i]['judge_sub_em'] for i in common) / len(common):.2f} -> "
                          f"{100 * sum(full['rows'][i]['judge_sub_em'] for i in common) / len(common):.2f} "
                          f"({d:+.2f} [{dlo:+.2f}, {dhi:+.2f}], McNemar p={p:.3f}); same outcome on {agree} questions")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()

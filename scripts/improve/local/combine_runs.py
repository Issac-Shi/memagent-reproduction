"""Combine repeated complete runs of one group and length (group B varies a lot from run to run: 25-40 of 128
questions change between two runs of the same configuration).

For each configuration:
  - sub_em of each run, and the mean over runs with a 95% bootstrap interval over questions;
  - difference to the full read of the same run, then averaged over runs. Per question: (mean over runs of the
    configuration) - (mean over runs of the full read); 95% paired-bootstrap interval over questions and a
    sign-flip permutation p-value;
  - share of chunks skipped, model calls and prompt tokens per question, and share of questions with all supporting
    sentences read, each averaged over runs.
Also question + memory minus question only at each skip rate, computed the same way.

Usage (repository root):
  python -I scripts/improve/local/combine_runs.py <eval dir> <HotpotQA dev parquet> <Qwen tokenizer.json> <group>
         <L> <run dir> <run dir> [...]
Each run dir is results/<run id> or a downloaded run directory with ruler_hqa_<L>/ and its traces.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_skip import LABEL, cfg_key, load_run  # noqa: E402
from evidence import QwenTokenizer, evidence_chunks, load_dev, load_json  # noqa: E402


def boot_mean(x, reps=10000, seed=0):
    n = len(x)
    rng = random.Random(seed)
    b = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return 100 * sum(x) / n, 100 * b[int(0.025 * reps)], 100 * b[int(0.975 * reps) - 1]


def sign_flip_p(d, reps=10000, seed=1):
    rng = random.Random(seed)
    obs = abs(sum(d))
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(reps))
    return (hits + 1) / (reps + 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    eval_dir, dev_path, tok_path, group, L = sys.argv[1:6]
    L = int(L)
    run_dirs = sys.argv[6:]
    assert len(run_dirs) >= 2, "give at least two runs"
    tok, dev = QwenTokenizer(tok_path), load_dev(dev_path)
    items = load_json(os.path.join(eval_dir, f"eval_{L}.json"))
    ev = {i: evidence_chunks(it, dev[it["index"]], tok) for i, it in enumerate(items)}

    runs = []
    for d in run_dirs:
        r, timing = load_run(d)
        runs.append({c: v for (g, LL, c), v in r.items() if g == group and LL == L})
    cfgs = sorted(set.intersection(*(set(r) for r in runs)), key=cfg_key)
    assert "full" in cfgs, "every run needs a full read"
    ids = sorted(set.intersection(*(set(r["full"]["rows"]) for r in runs)))

    def correct(c):  # per question, mean over runs
        return [sum(r[c]["rows"][i]["judge_sub_em"] for r in runs) / len(runs) for i in ids]

    def all_ev(t):
        read = {k for k, ch in enumerate(t["chunks"]) if ch["read"]}
        return all(s & read for s in ev[t["_id"]] if s)

    print(f"## Group {group}, {LABEL.get(L, L)} (eval_{L}): {len(runs)} runs, {len(ids)} questions\n")
    print("Runs: " + "; ".join(f"{k + 1} = {d}" for k, d in enumerate(run_dirs)) + "\n")
    print("| config | sub_em per run | mean sub_em [95% CI] | Δ vs full per run | mean Δ vs full [95% CI], p | "
          "skipped | calls/q | prompt tok/q | all evidence |")
    print("|" + "---|" * 9)
    full = correct("full")
    base = None
    for c in cfgs:
        x = correct(c)
        per = [100 * sum(r[c]["rows"][i]["judge_sub_em"] for i in ids) / len(ids) for r in runs]
        per_full = [100 * sum(r["full"]["rows"][i]["judge_sub_em"] for i in ids) / len(ids) for r in runs]
        m, lo, hi = boot_mean(x)
        rows = [r[c]["rows"][i] for r in runs for i in ids]
        traces = [r[c]["traces"][i] for r in runs for i in ids]
        skipped = 100 * (1 - sum(r["n_read"] for r in rows) / sum(r["n_chunks"] for r in rows))
        calls = sum(r["n_calls"] for r in rows) / len(rows)
        ptok = sum(r["prompt_tokens"] for r in rows) / len(rows)
        if c == "full":
            base = ptok
            dcol = "—"
            dper = "—"
        else:
            d = [a - b for a, b in zip(x, full)]
            dm, dlo, dhi = boot_mean(d)
            dcol = f"{dm:+.2f} [{dlo:+.2f}, {dhi:+.2f}], p={sign_flip_p(d):.3f}"
            dper = " / ".join(f"{a - b:+.2f}" for a, b in zip(per, per_full))
        allev = 100 * sum(all_ev(t) for t in traces) / len(traces)
        print(f"| {c} | {' / '.join(f'{p:.2f}' for p in per)} | {m:.2f} [{lo:.1f}, {hi:.1f}] | {dper} | {dcol} | "
              f"{skipped:.1f}% | {calls:.2f} | {ptok:,.0f} ({100 * ptok / base:.0f}%) | {allev:.1f}% |")

    print("\nQuestion + memory minus question only (per question, mean over runs):")
    for rate in sorted({c[1:] for c in cfgs if c.startswith("q") and not c.startswith("qm")}):
        if f"qm{rate}" not in cfgs:
            continue
        d = [a - b for a, b in zip(correct(f"qm{rate}"), correct(f"q{rate}"))]
        dm, dlo, dhi = boot_mean(d)
        print(f"- {rate}% skip: {dm:+.2f} points [{dlo:+.2f}, {dhi:+.2f}], p={sign_flip_p(d):.3f}")


if __name__ == "__main__":
    main()

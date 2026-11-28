"""Check and summarize one run directory of the improvement experiments.

Layout:
  <run dir>/ruler_hqa_<L>/<name>.jsonl          result lines (the authors' format plus counts)
  <run dir>/ruler_hqa_<L>/traces/<name>.jsonl   reading traces
  <run dir>/logs/timing.tsv                     start and end of every evaluation attempt (optional)

Checks for every result file:
  - the expected number of questions, each _id once, and one trace per result line with a single configuration;
  - chunks read = all chunks without skipping, or the read budget n - round(r * n) with skip rate r;
  - model calls = chunks read + 1, one memory update per chunk read, and token usage on every call.
Prints a table: accuracy (sub_em, strict, no answer), chunks, chunks read, share skipped, calls, tokens per question
and wall-clock time. Exit code 1 if any check fails.

Usage: python check_run.py <run dir> [--expect 128] [--expect_files N] [--eval_dir <memory_eval>] [--imp_dir <improvements>]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def wall_seconds(run_dir):
    """(file name, length) -> total seconds over all attempts, from logs/timing.tsv."""
    out = defaultdict(float)
    path = os.path.join(run_dir, "logs", "timing.tsv")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                name, L, _, t0, t1, _, _ = line.rstrip("\n").split("\t")
                out[(name, int(L))] += int(t1) - int(t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--expect", type=int, default=128)
    ap.add_argument("--expect_files", type=int, default=None, help="number of result files the run should have")
    ap.add_argument("--eval_dir", default="/root/autodl-tmp/MemAgent/taskutils/memory_eval")
    ap.add_argument("--imp_dir", default="/root/autodl-tmp/improvements")
    a = ap.parse_args()
    sys.path[:0] = [a.imp_dir, a.eval_dir]
    from chunk_scoring import n_reads
    from utils import normalize_answer

    wall = wall_seconds(a.run_dir)
    errors, rows = [], []
    for f in sorted(glob.glob(os.path.join(a.run_dir, "ruler_hqa_*", "*.jsonl"))):
        L = int(os.path.basename(os.path.dirname(f)).split("_")[-1])
        name = os.path.basename(f)[:-6]
        tag = f"{name} @ {L}"
        res = load(f)
        tpath = os.path.join(os.path.dirname(f), "traces", os.path.basename(f))
        traces = load(tpath) if os.path.isfile(tpath) else []
        ids = sorted(r["_id"] for r in res)
        if ids != list(range(a.expect)):
            errors.append(f"{tag}: {len(res)} lines, {len(set(ids))} unique _id, expected 0-{a.expect - 1}")
        tmap = {t["_id"]: t for t in traces}
        if len(tmap) != len(traces) or set(tmap) != set(ids):
            errors.append(f"{tag}: traces do not match the result lines ({len(traces)} traces)")
        configs = {json.dumps(t["config"], sort_keys=True) for t in traces}
        if len(configs) != 1:
            errors.append(f"{tag}: {len(configs)} different configurations in the traces")
        bad_counts = no_usage = 0
        n_chunks = n_read = calls = p_tok = c_tok = 0
        for r in res:
            t = tmap.get(r["_id"])
            if t is None:
                continue
            cfg = t["config"]
            n, k = len(t["chunks"]), sum(c["read"] for c in t["chunks"])
            want = n if cfg["skip_query"] == "none" else n_reads(n, cfg["skip_rate"])
            if (k != want or r["n_read"] != k or r["n_chunks"] != n or r["n_calls"] != k + 1
                    or len(t["calls"]) != k + 1 or len(t["updates"]) != k):
                bad_counts += 1
            if any(c["prompt_tokens"] is None or c["completion_tokens"] is None for c in t["calls"]):
                no_usage += 1
            n_chunks, n_read, calls = n_chunks + n, n_read + k, calls + k + 1
            p_tok += r["prompt_tokens"]
            c_tok += r["completion_tokens"]
        if bad_counts:
            errors.append(f"{tag}: {bad_counts} questions with inconsistent chunk, read or call counts")
        if no_usage:
            errors.append(f"{tag}: {no_usage} questions with calls missing token usage")
        n = max(len(res), 1)
        rows.append(dict(
            name=name, L=L, n=len(res),
            sub_em=round(100 * sum(r["judge_sub_em"] for r in res) / n, 2),
            strict=round(100 * sum(1 for r in res if r["pred"] and
                                   normalize_answer(r["answer"]) in normalize_answer(r["pred"])) / n, 2),
            no_answer=sum(1 for r in res if not r["pred"]),
            chunks=round(n_chunks / n, 2), read=round(n_read / n, 2),
            skipped=round(100 * (1 - n_read / n_chunks), 1) if n_chunks else 0.0,
            calls=round(calls / n, 2), prompt_tok=round(p_tok / n), completion_tok=round(c_tok / n),
            wall_s=round(wall.get((name, L), 0.0)),
        ))

    if a.expect_files is not None and len(rows) != a.expect_files:
        errors.append(f"{len(rows)} result files, expected {a.expect_files}")
    cols = ["name", "L", "n", "sub_em", "strict", "no_answer", "chunks", "read", "skipped", "calls",
            "prompt_tok", "completion_tok", "wall_s"]
    print("  ".join(cols))
    for r in sorted(rows, key=lambda r: (r["L"], r["name"])):
        print("  ".join(str(r[c]) for c in cols))
    if errors:
        print("\nFAILED checks:")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    print(f"\nAll checks passed ({len(rows)} result files).")


if __name__ == "__main__":
    main()

"""Check and summarize one run directory of the improvement experiments.

Layout:
  <run dir>/ruler_hqa_<L>/<name>.jsonl          result lines (the authors' format plus counts)
  <run dir>/ruler_hqa_<L>/traces/<name>.jsonl   reading traces
  <run dir>/logs/timing.tsv                     start and end of every evaluation attempt (optional)

Checks for every result file:
  - the expected number of questions, each _id once, and one trace per result line with a single configuration;
  - the configuration in the traces is the one the file name says (full, q30, qm50, h4, q30h4, h4t256, ...);
  - chunks read = all chunks without skipping, or the read budget n - round(r * n) with skip rate r;
  - model calls = chunks read + 1, one memory update per chunk read, and token usage on every call;
  - memory heads: the k-th update of a question rewrites head k mod H (least recently updated head, ties to the
    lowest index), and each chunk record names the head its update rewrote.
Prints a table: accuracy (sub_em, strict, no answer), chunks, chunks read, share skipped, calls, tokens per question
and wall-clock time; for multi-head files also a second table: updates that hit their max_tokens (truncated),
updates containing memory tags (<memory_k>), median update length, and questions with a head never written.
With --criteria, multi-head files must also pass the pre-registered format criteria of Direction 2: truncated
updates <= max(5%, the single-memory rate of the same group and length on the test set: A 56K 7.8%, A 112K 17.3%), updates with
memory tags <= 5%, questions without an answer <= 3 per 32. Exit code 1 if any check fails.

Usage: python check_run.py <run dir> [--expect 128] [--expect_files N] [--eval_dir <memory_eval>] [--imp_dir <improvements>]
       [--criteria] [--max_new 1024]
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

NAME_RE = re.compile(r"^(full|(qm|q)(\d\d))?(h([1-9]\d?)(t([1-9]\d*))?)?$")
GROUP = {"MemoryAgent-7B": "A", "Qwen-7B": "B"}
# single-memory share of updates that hit max_tokens 1,024 on the test set, full read: A 28K 2.3%, A 56K 7.8%,
# B at most 0.1% (Direction 1 traces); A 112K 17.3% (results/2026-11-29_A_mhm-112K, recorded before its h4 file
# finished); the truncation limit is max(5%, this)
TRUNC_REF = {("A", 400): 7.8, ("A", 800): 17.3}
TAG_RE = re.compile(r"</?memory_\d")


def name_config(cfg, max_new):
    """Loop configuration that a file name's configuration part stands for, or None if it is not a valid name."""
    m = NAME_RE.match(cfg)
    if not cfg or not m or (m.group(1) == "full" and m.group(4)):
        return None
    return dict(skip_query=m.group(2) or "none", skip_rate=int(m.group(3)) / 100 if m.group(3) else 0.0,
                heads=int(m.group(5)) if m.group(5) else 1,
                head_tokens=int(m.group(7)) if m.group(7) else max_new)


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
    ap.add_argument("--criteria", action="store_true", help="apply the multi-head format criteria")
    ap.add_argument("--max_new", type=int, default=1024, help="RECURRENT_MAX_NEW of the run")
    a = ap.parse_args()
    sys.path[:0] = [a.imp_dir, a.eval_dir]
    from chunk_scoring import n_reads
    from utils import normalize_answer

    wall = wall_seconds(a.run_dir)
    errors, rows, mh_rows = [], [], []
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
        want_cfg = name_config(name.rsplit("-", 1)[-1], a.max_new)
        if want_cfg is None:
            errors.append(f"{tag}: the file name has no valid configuration part")
        elif traces:
            got = traces[0]["config"]
            if (got["skip_query"] != want_cfg["skip_query"] or abs(got["skip_rate"] - want_cfg["skip_rate"]) > 1e-9
                    or got["heads"] != want_cfg["heads"] or got["head_tokens"] != want_cfg["head_tokens"]):
                errors.append(f"{tag}: the configuration in the traces does not match the file name ({got})")
        bad_counts = no_usage = bad_heads = 0
        n_upd = truncated = tagged = unused = 0
        upd_tokens = []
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
            H = cfg["heads"]
            seq = [u["head"] for u in t["updates"]]
            read_chunks = [j for j, ch in enumerate(t["chunks"]) if ch["read"]]
            if (seq != [j % H for j in range(len(seq))] or [u["chunk"] for u in t["updates"]] != read_chunks
                    or [t["chunks"][j]["head"] for j in read_chunks] != seq
                    or any(ch["head"] is not None for ch in t["chunks"] if not ch["read"])):
                bad_heads += 1
            if H > 1:
                ups = [c for c in t["calls"] if c["kind"] == "update"]
                n_upd += len(ups)
                truncated += sum(1 for c in ups if (c["completion_tokens"] or 0) >= cfg["head_tokens"])
                upd_tokens += [c["completion_tokens"] or 0 for c in ups]
                tagged += sum(1 for u in t["updates"] if TAG_RE.search(u["memory"]))
                unused += len(set(seq)) < H
            n_chunks, n_read, calls = n_chunks + n, n_read + k, calls + k + 1
            p_tok += r["prompt_tokens"]
            c_tok += r["completion_tokens"]
        if bad_counts:
            errors.append(f"{tag}: {bad_counts} questions with inconsistent chunk, read or call counts")
        if no_usage:
            errors.append(f"{tag}: {no_usage} questions with calls missing token usage")
        if bad_heads:
            errors.append(f"{tag}: {bad_heads} questions whose updates do not follow the head order")
        n = max(len(res), 1)
        if want_cfg and want_cfg["heads"] > 1:
            no_ans = sum(1 for r in res if not r["pred"])
            mh = dict(name=name, L=L, heads=want_cfg["heads"], head_tokens=want_cfg["head_tokens"], updates=n_upd,
                      truncated=round(100 * truncated / max(n_upd, 1), 1), tagged=round(100 * tagged / max(n_upd, 1), 1),
                      no_answer=no_ans, median_update_tok=statistics.median(upd_tokens) if upd_tokens else 0,
                      unused_head=unused)
            mh_rows.append(mh)
            if a.criteria:
                limit = max(5.0, TRUNC_REF.get((GROUP.get(name.rsplit("-", 1)[0]), L), 0.0))
                if mh["truncated"] > limit:
                    errors.append(f"{tag}: {mh['truncated']}% of updates hit max_tokens (limit {limit}%)")
                if mh["tagged"] > 5.0:
                    errors.append(f"{tag}: {mh['tagged']}% of updates contain memory tags (limit 5%)")
                if no_ans > 3 * len(res) // 32:
                    errors.append(f"{tag}: {no_ans} questions without an answer (limit {3 * len(res) // 32})")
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
    if mh_rows:
        mcols = ["name", "L", "heads", "head_tokens", "updates", "truncated", "tagged", "no_answer",
                 "median_update_tok", "unused_head"]
        print("\nMulti-head files (truncated and tagged: % of updates; unused_head: questions with a head never "
              "written)" + (", format criteria applied" if a.criteria else "") + ":")
        print("  ".join(mcols))
        for r in sorted(mh_rows, key=lambda r: (r["L"], r["name"])):
            print("  ".join(str(r[c]) for c in mcols))
    if errors:
        print("\nFAILED checks:")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    print(f"\nAll checks passed ({len(rows)} result files).")


if __name__ == "__main__":
    main()

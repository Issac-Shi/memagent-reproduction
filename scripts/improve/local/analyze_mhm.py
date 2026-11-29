"""Direction 2 (multi-head memory) analysis, as pre-registered before the runs.

Loads any number of run directories (results/<run id> or downloaded ones) and pools their result files by group,
length and configuration; a configuration found in several directories counts as repeated runs (group B: two
runs). Per question, each configuration is the mean over its runs. Comparisons are paired over questions:
mean difference, 95% bootstrap interval (10,000 resamples) and a sign-flip permutation p-value (10,000), the same
as combine_runs.py.

  1. Primary tests (group B, 56K, h4 minus full read), Holm-adjusted together:
       P1 forgetting: per question, the share of its runs in which the answer was in the memory at some update but
          not in the final memory (yes/no questions left out);
       P2 accuracy: sub_em.
  2. Secondary comparisons for every group and length that has the configurations: h4 vs full, q30h4 vs full,
     q30h4 vs q30, q30h4 vs h4, and the interaction (q30h4 - q30) - (h4 - full); sub_em, strict and forgetting.
  3. Per configuration (pooled over question-runs): sub_em and strict (means over runs), capture (MCR), retention
     (MRR = retained / captured), forgotten, per-update loss rate, updates after capture, rewrites of the capturing
     head after capture, per-head-rewrite loss rate, answers copied to another head, final answer only in other
     heads, "answer in memory but wrong", calls, prompt and completion tokens and wall-clock time (relative to the
     full read), and for multi-head runs the truncated updates, updates with memory tags and head overlap.
  4. Checks: q30h4 reads the same chunks as q30 (question-only scores do not depend on the memory).
  5. Gap decomposition (single memory, full read): A - B in sub_em split, in this order, into forgetting (B with
     A's retention), capture (also A's capture) and the final answer step (the rest); and the share of the
     forgetting part that B's h4 recovers.
  6. Reproduction check at 112K: A's full read against the paper's range 76.56-79.69, +-3 points.

Usage (repository root):
  python -I scripts/improve/local/analyze_mhm.py <eval dir> <run dir>... [--json <out>] [--retention_json <out>]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")]
from analyze_skip import LABEL, load_run, strict  # noqa: E402
from combine_runs import boot_mean, sign_flip_p  # noqa: E402
from evidence import load_json  # noqa: E402
from mhm_metrics import cfg_sort_key, gold, head_overlap, parse_cfg, trace_metrics  # noqa: E402

TAG_RE = re.compile(r"</?memory_\d")
PAPER_112K = (76.56, 79.69)   # A at 112K: PI-Mem's re-run and arXiv v1 Table 2 / ICLR Table 1
COMPARISONS = [("h4", "full"), ("q30h4", "full"), ("q30h4", "q30"), ("q30h4", "h4")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def paired(x, y):
    """y - x per question (values in [0, 1]): mean, 95% bootstrap interval (points), sign-flip p."""
    d = [b - a for a, b in zip(x, y)]
    m, lo, hi = boot_mean(d)
    return dict(diff=round(m, 2), lo=round(lo, 2), hi=round(hi, 2), p=round(sign_flip_p(d), 4), n=len(d))


def fmt(c):
    return f"{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}], p={c['p']:.4f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--retention_json", default=None, help="per-configuration memory metrics only")
    a = ap.parse_args()

    runs = defaultdict(list)       # (group, L, cfg) -> list of {rows, traces, name, wall}
    for d in a.run_dirs:
        r, timing = load_run(d)
        for (g, L, c), v in r.items():
            v["wall"] = timing.get((v["name"], L), 0.0)
            v["dir"] = d
            runs[(g, L, c)].append(v)
    lengths = sorted({L for _, L, _ in runs})
    items = {L: load_json(os.path.join(a.eval_dir, f"eval_{L}.json")) for L in lengths}
    out = dict(runs={f"{g}-{L}-{c}": [v["dir"] for v in vs] for (g, L, c), vs in sorted(runs.items())},
               configs=[], comparisons=[], primary=None, checks=[], gap=[], repro_112k=None)

    def ids_of(key):
        return sorted(set.intersection(*(set(v["rows"]) for v in runs[key])))

    def per_question(key, ids, f):
        """Per question: mean over runs of f(row, trace, item); None values (yes/no) give None."""
        g, L, c = key
        res = []
        for i in ids:
            vals = [f(v["rows"][i], v["traces"].get(i), items[L][i]) for v in runs[key]]
            res.append(None if any(x is None for x in vals) else sum(vals) / len(vals))
        return res

    def forgot(row, t, item):
        ans = gold(item)
        if ans is None:
            return None
        m = trace_metrics(t, ans)
        return float(m["captured"] and not m["retained"])

    metrics = dict(sub_em=lambda r, t, it: r["judge_sub_em"], strict=lambda r, t, it: strict(r), forgotten=forgot)

    def compare(new, base):
        ids = sorted(set(ids_of(new)) & set(ids_of(base)))
        res = {}
        for name, f in metrics.items():
            x, y = per_question(base, ids, f), per_question(new, ids, f)
            keep = [(p, q) for p, q in zip(x, y) if p is not None and q is not None]
            res[name] = paired([p for p, _ in keep], [q for _, q in keep]) if keep else None
        return res

    # 3. per-configuration table
    for (g, L, c) in sorted(runs, key=lambda k: (k[0], k[1], cfg_sort_key(k[2]))):
        vs = runs[(g, L, c)]
        ids = ids_of((g, L, c))
        cfg = parse_cfg(c)
        rows = [v["rows"][i] for v in vs for i in ids]
        traces = [v["traces"][i] for v in vs for i in ids]
        agg = defaultdict(float)
        n = capt = kept = 0
        after, head_after, copied, only_other, wrong_kept = [], [], 0, 0, 0
        acc_case = {"retained": [], "lost": [], "never": []}
        for row, t in zip(rows, traces):
            ans = gold(items[L][t["_id"]])
            if ans is None:
                continue
            m = trace_metrics(t, ans)
            n += 1
            for k in ("risk", "drop", "head_risk", "head_drop"):
                agg[k] += m[k]
            case = "retained" if m["retained"] else "lost" if m["captured"] else "never"
            acc_case[case].append(row["judge_sub_em"])
            if m["captured"]:
                capt += 1
                kept += m["retained"]
                after.append(m["updates_after_capture"])
                head_after.append(m["capturing_head_rewrites"])
                copied += m["copied"]
                only_other += m["final_only_other_heads"]
                wrong_kept += m["retained"] and not row["judge_sub_em"]
        ups = [cl for t in traces for cl in t["calls"] if cl["kind"] == "update"]
        upd = [u for t in traces for u in t["updates"]]
        ov = [x for x in (head_overlap(t) for t in traces) if x is not None]
        full = runs.get((g, L, "full"))
        ptok = sum(r["prompt_tokens"] for r in rows) / len(rows)
        wall = sum(v["wall"] for v in vs) / len(vs) / 60
        base_ptok = base_wall = None
        if full:
            fids = ids_of((g, L, "full"))
            base_ptok = sum(v["rows"][i]["prompt_tokens"] for v in full for i in fids) / (len(full) * len(fids))
            base_wall = sum(v["wall"] for v in full) / len(full) / 60
        rec = dict(
            key=f"{g}-{L}-{c}", group=g, length=L, config=c, heads=cfg["heads"], runs=len(vs), n=len(ids),
            sub_em=round(100 * sum(r["judge_sub_em"] for r in rows) / len(rows), 2),
            strict=round(100 * sum(strict(r) for r in rows) / len(rows), 2),
            no_answer=round(sum(1 for r in rows if not r["pred"]) / len(vs), 1),
            n_memory=n, captured=round(100 * capt / n, 1), retained=round(100 * kept / n, 1),
            forgotten=round(100 * (capt - kept) / n, 1),
            mrr=round(100 * kept / capt, 1) if capt else None,
            lost_of_captured=round(100 * (capt - kept) / capt, 1) if capt else None,
            loss_per_update=round(100 * agg["drop"] / agg["risk"], 1) if agg["risk"] else None,
            loss_per_head_rewrite=round(100 * agg["head_drop"] / agg["head_risk"], 1) if agg["head_risk"] else None,
            updates_after_capture=round(sum(after) / len(after), 2) if after else None,
            capturing_head_rewrites=round(sum(head_after) / len(head_after), 2) if head_after else None,
            copied=round(100 * copied / capt, 1) if capt else None,
            final_only_other_heads=round(100 * only_other / capt, 1) if capt else None,
            in_memory_but_wrong=round(100 * wrong_kept / kept, 1) if kept else None,
            **{f"acc_{k}": (round(100 * sum(v) / len(v), 1) if v else None) for k, v in acc_case.items()},
            calls=round(sum(r["n_calls"] for r in rows) / len(rows), 2), prompt_tokens=round(ptok),
            completion_tokens=round(sum(r["completion_tokens"] for r in rows) / len(rows)),
            prompt_pct=round(100 * ptok / base_ptok, 1) if base_ptok else None,
            wall_min=round(wall, 1), wall_pct=round(100 * wall / base_wall, 1) if base_wall else None,
            truncated=round(100 * sum(1 for cl in ups if cl["completion_tokens"] >= cfg["head_tokens"]) / len(ups), 1),
            tagged=round(100 * sum(1 for u in upd if TAG_RE.search(u["memory"])) / len(upd), 1),
            head_overlap=round(sum(ov) / len(ov), 3) if ov else None)
        out["configs"].append(rec)

    # 1. primary tests
    pk_new, pk_base = ("B", 400, "h4"), ("B", 400, "full")
    if pk_new in runs and pk_base in runs:
        c = compare(pk_new, pk_base)
        adj = holm([c["forgotten"]["p"], c["sub_em"]["p"]])
        out["primary"] = dict(P1_forgotten=dict(**c["forgotten"], p_holm=round(adj[0], 4), reject=adj[0] < 0.05),
                              P2_sub_em=dict(**c["sub_em"], p_holm=round(adj[1], 4), reject=adj[1] < 0.05),
                              runs_new=len(runs[pk_new]), runs_base=len(runs[pk_base]))

    # 2. secondary comparisons
    for g in sorted({k[0] for k in runs}):
        for L in lengths:
            for new, base in COMPARISONS:
                if (g, L, new) in runs and (g, L, base) in runs:
                    out["comparisons"].append(dict(group=g, length=L, new=new, base=base,
                                                   **compare((g, L, new), (g, L, base))))
            keys = [(g, L, c) for c in ("full", "q30", "h4", "q30h4")]
            if all(k in runs for k in keys):
                ids = sorted(set.intersection(*(set(ids_of(k)) for k in keys)))
                v = {k[2]: per_question(k, ids, metrics["sub_em"]) for k in keys}
                inter = [(a - b) - (c - d) for a, b, c, d in zip(v["q30h4"], v["q30"], v["h4"], v["full"])]
                m, lo, hi = boot_mean(inter)
                out["comparisons"].append(dict(group=g, length=L, new="interaction", base="(q30h4-q30)-(h4-full)",
                                               sub_em=dict(diff=round(m, 2), lo=round(lo, 2), hi=round(hi, 2),
                                                           p=round(sign_flip_p(inter), 4), n=len(inter))))
            # 4. q30h4 reads what q30 reads
            if (g, L, "q30") in runs and (g, L, "q30h4") in runs:
                reads = lambda v, i: tuple(ch["read"] for ch in v["traces"][i]["chunks"])  # noqa: E731
                base = {i: reads(runs[(g, L, "q30")][0], i) for i in ids_of((g, L, "q30"))}
                same = tot = 0
                for v in runs[(g, L, "q30h4")]:
                    for i in v["traces"]:
                        tot += 1
                        same += reads(v, i) == base.get(i)
                out["checks"].append(dict(check=f"{g} {LABEL.get(L, L)}: q30h4 reads the same chunks as q30",
                                          same=same, total=tot, ok=same == tot))

    # 5. gap decomposition (full reads, single memory)
    by_key = {r["key"]: r for r in out["configs"]}

    def params(r):  # capture, retention, sub_em if retained / lost / never captured (None if undefined)
        if r is None or r["mrr"] is None or r["acc_retained"] is None:
            return None
        return [r["captured"] / 100, r["mrr"] / 100, r["acc_retained"] / 100, (r["acc_lost"] or 0) / 100,
                (r["acc_never"] or 0) / 100]

    def acc(cap, mrr, ar, al, an):
        return cap * (mrr * ar + (1 - mrr) * al) + (1 - cap) * an

    for L in lengths:
        pa, pb = params(by_key.get(f"A-{L}-full")), params(by_key.get(f"B-{L}-full"))
        if not (pa and pb):
            continue
        b0 = acc(*pb)
        b1 = acc(pb[0], pa[1], *pb[2:])                    # A's retention
        b2 = acc(pa[0], pa[1], *pb[2:])                    # and A's capture
        a0 = acc(*pa)
        g = dict(length=L, A=round(100 * a0, 1), B=round(100 * b0, 1), gap=round(100 * (a0 - b0), 1),
                 forgetting=round(100 * (b1 - b0), 1), capture=round(100 * (b2 - b1), 1),
                 final_step=round(100 * (a0 - b2), 1))
        ph = params(by_key.get(f"B-{L}-h4"))
        if ph:
            bh = acc(*ph)
            g["B_h4"] = round(100 * bh, 1)
            g["h4_recovers_of_forgetting"] = round(100 * (bh - b0) / (b1 - b0), 1) if b1 != b0 else None
        out["gap"].append(g)

    # 6. reproduction check at 112K
    r = by_key.get("A-800-full")
    if r:
        lo, hi = PAPER_112K[0] - 3, PAPER_112K[1] + 3
        out["repro_112k"] = dict(sub_em=r["sub_em"], range=[lo, hi], ok=lo <= r["sub_em"] <= hi)

    # ---- print
    if out["primary"]:
        p = out["primary"]
        print(f"## Primary tests: group B, 56K, h4 minus full read ({p['runs_new']} and {p['runs_base']} runs)\n")
        for k in ("P1_forgotten", "P2_sub_em"):
            c = p[k]
            print(f"- {k}: {fmt(c)}, Holm p={c['p_holm']:.4f} -> {'significant' if c['reject'] else 'not significant'}"
                  f" (n={c['n']})")
    print("\n## Comparisons (per question, mean over runs; points)\n")
    print("| group | length | comparison | sub_em | strict | forgotten |")
    print("|---|---|---|---|---|---|")
    for c in out["comparisons"]:
        cell = lambda k: fmt(c[k]) if c.get(k) else "—"  # noqa: E731
        print(f"| {c['group']} | {LABEL.get(c['length'], c['length'])} | {c['new']} vs {c['base']} | {cell('sub_em')} | "
              f"{cell('strict')} | {cell('forgotten')} |")
    cols = ["key", "runs", "sub_em", "strict", "no_answer", "captured", "mrr", "forgotten", "loss_per_update",
            "loss_per_head_rewrite", "updates_after_capture", "capturing_head_rewrites", "copied",
            "final_only_other_heads", "in_memory_but_wrong", "calls", "prompt_pct", "wall_min", "wall_pct",
            "truncated", "tagged", "head_overlap"]
    print("\n## Configurations (memory metrics pooled over question-runs, yes/no left out; % unless noted)\n")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in out["configs"]:
        print("| " + " | ".join("—" if r[k] is None else str(r[k]) for k in cols) + " |")
    if out["checks"]:
        print("\n## Checks\n")
        for c in out["checks"]:
            print(f"- {c['check']}: {c['same']}/{c['total']} {'OK' if c['ok'] else 'FAILED'}")
    if out["gap"]:
        print("\n## A - B gap, full read (sub_em of non-yes/no questions; forgetting, then capture, then final step)\n")
        for g in out["gap"]:
            extra = (f"; B h4 {g['B_h4']}, recovers {g['h4_recovers_of_forgetting']}% of the forgetting part"
                     if "B_h4" in g else "")
            print(f"- {LABEL.get(g['length'], g['length'])}: A {g['A']}, B {g['B']}, gap {g['gap']} = forgetting "
                  f"{g['forgetting']} + capture {g['capture']} + final step {g['final_step']}{extra}")
    if out["repro_112k"]:
        r = out["repro_112k"]
        print(f"\n## 112K reproduction check: A full read {r['sub_em']} in [{r['range'][0]:.2f}, {r['range'][1]:.2f}]: "
              f"{'OK' if r['ok'] else 'OUTSIDE'}")
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    if a.retention_json:
        keep = ["key", "n_memory", "captured", "retained", "forgotten", "lost_of_captured", "loss_per_update",
                "updates_after_capture", "acc_retained", "acc_lost", "acc_never"]
        with open(a.retention_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump([{k: r[k] for k in keep} for r in out["configs"]], f, indent=1)


if __name__ == "__main__":
    main()

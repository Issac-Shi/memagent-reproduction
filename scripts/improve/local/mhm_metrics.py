"""Configuration names and memory metrics for single- and multi-head reading traces.

Configuration names (as in scripts/improve/server/run_skip.sh): full; q<rate> or qm<rate> (question-only or
question + memory query, skip rate in percent); then optionally h<heads> and t<max tokens per memory update>,
e.g. h4, q30h4, h4t256.

A trace records, for each memory update, the head it rewrote and that head's new content. memory_states()
rebuilds the whole memory (all heads) after every update; with one head this is the recorded memory itself.
Answer-in-memory uses the authors' normalize_answer: the normalized gold answer is a substring of a head's
normalized text. Yes/no answers are left out of the memory metrics.
"""
import re

from utils import normalize_answer

# utils.recurrent.NO_MEMORY of the authors' code (not imported: utils.recurrent imports utils.envs, which prints
# environment variables); tests/test_loop_mock.py checks that the two are equal.
NO_MEMORY = "No previous memory"

NAME_RE = re.compile(r"^(full|(qm|q)(\d\d))?(h([1-9]\d?)(t([1-9]\d*))?)?$")


def parse_cfg(cfg, max_new=1024):
    m = NAME_RE.match(cfg)
    if not cfg or not m or (m.group(1) == "full" and m.group(4)):
        raise ValueError(f"not a configuration name: {cfg!r}")
    return dict(skip_query=m.group(2) or "none", skip_rate=int(m.group(3)) / 100 if m.group(3) else 0.0,
                heads=int(m.group(5)) if m.group(5) else 1,
                head_tokens=int(m.group(7)) if m.group(7) else max_new)


def cfg_sort_key(cfg):
    """Single head before multi-head; within the same heads: full read first, then by skip rate, q before qm."""
    p = parse_cfg(cfg)
    return (p["heads"], p["head_tokens"], p["skip_query"] != "none", round(100 * p["skip_rate"]), p["skip_query"])


def memory_states(trace):
    """List of head lists: the whole memory after each update."""
    heads = [NO_MEMORY] * trace["config"]["heads"]
    out = []
    for u in trace["updates"]:
        heads[u["head"]] = u["memory"]
        out.append(list(heads))
    return out


def gold(item):
    """Normalized gold answer, or None for yes/no (and empty) answers."""
    ans = normalize_answer(item["answers"][0])
    return None if ans in ("yes", "no") or not ans else ans


def answer_heads(heads, ans):
    return [k for k, m in enumerate(heads) if ans in normalize_answer(m)]


def trace_metrics(trace, ans):
    """Memory metrics of one question-run (ans: normalized gold answer, not yes/no)."""
    states = memory_states(trace)
    where = [answer_heads(h, ans) for h in states]
    s = [bool(w) for w in where]
    upd_heads = [u["head"] for u in trace["updates"]]
    r = dict(updates=len(s), captured=any(s), retained=bool(s and s[-1]),
             risk=0, drop=0, head_risk=0, head_drop=0)
    for j in range(1, len(s)):
        if s[j - 1]:                      # the answer was in the memory before update j
            r["risk"] += 1
            r["drop"] += not s[j]
        h = upd_heads[j]
        if h in where[j - 1]:             # update j rewrote a head that held the answer
            r["head_risk"] += 1
            r["head_drop"] += h not in where[j]
    if r["captured"]:
        k = s.index(True)
        h0 = upd_heads[k]                 # the answer entered the memory through the head rewritten at update k
        r["updates_after_capture"] = len(s) - 1 - k
        r["capturing_head_rewrites"] = sum(1 for h in upd_heads[k + 1:] if h == h0)
        r["copied"] = any(len(w) > 1 for w in where[k:])
        r["final_only_other_heads"] = bool(where[-1]) and h0 not in where[-1]
    return r


def head_overlap(trace):
    """Mean pairwise Jaccard similarity of the word sets of the final heads that were written (None if < 2)."""
    final = memory_states(trace)[-1] if trace["updates"] else []
    sets = [set(normalize_answer(m).split()) for m in final if m != NO_MEMORY]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:] if a or b]
    if not pairs:
        return None
    return sum(len(a & b) / len(a | b) for a, b in pairs) / len(pairs)

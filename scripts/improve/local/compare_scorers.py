"""Compare chunk-scoring variants by evidence recall, offline, on the validation set.

Question-only query: plain BM25, Porter stemming, title weights 2/3/5, and stemming with each title weight.
Question-plus-memory query: the three ways to combine the question and memory scores (sum, max, concat), with an
idealized memory that holds exactly the supporting sentences of the chunks read so far (the real memory comes from
the model, so it cannot be simulated offline). It is an upper bound for each combination, used only to rank them.

For each variant, length and target skip rate we report the share of supporting sentences in read chunks
(sentence recall) and the share of questions with all supporting sentences in read chunks (all-evidence rate).

Usage (repository root):
  python -I scripts/improve/local/compare_scorers.py <eval dir> <HotpotQA dev parquet> <Qwen tokenizer.json> [lengths]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "improvements")]
from chunk_scoring import ChunkScorer, n_reads, read_current                                   # noqa: E402
from evidence import QwenTokenizer, chunk_offsets, chunk_texts, load_dev, load_json, supporting_sentences  # noqa: E402

RATES = (0.3, 0.5, 0.7)
LABEL = {200: "28K", 400: "56K", 800: "112K"}
Q_VARIANTS = [("bm25", {})] + [("stem", {"stem": True})] + \
             [(f"title{w}", {"title_weight": w}) for w in (2, 3, 5)] + \
             [(f"stem+title{w}", {"stem": True, "title_weight": w}) for w in (2, 3, 5)]
COMBINES = ("sum", "max", "concat")


def reads(scorer, n, rate, sents=None):
    """Chunks read under the read budget; with sents, the query is question + idealized memory."""
    budget, read, mem = n_reads(n, rate), set(), []
    for i in range(n):
        rest = scorer.chunk_scores(start=i) if sents is None else scorer.chunk_scores(memory=" ".join(mem), start=i)
        if read_current(rest, budget):
            read.add(i)
            budget -= 1
            if sents is not None:
                mem += [t for ch, t in sents if i in ch]
    return read


def prepare(items, dev, tok):
    out = []
    for it in items:
        chunks = chunk_texts(it["context"], tok)
        spans = chunk_offsets(it["context"], tok)
        ctx = it["context"].strip()
        sents = [({i for i, (a, b) in enumerate(spans) if a < e and s < b}, ctx[s:e])
                 for _, _, s, e in supporting_sentences(it, dev[it["index"]]) if s is not None]
        out.append((it["input"], chunks, sents))
    return out


def evaluate(prep, rate, kwargs, ideal):
    hit = total = all_ev = 0
    for q, chunks, sents in prep:
        rd = reads(ChunkScorer(chunks, q, **kwargs), len(chunks), rate, sents if ideal else None)
        h = [bool(ch & rd) for ch, _ in sents]
        hit, total, all_ev = hit + sum(h), total + len(h), all_ev + all(h)
    return 100 * hit / total, 100 * all_ev / len(prep)


def main(eval_dir, dev_path, tok_path, lengths):
    tok, dev = QwenTokenizer(tok_path), load_dev(dev_path)
    prep = {L: prepare(load_json(os.path.join(eval_dir, f"eval_{L}.json")), dev, tok) for L in lengths}
    best_q = None
    for title, variants, ideal in (("question only", Q_VARIANTS, False),
                                   ("question + idealized memory", None, True)):
        if variants is None:   # combinations on top of plain BM25 and of the best question-only variant
            bases = [("bm25", {})] + ([best_q] if best_q[0] != "bm25" else [])
            variants = [(f"{b}/{c}", dict(kw, combine=c)) for b, kw in bases for c in COMBINES]
        print(f"\n== {title}: sentence recall / all-evidence rate (%)")
        print(f"{'variant':16s}" + "".join(f"{LABEL[L] + ' ' + str(int(r * 100)) + '%':>15s}" for L in lengths for r in RATES))
        mean_all = {}
        for name, kw in variants:
            cells, alls = [], []
            for L in lengths:
                for r in RATES:
                    rec, alle = evaluate(prep[L], r, kw, ideal)
                    cells.append(f"{rec:6.1f} /{alle:5.1f}")
                    if r == 0.5:
                        alls.append(alle)
            mean_all[name] = sum(alls) / len(alls)
            print(f"{name:16s}" + "".join(f"{c:>15s}" for c in cells), flush=True)
        print("mean all-evidence rate at 50% skip over lengths: " +
              ", ".join(f"{k} {v:.1f}" for k, v in sorted(mean_all.items(), key=lambda x: -x[1])))
        if not ideal:
            best_name = max(mean_all, key=mean_all.get)
            best_q = (best_name, dict(Q_VARIANTS)[best_name])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], [int(x) for x in a[3:]] or [200, 400, 800])

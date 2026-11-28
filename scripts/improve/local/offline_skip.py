"""Evidence recall of question-only chunk skipping, computed offline (no model calls).

With the question-only query the chunks read do not depend on the model, so we can compute them from the data
alone: for each question, the n_read highest-scoring chunks under BM25 (improvements/chunk_scoring.py). We report
  - sentence recall: share of supporting sentences that lie in a read chunk;
  - all-evidence rate: share of questions whose supporting sentences all lie in read chunks;
and the same for random skipping at the same rate (mean of 200 random draws per question).

Usage (repository root):
  python -I scripts/improve/local/offline_skip.py <eval dir> <HotpotQA dev parquet> <Qwen tokenizer.json> [lengths]
  e.g. python -I scripts/improve/local/offline_skip.py downloads/hotpotqa_eval \
         downloads/hotpot_dev/validation-00000-of-00001.parquet downloads/qwen_tokenizer/tokenizer.json 200 400 800
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "improvements")]
from chunk_scoring import ChunkScorer, n_reads, read_current          # noqa: E402
from evidence import QwenTokenizer, chunk_offsets, chunk_texts, evidence_chunks, load_dev, load_json   # noqa: E402

RATES = (0.3, 0.5, 0.7)
LABEL = {50: "7K", 100: "14K", 200: "28K", 400: "56K", 800: "112K"}


def bm25_reads(chunks, question, rate):
    scores = ChunkScorer(chunks, question).chunk_scores()
    budget, read = n_reads(len(chunks), rate), set()
    for i in range(len(chunks)):
        if read_current(scores[i:], budget):
            read.add(i)
            budget -= 1
    return read


def recall(ev, read):
    hit = [bool(e & read) for e in ev]
    return sum(hit), all(hit)


def main(eval_dir, dev_path, tok_path, lengths):
    tok = QwenTokenizer(tok_path)
    dev = load_dev(dev_path)
    rng = random.Random(0)
    print("length  rate  skipped  BM25 sent. recall  BM25 all-evidence  random sent. recall  random all-evidence")
    for L in lengths:
        items = load_json(os.path.join(eval_dir, f"eval_{L}.json"))
        prepared, n_missing, n_chunk_ev, n_split = [], 0, [], 0
        for it in items:
            chunks = chunk_texts(it["context"], tok)
            spans = chunk_offsets(it["context"], tok)
            assert len(spans) == len(chunks)
            if "".join(chunks) == it["context"].strip():      # offsets agree with the decoded chunks
                assert [b - a for a, b in spans] == [len(c) for c in chunks]
            else:
                n_split += 1
            ev = evidence_chunks(it, dev[it["index"]], tok)
            n_missing += sum(not e for e in ev)
            ev = [e for e in ev if e]
            n_chunk_ev.append(len(set().union(*ev)))
            prepared.append((it, chunks, ev))
        n_sent = sum(len(ev) for _, _, ev in prepared)
        n_chunks = [len(c) for _, c, _ in prepared]
        print(f"# {LABEL.get(L, L)}: {len(items)} questions, {sum(n_chunks) / len(n_chunks):.1f} chunks per question, "
              f"{n_sent} supporting sentences found ({n_missing} not found), "
              f"{sum(n_chunk_ev) / len(n_chunk_ev):.2f} chunks with evidence per question; "
              f"{n_split} questions with a character split at a chunk boundary")
        for rate in RATES:
            b_sent = b_all = r_sent = r_all = skipped = 0
            for it, chunks, ev in prepared:
                n = len(chunks)
                k = n_reads(n, rate)
                skipped += n - k
                s, a = recall(ev, bm25_reads(chunks, it["input"], rate))
                b_sent += s
                b_all += a
                for _ in range(200):
                    s, a = recall(ev, set(rng.sample(range(n), k)))
                    r_sent += s / 200
                    r_all += a / 200
            nq = len(prepared)
            print(f"{LABEL.get(L, L):>6}  {rate:.1f}  {100 * skipped / sum(n_chunks):6.1f}%  "
                  f"{100 * b_sent / n_sent:17.1f}%  {100 * b_all / nq:16.1f}%  "
                  f"{100 * r_sent / n_sent:18.1f}%  {100 * r_all / nq:18.1f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], [int(x) for x in a[3:]] or [200, 400])

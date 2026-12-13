"""Build a validation set disjoint from the 128 test questions, in the same format and by the same procedure.

The test files were made by the authors' taskutils/memory_data/different_docs_eval.py from the HotpotQA dev set
(distractor setting):
  - every unique paragraph "<title>\\n<sentences joined>" of the dev set is a candidate document (sorted);
  - a question's documents are its own HotpotQA paragraphs (2 supporting + 8 distractors, in HotpotQA order) plus
    paragraphs drawn at random from all others, then shuffled with random.Random(4), the same seed for every
    question. So in every question of a given length the own paragraphs sit at the same positions;
  - the context is "Document k:\\n<document>" joined by blank lines.
The test questions are dev rows 1-192 that passed the authors' filter: 122 bridge and 6 comparison questions, one
with a yes/no answer. We take dev rows after 192 in order, skip yes/no answers, and keep the first 122 bridge and
6 comparison questions. The random draw of extra paragraphs is seeded per question (the authors' was not seeded
reproducibly).

The output files are named eval_<num_docs>.json, so the evaluation code can read them with DATAROOT set to the
output directory.

Usage (repository root):
  python -I scripts/improve/local/build_validation.py <HotpotQA dev parquet> <test eval dir> <output dir> [num_docs ...]
"""
import json
import os
import random
import sys

N_BRIDGE, N_COMPARISON = 122, 6
FIRST_ROW = 193          # the test questions come from dev rows 1-192
SEED = 20261128


def paragraphs(row):
    return [f"{t}\n{''.join(s)}" for t, s in zip(row.context["title"], row.context["sentences"])]


def select(df, test_index):
    chosen, need = [], {"bridge": N_BRIDGE, "comparison": N_COMPARISON}
    for i in range(FIRST_ROW, len(df)):
        r = df.iloc[i]
        if i in test_index or r.answer.strip().lower() in ("yes", "no") or need.get(r.type, 0) == 0:
            continue
        chosen.append(i)
        need[r.type] -= 1
        if not any(need.values()):
            return chosen
    raise RuntimeError(f"not enough dev questions: still need {need}")


def build(df, rows, num_docs, docs, doc_id):
    out = []
    for i in rows:
        r = df.iloc[i]
        own = [doc_id[p] for p in paragraphs(r)]
        own_set = set(own)
        pool = [d for d in range(len(docs)) if d not in own_set]
        all_docs = own + random.Random(SEED * 100003 + i).sample(pool, num_docs - len(own))
        random.Random(4).shuffle(all_docs)                    # as the authors: the same seed for every question
        context = "\n\n".join(f"Document {k + 1}:\n{docs[d]}" for k, d in enumerate(all_docs))
        out.append({"context": context, "input": r.question, "answers": [r.answer],
                    "num_docs": num_docs, "index": i})
    return out


def main(dev_path, test_dir, out_dir, sizes):
    import pandas as pd
    df = pd.read_parquet(dev_path)
    docs = sorted({p for r in df.itertuples() for p in paragraphs(r)})
    doc_id = {p: k for k, p in enumerate(docs)}
    with open(os.path.join(test_dir, "eval_200.json"), encoding="utf-8") as f:
        test_index = {x["index"] for x in json.load(f)}
    rows = select(df, test_index)
    print(f"{len(docs)} candidate documents; {len(rows)} validation questions from dev rows {rows[0]}-{rows[-1]}")
    os.makedirs(out_dir, exist_ok=True)
    for n in sizes:
        data = build(df, rows, n, docs, doc_id)
        with open(os.path.join(out_dir, f"eval_{n}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"wrote eval_{n}.json ({len(data)} questions)")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], [int(x) for x in a[3:]] or [200, 400, 800])

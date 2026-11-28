"""Where the evidence of each test question lies among the chunks the reading loop sees.

The test files are RULER-HotpotQA: each item's `index` is its row in the HotpotQA dev set (distractor setting), and
its context lists paragraphs as "Document k:\\n<title>\\n<sentences joined>". HotpotQA's supporting facts name the
sentences needed to answer (title, sentence number). We find each supporting sentence in the context and the chunks
it overlaps, using the same tokenization and 5,000-token chunks as the reading loop.
"""
import json

CHUNK_SIZE = 5000


class QwenTokenizer:
    """The Qwen2.5 tokenizer through the `tokenizers` library (same token ids as transformers' Qwen2TokenizerFast)."""

    def __init__(self, tokenizer_json):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_json)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def char_offsets(self, text):
        """(start, end) character offsets of each token in text."""
        return self.tok.encode(text, add_special_tokens=False).offsets


def load_json(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]


def load_dev(parquet_path):
    """HotpotQA dev (distractor) rows as dicts, indexed by row number."""
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    return [dict(question=r.question, answer=r.answer, type=r.type,
                 sf=list(zip(r.supporting_facts["title"], map(int, r.supporting_facts["sent_id"]))),
                 paragraphs={t: list(s) for t, s in zip(r.context["title"], r.context["sentences"])})
            for r in df.itertuples()]


def chunk_texts(context, tokenizer, chunk_size=CHUNK_SIZE):
    """The decoded chunks, exactly as the reading loop builds them from item["context"]."""
    ids = tokenizer.encode(context.strip())
    return [tokenizer.decode(ids[i:i + chunk_size]) for i in range(0, len(ids), chunk_size)]


def chunk_offsets(context, tokenizer, chunk_size=CHUNK_SIZE):
    """Character span of each chunk in context.strip(), from the tokens' character offsets.

    Decoded chunks can differ slightly from the text where a chunk boundary splits a multi-byte character, so the
    spans are taken from the token offsets rather than from the lengths of the decoded chunks.
    """
    off = tokenizer.char_offsets(context.strip())
    return [(off[i][0], off[min(i + chunk_size, len(off)) - 1][1]) for i in range(0, len(off), chunk_size)]


def supporting_sentences(item, dev_row):
    """[(title, sent_id, start, end)] of each supporting sentence in context.strip(); start is None if not found."""
    ctx = item["context"].strip()
    out = []
    for title, sid in dev_row["sf"]:
        sents = dev_row["paragraphs"].get(title)
        start = end = None
        if sents is not None and 0 <= sid < len(sents):
            para = f"{title}\n{''.join(sents)}"
            p = ctx.find(f":\n{para}")
            if p >= 0:
                start = p + 2 + len(title) + 1 + sum(len(s) for s in sents[:sid])
                end = start + len(sents[sid])
        out.append((title, sid, start, end))
    return out


def evidence_chunks(item, dev_row, tokenizer):
    """For each supporting sentence, the set of chunk indices it overlaps (empty if it was not found)."""
    spans = chunk_offsets(item["context"], tokenizer)
    out = []
    for _, _, s, e in supporting_sentences(item, dev_row):
        out.append(set() if s is None else {i for i, (a, b) in enumerate(spans) if a < e and s < b})
    return out

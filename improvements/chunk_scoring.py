"""Cheap relevance scores for chunk skipping (no model calls).

Segments and scores
  Each chunk is the text the model would see. It is split into segments at blank lines, which gives one segment per
  "Document k:" paragraph plus the partial paragraphs at the chunk edges. Every segment gets a BM25 score, with
  document frequencies counted over all segments of the same question. A chunk scores as its best segment.

Options (the defaults are the plain scorer above)
  stem          reduce words to their Porter stems (NLTK 3.8.1's stemmer, copied into porter_stemmer.py), so that
                "portrayed" matches "portray".
  title_weight  count the words of a paragraph's title (the line after "Document k:", an entity name) this many
                times instead of once; the segment length used by BM25 is unchanged.
  combine       how the question-plus-memory query scores a segment:
                  sum     question score and memory score, each divided by its maximum over the segments still to
                          be read, then added;
                  max     the larger of the two divided scores;
                  concat  one BM25 query with the question terms and the memory terms together.

Queries
  q   the question.
  qm  the question plus the current memory. Memory terms that also occur in the question or in the prompt
      templates are dropped; the two scores are combined as set by `combine`.

Read budget
  With n chunks and target skip rate r, the loop reads n_read = n - round(r * n) chunks (at least one). At chunk i,
  with b reads left and m chunks left (chunk i included), chunk i is read if b >= m, or if fewer than b of the later
  chunks score strictly higher under the current query. This reads exactly n_read chunks. With the question-only
  query the scores do not change, so the chunks read are the n_read highest-scoring ones (ties go to the earlier
  chunk).
"""
import math
import re
from collections import Counter, defaultdict

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves
""".split())

_WORD = re.compile(r"[a-z0-9]+")
_HEADER = re.compile(r"Document (\d+):\n")


def terms(text, stem=False):
    """Lower-cased alphanumeric words without stop words, optionally stemmed."""
    words = [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]
    return [_stem(w) for w in words] if stem else words


_STEM_CACHE = {}


def _stem(word):
    s = _STEM_CACHE.get(word)
    if s is None:
        global _STEMMER
        if "_STEMMER" not in globals():
            from porter_stemmer import PorterStemmer
            _STEMMER = PorterStemmer()
        s = _STEM_CACHE[word] = _STEMMER.stem(word)
    return s


def _segment_terms(seg, stem, title_weight):
    """(term counts, length) of one segment; title words are counted title_weight times."""
    m = _HEADER.search(seg)
    body = _HEADER.sub(" ", seg)                      # the "Document k:" header carries no content
    tf = Counter(terms(body, stem))
    length = sum(tf.values())
    if m and title_weight != 1:
        title = seg[m.end():].split("\n", 1)[0]
        for w in terms(title, stem):
            tf[w] += title_weight - 1
    return tf, length


class ChunkScorer:
    """BM25 scores of the chunks of one question."""

    def __init__(self, chunk_texts, question, exclude_text="", k1=1.2, b=0.75,
                 stem=False, title_weight=1.0, combine="sum"):
        assert combine in ("sum", "max", "concat")
        self.stem, self.combine = stem, combine
        self.n_chunks = len(chunk_texts)
        self.seg_chunk = []                       # chunk index of each segment
        seg_tf, seg_len = [], []
        for ci, text in enumerate(chunk_texts):
            for seg in text.split("\n\n"):
                tf, length = _segment_terms(seg, stem, title_weight)
                if tf:
                    self.seg_chunk.append(ci)
                    seg_tf.append(tf)
                    seg_len.append(length)
        n_seg = len(seg_tf)
        df = Counter()
        for tf in seg_tf:
            df.update(tf.keys())
        self.idf = {w: math.log(1 + (n_seg - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        avgdl = sum(seg_len) / max(n_seg, 1)
        self.postings = defaultdict(list)         # term -> [(segment, BM25 term weight without IDF)]
        for si, tf in enumerate(seg_tf):
            norm = k1 * (1 - b + b * seg_len[si] / avgdl)
            for w, f in tf.items():
                self.postings[w].append((si, f * (k1 + 1) / (f + norm)))
        self.first_seg = [len(self.seg_chunk)] * (self.n_chunks + 1)   # first segment of chunk >= c
        for si in range(len(self.seg_chunk) - 1, -1, -1):
            self.first_seg[self.seg_chunk[si]] = si
        for c in range(self.n_chunks - 1, -1, -1):
            self.first_seg[c] = min(self.first_seg[c], self.first_seg[c + 1])
        self.q_terms = set(terms(question, stem))
        self.q_seg = self._segment_scores(self.q_terms)
        self.exclude = set(terms(exclude_text, stem)) | self.q_terms

    def _segment_scores(self, query_terms):
        s = [0.0] * len(self.seg_chunk)
        for w in query_terms:
            idf = self.idf.get(w)
            if idf is None:
                continue
            for si, wt in self.postings[w]:
                s[si] += idf * wt
        return s

    def memory_terms(self, memory):
        return set(terms(memory, self.stem)) - self.exclude

    def chunk_scores(self, memory=None, start=0):
        """Scores of chunks start..n-1: question only if memory is None, else question plus memory."""
        lo = self.first_seg[start]
        segs = range(lo, len(self.seg_chunk))
        if memory is None:
            seg = self.q_seg
        elif self.combine == "concat":
            seg = self._segment_scores(self.q_terms | self.memory_terms(memory))
        else:
            m_seg = self._segment_scores(self.memory_terms(memory))
            q_max = max((self.q_seg[i] for i in segs), default=0.0)
            m_max = max((m_seg[i] for i in segs), default=0.0)
            pick = (lambda a, b: a + b) if self.combine == "sum" else max
            seg = [0.0] * len(self.seg_chunk)
            for i in segs:
                seg[i] = pick(self.q_seg[i] / q_max if q_max > 0 else 0.0, m_seg[i] / m_max if m_max > 0 else 0.0)
        out = [0.0] * (self.n_chunks - start)
        for i in segs:
            c = self.seg_chunk[i] - start
            if seg[i] > out[c]:
                out[c] = seg[i]
        return out


def n_reads(n_chunks, skip_rate):
    """Number of chunks to read: n - round(r * n), rounding halves up, at least one."""
    return max(1, n_chunks - math.floor(skip_rate * n_chunks + 0.5))


def read_current(scores, budget_left):
    """scores[0] is the current chunk, scores[1:] the later ones."""
    if budget_left >= len(scores):
        return True
    if budget_left <= 0:
        return False
    return sum(s > scores[0] for s in scores[1:]) < budget_left


def chunk_docs(chunk_texts):
    """Numbers of the "Document k" paragraphs that overlap each chunk.

    Paragraphs are numbered 1, 2, 3, ... in order, so text before the first header of a chunk belongs to the
    paragraph before that header (this also holds when a chunk boundary cuts through a header).
    """
    out, prev_last = [], None
    for text in chunk_texts:
        heads = [(m.start(), int(m.group(1))) for m in _HEADER.finditer(text)]
        docs = []
        if heads:
            if text[:heads[0][0]].strip() and heads[0][1] > 1:
                docs.append(heads[0][1] - 1)
            docs += [k for _, k in heads]
        elif prev_last is not None:
            docs.append(prev_last)
        if docs:
            prev_last = docs[-1]
        out.append(docs)
    return out

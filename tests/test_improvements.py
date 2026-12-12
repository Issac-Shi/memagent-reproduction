"""Tests for improvements/ against a mock server (no GPU or model weights needed).

Run from the repository root:  python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")
IMPROVE_DIR = os.path.join(REPO, "improvements")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = free_port()
CHUNK = 1000                                     # characters per chunk with the character tokenizer below
os.environ.update(SERVE_HOST="127.0.0.1", SERVE_PORT=str(PORT), RECURRENT_CHUNK_SIZE=str(CHUNK))
for p in (IMPROVE_DIR, EVAL_DIR, os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)

from mock_server import MockServer                                   # noqa: E402
from chunk_scoring import ChunkScorer, chunk_docs, n_reads, read_current   # noqa: E402
import recurrent_improved as ri                                       # noqa: E402
from utils import recurrent as original                               # noqa: E402

NAMES = ["Kappa", "Lambda", "Sigma", "Omega", "Theta", "Delta"]
WORDS = ("river mountain castle album film novel band city station museum painter singer league harbor "
         "valley bridge island temple school opera garden market tower forest").split()


class CharTokenizer:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def make_item(qi, n_docs=30, seed=0):
    rng = random.Random(seed * 100 + qi)
    name = NAMES[qi]
    gold = rng.randint(2, n_docs - 1)
    docs = []
    for k in range(1, n_docs + 1):
        if k == gold:
            text = f"{name} Archive\nThe secret code of {name} is ZEBRA{qi}.\nThe archive keeps it in a vault."
        else:
            text = f"Title {k}\n" + " ".join(rng.choice(WORDS) for _ in range(35)) + "."
        docs.append(f"Document {k}:\n{text}")
    return dict(input=f"What is the secret code of {name}?", context="\n\n".join(docs),
                answers=[f"ZEBRA{qi}"], num_docs=n_docs, index=qi)


def chunks_of(item):
    ctx = item["context"].strip()
    return [ctx[i:i + CHUNK] for i in range(0, len(ctx), CHUNK)]


class TestScoring(unittest.TestCase):
    def test_n_reads(self):
        self.assertEqual([n_reads(6, r) for r in (0.3, 0.5, 0.7)], [4, 3, 2])
        self.assertEqual([n_reads(12, r) for r in (0.3, 0.5, 0.7)], [8, 6, 4])
        self.assertEqual(n_reads(1, 0.7), 1)

    def test_budget_reads_exactly_n_read(self):
        rng = random.Random(1)
        for _ in range(500):
            n = rng.randint(1, 25)
            k = rng.randint(1, n)
            static = [rng.choice([0.0, 1.0, 2.0, rng.random()]) for _ in range(n)]
            reads, budget = [], k
            for i in range(n):
                dynamic = [rng.random() for _ in range(n - i)]     # scores that change at every step
                if read_current(dynamic, budget):
                    budget -= 1
            self.assertEqual(budget, 0)
            budget = k
            for i in range(n):
                if read_current(static[i:], budget):
                    reads.append(i)
                    budget -= 1
            top = sorted(range(n), key=lambda j: (-static[j], j))[:k]   # ties go to the earlier chunk
            self.assertEqual(reads, sorted(top))

    def test_chunk_docs(self):
        texts = ["Document 1:\nA a\n\nDocu", "ment 2:\nB b\n\nDocument 3:\nC c", " more c", "\n\nDocument 4:\nD"]
        self.assertEqual(chunk_docs(texts), [[1], [2, 3], [3], [4]])

    def test_question_query_finds_evidence(self):
        for qi in range(len(NAMES)):
            item = make_item(qi)
            chunks = chunks_of(item)
            gold = next(i for i, c in enumerate(chunks) if f"ZEBRA{qi}" in c)
            s = ChunkScorer(chunks, item["input"]).chunk_scores()
            self.assertEqual(max(range(len(s)), key=lambda i: s[i]), gold)

    def test_memory_query_finds_second_hop(self):
        chunks = ["Document 1:\nFilm\nKiss and Tell is a film starring Shirley Temple as Corliss Archer.",
                  "Document 2:\nRiver\nThe river flows through the valley to the sea.",
                  "Document 3:\nShirley Temple\nShirley Temple Black served as Chief of Protocol.",
                  "Document 4:\nCastle\nThe castle was built on a hill near the town."]
        q = "What government position was held by the woman who portrayed Corliss Archer in Kiss and Tell?"
        s = ChunkScorer(chunks, q, exclude_text=ri.PROMPT_WORDS)
        mem = "Kiss and Tell stars Shirley Temple as Corliss Archer. The section does not mention her position."
        q_only = s.chunk_scores(start=1)
        with_mem = s.chunk_scores(memory=mem, start=1)
        self.assertEqual(q_only[1], 0.0)                     # the second-hop paragraph shares no word with q
        self.assertEqual(max(range(3), key=lambda i: with_mem[i]), 1)
        self.assertNotIn("section", s.memory_terms(mem))     # prompt words are not query terms


class TestScorerOptions(unittest.TestCase):
    CHUNKS = ["Document 1:\nRiver\nIt flows to the sea.",
              "Document 2:\nKiss and Tell\nA film in which the actress portrays Corliss Archer.",
              "Document 3:\nPortray Productions\nA river company that films the sea and the river."]

    def test_stemming(self):
        q = "Who portrayed Corliss?"
        plain = ChunkScorer(self.CHUNKS, q).chunk_scores()
        stem = ChunkScorer(self.CHUNKS, q, stem=True).chunk_scores()
        self.assertEqual(plain[2], 0.0)                     # "portrayed" does not match "portray" ...
        self.assertGreater(stem[2], 0.0)                    # ... unless both are stemmed
        self.assertEqual(ChunkScorer(self.CHUNKS, q, stem=True).q_terms, {"portray", "corliss"})

    def test_title_weight(self):
        q = "river"
        plain = ChunkScorer(self.CHUNKS, q).chunk_scores()
        titled = ChunkScorer(self.CHUNKS, q, title_weight=5).chunk_scores()
        self.assertLess(plain[0], plain[2])                 # "river" is only in the title of document 1,
                                                            # twice in the body of document 3
        self.assertGreater(titled[0], titled[2])            # the title of document 1 is "River"

    def test_combine(self):
        q = "Who portrays Corliss Archer?"
        mem = "the river and the sea"
        out = {c: ChunkScorer(self.CHUNKS, q, combine=c).chunk_scores(memory=mem) for c in ("sum", "max", "concat")}
        self.assertTrue(all(0.0 <= x <= 2.0 for x in out["sum"]))
        self.assertTrue(all(0.0 <= x <= 1.0 for x in out["max"]))
        self.assertEqual(max(out["max"]), 1.0)
        for c in ("sum", "max"):
            self.assertGreaterEqual(out["sum"][0] + 1e-12, out["max"][0])
        self.assertGreater(out["concat"][0], 0.0)           # memory words count in the single query


class LoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = MockServer(PORT).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def setUp(self):
        self.server.requests.clear()
        self.server.fail_words.clear()

    def run_loop(self, item, cfg):
        item = dict(item, _id=1)
        return asyncio.run(ri.async_query_llm(item, "mock", CharTokenizer(), cfg=cfg))


class TestLoop(LoopTests):
    def test_default_matches_original(self):
        for qi in range(3):
            item = dict(make_item(qi), _id=1)
            self.server.requests.clear()
            out_orig = asyncio.run(original.async_query_llm(item, "mock", CharTokenizer()))
            req_orig = list(self.server.requests)
            self.server.requests.clear()
            out_new, trace = self.run_loop(item, ri.LoopConfig())
            self.assertEqual(out_new, out_orig)
            self.assertEqual(self.server.requests, req_orig)
            self.assertEqual(out_new, f"Therefore, the answer is ZEBRA{qi}.")
            self.assertEqual(len(trace["calls"]), len(chunks_of(item)) + 1)
            self.assertTrue(all(c["read"] for c in trace["chunks"]))

    def test_skipping(self):
        for skip_query in ("q", "qm"):
            for rate in (0.3, 0.5, 0.7):
                for qi in range(len(NAMES)):
                    item = make_item(qi)
                    n = len(chunks_of(item))
                    self.server.requests.clear()
                    out, trace = self.run_loop(item, ri.LoopConfig(skip_query=skip_query, skip_rate=rate))
                    read = [i for i, c in enumerate(trace["chunks"]) if c["read"]]
                    self.assertEqual(len(read), n_reads(n, rate))
                    self.assertEqual([u["chunk"] for u in trace["updates"]], read)
                    self.assertEqual(len(self.server.requests), len(read) + 1)
                    self.assertEqual(out, f"Therefore, the answer is ZEBRA{qi}.")   # the evidence chunk is read
                    self.assertEqual((trace["config"]["skip_stem"], trace["config"]["skip_title_weight"],
                                      trace["config"]["skip_combine"]), (True, 3.0, "sum"))

    def test_skipping_plain_bm25(self):
        item = make_item(0)
        cfg = ri.LoopConfig(skip_query="qm", skip_rate=0.5, skip_stem=False, skip_title_weight=1.0)
        out, trace = self.run_loop(item, cfg)
        self.assertEqual(sum(c["read"] for c in trace["chunks"]), n_reads(len(chunks_of(item)), 0.5))
        self.assertEqual(out, "Therefore, the answer is ZEBRA0.")

    def test_multihead_prompts_keep_original_blocks(self):
        def block(t, a, b):
            return t.split(a, 1)[1].split(b, 1)[0]
        for orig, new in ((original.TEMPLATE, ri.TEMPLATE_MH), (original.TEMPLATE_FINAL, ri.TEMPLATE_MH_FINAL)):
            self.assertEqual(block(new, "<problem>", "</problem>"), block(orig, "<problem>", "</problem>"))
        self.assertEqual(block(ri.TEMPLATE_MH, "<section>", "</section>"),
                         block(original.TEMPLATE, "<section>", "</section>"))
        self.assertTrue(ri.TEMPLATE_MH_FINAL.endswith("\n\nYour answer:\n"))
        self.assertTrue(original.TEMPLATE_FINAL.endswith("\n\nYour answer:\n"))

    def test_multihead(self):
        item = make_item(0)
        n = len(chunks_of(item))
        out, trace = self.run_loop(item, ri.LoopConfig(heads=4, head_tokens=256))
        self.assertEqual([u["head"] for u in trace["updates"]], [i % 4 for i in range(n)])
        upd, final = self.server.requests[:-1], self.server.requests[-1]
        self.assertTrue(all(r["max_tokens"] == 256 for r in upd))
        self.assertEqual(final["max_tokens"], 1024)
        for i, r in enumerate(upd):
            msg = r["messages"][0]["content"]
            self.assertTrue(all(f"<memory_{h}>" in msg for h in range(1, 5)))
            self.assertTrue(msg.endswith(f"Updated memory part {i % 4 + 1}:\n"))
        last = {}
        for u in trace["updates"]:
            last[u["head"]] = u["memory"]
        fmsg = final["messages"][0]["content"]
        for h, m in last.items():
            self.assertIn(f"<memory_{h + 1}>\n{m}\n</memory_{h + 1}>", fmsg)
        self.assertEqual(out, "Therefore, the answer is ZEBRA0.")

    def test_failed_request(self):
        self.server.fail_words.add("Kappa")
        out, trace = self.run_loop(make_item(0), ri.LoopConfig())
        self.assertEqual(out, "")


class TestRunner(LoopTests):
    def test_end_to_end_with_resume(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
        with tempfile.TemporaryDirectory() as tmp:
            items = [make_item(qi, n_docs=40, seed=3) for qi in range(len(NAMES))]
            with open(os.path.join(tmp, "eval_50.json"), "w", encoding="utf-8") as f:
                json.dump(items, f)
            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            tok.train_from_iterator([it["context"] for it in items], trainers.BpeTrainer(
                vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
            tok_dir = os.path.join(tmp, "tok")
            PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(tok_dir)
            save_dir = os.path.join(tmp, "results", "ruler_hqa_50")
            env = dict(os.environ, DATAROOT=tmp, RECURRENT_CHUNK_SIZE="300", PYTHONIOENCODING="utf-8")
            cmd = [sys.executable, os.path.join(IMPROVE_DIR, "ruler_hqa.py"), "--model", "mock",
                   "--tokenizer", tok_dir, "--api", "recurrent-improved", "--length", "50",
                   "--save_dir", save_dir, "--save_file", "test-qm50h2", "--n_proc", "4",
                   "--heads", "2", "--skip_query", "qm", "--skip_rate", "0.5"]
            def read_jsonl(p):
                with open(p, encoding="utf-8") as f:
                    return [json.loads(l) for l in f]
            self.server.fail_words.add("Kappa")
            subprocess.run(cmd, cwd=EVAL_DIR, env=env, check=True, capture_output=True)
            res = os.path.join(save_dir, "test-qm50h2.jsonl")
            tr = os.path.join(save_dir, "traces", "test-qm50h2.jsonl")
            self.assertEqual(len(read_jsonl(res)), len(NAMES) - 1)
            self.server.fail_words.clear()
            subprocess.run(cmd, cwd=EVAL_DIR, env=env, check=True, capture_output=True)   # fills in the missing one
            rows, traces = read_jsonl(res), read_jsonl(tr)
            self.assertEqual(sorted(r["_id"] for r in rows), list(range(len(NAMES))))
            self.assertEqual(sorted(t["_id"] for t in traces), list(range(len(NAMES))))
            for r in rows:
                self.assertEqual(r["n_calls"], r["n_read"] + 1)
                self.assertEqual(r["n_read"], n_reads(r["n_chunks"], 0.5))
                self.assertGreater(r["prompt_tokens"], 0)
                self.assertNotIn("context", r)
                self.assertEqual(r["judge_sub_em"], 1.0)
            check = [sys.executable, os.path.join(REPO, "scripts", "improve", "server", "check_run.py"),
                     os.path.join(tmp, "results"), "--expect", str(len(NAMES)),
                     "--eval_dir", EVAL_DIR, "--imp_dir", IMPROVE_DIR]
            out = subprocess.run(check, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn("test-qm50h2  50  6  100.0", out.stdout)
            with open(res, "a", encoding="utf-8") as f:              # a duplicated line must fail the check
                f.write(json.dumps(rows[0]) + "\n")
            self.assertEqual(subprocess.run(check, capture_output=True).returncode, 1)


if __name__ == "__main__":
    unittest.main()

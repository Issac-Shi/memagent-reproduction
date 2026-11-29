"""Local end-to-end tests of the reading loop against tests/mock_vllm.py (no GPU, no model).

  1. Single head: our loop (improvements/recurrent_improved.py, default configuration) sends exactly the requests
     of the authors' loop (utils/recurrent.py), byte for byte, on the same questions.
  2. Every configuration (full, q30, h4, q30h4, qm30h4, h4t256) runs through improvements/ruler_hqa.py with the
     arguments that run_skip.sh's config_args gives, and check_run.py --criteria passes.
  3. For every question and configuration, the requests the server received are exactly the ones rebuilt from the
     trace: the k-th update shows all heads as the trace had them after update k-1, rewrites the right head, has
     the right chunk and max_tokens; skipped chunks are not sent; the final prompt shows the final heads.
  4. With injected faults (replies that hit max_tokens, replies with memory tags) check_run.py --criteria fails
     and reports them.
  5. The analysis scripts run on these outputs; q30h4 reads the same chunks as q30.
  6. The fallback prompt P2 (scripts/improve/local/apply_p2_prompt.py) changes only the multi-head update prompt.

Usage (repository root; needs aiohttp, transformers, datasets): python -I tests/test_loop_mock.py [work dir]
Uses port 8011. The Qwen tokenizer is loaded as a plain fast tokenizer (transformers < 4.37 has no Qwen2Tokenizer);
the loop's logic does not depend on which tokenizer splits the text.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")
IMP = os.path.join(REPO, "improvements")
MOCK = os.path.join(REPO, "tests", "mock_vllm.py")
RUN_SKIP = os.path.join(REPO, "scripts", "improve", "server", "run_skip.sh")
PORT = 8011
SERVED = "Qwen/Qwen2.5-7B-Instruct"
N = 8
ENV = dict(os.environ, SERVE_HOST="127.0.0.1", SERVE_PORT=str(PORT), RECURRENT_CHUNK_SIZE="5000",
           RECURRENT_MAX_NEW="1024", RECURRENT_MAX_CONTEXT_LEN="100000000000", PYTHONIOENCODING="utf-8",
           no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    ENV.pop(k, None)
FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


class Mock:
    def __init__(self, log, extra_env=None):
        self.log = log
        env = dict(ENV, **(extra_env or {}))
        self.p = subprocess.Popen([sys.executable, "-I", MOCK, "--port", str(PORT), "--served-model-name", SERVED,
                                   "--log", log], env=env)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("mock server did not start")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.p.terminate()
        self.p.wait()

    def requests(self):
        if not os.path.isfile(self.log):
            return []
        return [json.loads(line) for line in open(self.log, encoding="utf-8")]


def config_args(cfg):
    """The arguments run_skip.sh gives a configuration name (its own config_args function)."""
    fn = subprocess.run(["bash", "-c", f"sed -n '/^config_args() {{/,/^}}/p' '{RUN_SKIP}'"], capture_output=True,
                        text=True, check=True).stdout
    out = subprocess.run(["bash", "-c", fn + f"\nconfig_args '{cfg}'"], capture_output=True, text=True)
    assert out.returncode == 0, f"config_args rejected {cfg}"
    return out.stdout.split()


def run_eval(run, imp, cfg, data, tok, prefix="Qwen-7B"):
    save = os.path.join(run, "ruler_hqa_200")
    cmd = [sys.executable, os.path.join(imp, "ruler_hqa.py"), "--model", SERVED, "--tokenizer", tok,
           "--api", "recurrent-improved", "--length", "200", "--save_dir", save, "--save_file", f"{prefix}-{cfg}",
           "--n_proc", "256"] + config_args(cfg)
    r = subprocess.run(cmd, cwd=EVAL_DIR, env=dict(ENV, DATAROOT=data), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
    return r.returncode


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="mhm_test_")
    os.makedirs(work, exist_ok=True)
    print(f"work dir: {work}")
    # tokenizer copy loadable by transformers 4.32; data: the first N validation questions at 28K
    tok = os.path.join(work, "tok")
    shutil.copytree(os.path.join(REPO, "downloads", "qwen_tokenizer"), tok, dirs_exist_ok=True)
    tc = json.load(open(os.path.join(tok, "tokenizer_config.json"), encoding="utf-8"))
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    json.dump(tc, open(os.path.join(tok, "tokenizer_config.json"), "w", encoding="utf-8"))
    data = os.path.join(work, "data")
    os.makedirs(data, exist_ok=True)
    items = json.load(open(os.path.join(REPO, "downloads", "hotpotqa_val", "eval_200.json"), encoding="utf-8"))[:N]
    json.dump(items, open(os.path.join(data, "eval_200.json"), "w", encoding="utf-8"))

    sys.path[:0] = [IMP, EVAL_DIR, os.path.join(REPO, "scripts", "improve", "local")]
    os.environ.update(SERVE_PORT=str(PORT))
    from transformers import AutoTokenizer
    import recurrent_improved as ri
    from utils.recurrent import NO_MEMORY
    import mhm_metrics
    tokenizer = AutoTokenizer.from_pretrained(tok, trust_remote_code=True)

    print("1. single head: same requests as the authors' loop")
    check(mhm_metrics.NO_MEMORY == NO_MEMORY, "mhm_metrics.NO_MEMORY equals the authors' NO_MEMORY")
    driver = os.path.join(work, "driver.py")
    with open(driver, "w", encoding="utf-8") as f:
        f.write(
            "import asyncio, json, sys\n"
            "sys.path[:0] = [sys.argv[1], '.']\n"
            "from transformers import AutoTokenizer\n"
            "tok = AutoTokenizer.from_pretrained(sys.argv[2], trust_remote_code=True)\n"
            "items = json.load(open(sys.argv[3], encoding='utf-8'))\n"
            "for i, it in enumerate(items):\n"
            "    it['_id'] = i\n"
            "if sys.argv[4] == 'author':\n"
            "    from utils.recurrent import async_query_llm as q\n"
            "    run = lambda it: q(it, sys.argv[5], tok, temperature=0.7, top_p=0.95)\n"
            "else:\n"
            "    from recurrent_improved import async_query_llm as q, LoopConfig\n"
            "    run = lambda it: q(it, sys.argv[5], tok, cfg=LoopConfig(), temperature=0.7, top_p=0.95)\n"
            "async def main():\n"
            "    return [await run(it) for it in items]\n"
            "out = asyncio.run(main())\n"
            "json.dump([o if isinstance(o, str) else o[0] for o in out], open(sys.argv[6], 'w', encoding='utf-8'))\n")
    logs = {}
    for which in ("author", "ours"):
        logs[which] = os.path.join(work, f"req_{which}.jsonl")
        with Mock(logs[which]):
            r = subprocess.run([sys.executable, driver, IMP, tok, os.path.join(data, "eval_200.json"), which, SERVED,
                                os.path.join(work, f"answers_{which}.json")], cwd=EVAL_DIR, env=ENV,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            check(r.returncode == 0, f"{which} loop ran ({r.stderr[-300:] if r.returncode else ''})")
    a, b = open(logs["author"], "rb").read(), open(logs["ours"], "rb").read()
    n_req = a.count(b"\n")
    check(n_req > N and a == b, f"request logs byte-identical ({n_req} requests, {len(a)} bytes)")
    check(open(os.path.join(work, "answers_author.json"), "rb").read()
          == open(os.path.join(work, "answers_ours.json"), "rb").read(), "same final responses")

    print("2. all configurations through ruler_hqa.py; check_run.py --criteria")
    run = os.path.join(work, "run")
    cfgs = ["full", "q30", "h4", "q30h4", "qm30h4", "h4t256"]
    req = {}
    for c in cfgs:
        log = os.path.join(work, f"req_{c}.jsonl")
        with Mock(log) as m:
            check(run_eval(run, IMP, c, data, tok) == 0, f"ruler_hqa.py {c}")
            req[c] = m.requests()
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "improve", "server", "check_run.py"), run,
                        "--expect", str(N), "--expect_files", str(len(cfgs)), "--eval_dir", EVAL_DIR, "--imp_dir", IMP,
                        "--criteria"], capture_output=True, text=True, encoding="utf-8")
    print("\n".join("     " + x for x in r.stdout.strip().splitlines()))
    check(r.returncode == 0, "check_run.py --criteria passes")

    print("3. requests rebuilt from the traces")
    for c in cfgs:
        traces = {t["_id"]: t for t in map(json.loads, open(os.path.join(run, "ruler_hqa_200", "traces",
                                                                         f"Qwen-7B-{c}.jsonl"), encoding="utf-8"))}
        by_q = {}
        for x in req[c]:
            content = x["messages"][0]["content"]
            qtext = content.split("<problem> \n", 1)[1].split("\n</problem>", 1)[0]
            by_q.setdefault(qtext, []).append(x)
        bad = 0
        for i, it in enumerate(items):
            t = traces[i]
            cfg = ri.LoopConfig(**t["config"])
            ids = tokenizer.encode(it["context"].strip())
            chunks = [tokenizer.decode(ids[k:k + 5000]) for k in range(0, len(ids), 5000)]
            states = mhm_metrics.memory_states(t)
            want = []
            heads = [NO_MEMORY] * cfg.heads
            for j, u in enumerate(t["updates"]):
                want.append((ri.update_prompt(cfg, it["input"].strip(), heads, chunks[u["chunk"]], u["head"]),
                             cfg.head_tokens))
                heads = states[j]
            want.append((ri.final_prompt(cfg, it["input"].strip(), heads), 1024))
            got = [(x["messages"][0]["content"], x["max_tokens"]) for x in by_q.get(it["input"].strip(), [])]
            same_params = all(x["temperature"] == 0.7 and x["top_p"] == 0.95 and x["model"] == SERVED
                              for x in by_q.get(it["input"].strip(), []))
            if got != want or not same_params or len(t["chunks"]) != len(chunks):
                bad += 1
        check(bad == 0, f"{c}: {N - bad}/{N} questions: requests equal the ones rebuilt from the trace")
    p = [x["messages"][0]["content"] for x in req["h4"]]
    check(any("<memory_4>" in x and "update memory part 4" in x for x in p), "h4 prompts show 4 heads, part 4 is used")

    print("4. injected faults are caught")
    run2 = os.path.join(work, "run_faults")
    with Mock(os.path.join(work, "req_faults.jsonl"), dict(MOCK_TRUNC_EVERY="3", MOCK_TAG_EVERY="4")):
        check(run_eval(run2, IMP, "h4", data, tok) == 0, "ruler_hqa.py h4 with faults")
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "improve", "server", "check_run.py"), run2,
                        "--expect", str(N), "--eval_dir", EVAL_DIR, "--imp_dir", IMP, "--criteria"],
                       capture_output=True, text=True, encoding="utf-8")
    check(r.returncode == 1 and "hit max_tokens" in r.stdout and "memory tags" in r.stdout,
          "check_run.py --criteria fails on truncated and tagged updates")
    print("\n".join("     " + x for x in r.stdout.strip().splitlines()[-4:]))

    print("5. analysis scripts")
    ev = os.path.join(work, "data")
    dev = os.path.join(REPO, "downloads", "hotpot_dev", "validation-00000-of-00001.parquet")
    tj = os.path.join(REPO, "downloads", "qwen_tokenizer", "tokenizer.json")
    loc = os.path.join(REPO, "scripts", "improve", "local")
    r = subprocess.run([sys.executable, "-I", os.path.join(loc, "analyze_mhm.py"), ev, run, run,
                        "--json", os.path.join(work, "mhm.json")], capture_output=True, text=True, encoding="utf-8")
    check(r.returncode == 0, f"analyze_mhm.py runs {r.stderr[-500:] if r.returncode else ''}")
    if r.returncode == 0:
        out = json.load(open(os.path.join(work, "mhm.json"), encoding="utf-8"))
        check(out["primary"] is None and len(out["comparisons"]) > 0, "comparisons computed (no 56K data: no primary)")
        check(all(c["ok"] for c in out["checks"]) and out["checks"], "q30h4 reads the same chunks as q30")
    for script, args in (("analyze_skip.py", [run, ev, dev, tj]), ("combine_runs.py", [ev, dev, tj, "B", "200", run, run])):
        r = subprocess.run([sys.executable, "-I", os.path.join(loc, script)] + args, capture_output=True, text=True,
                           encoding="utf-8")
        check(r.returncode == 0, f"{script} runs on multi-head outputs {r.stderr[-500:] if r.returncode else ''}")

    print("6. fallback prompt P2")
    imp2 = os.path.join(work, "improvements_p2")
    shutil.copytree(IMP, imp2, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    r = subprocess.run([sys.executable, "-I", os.path.join(loc, "apply_p2_prompt.py"), imp2], capture_output=True,
                       text=True, encoding="utf-8")
    check(r.returncode == 0, f"apply_p2_prompt.py {r.stdout.strip()} {r.stderr[-300:]}")
    run3 = os.path.join(work, "run_p2")
    with Mock(os.path.join(work, "req_p2.jsonl")) as m:
        check(run_eval(run3, imp2, "h4", data, tok) == 0, "ruler_hqa.py h4 with P2")
        p2 = [x["messages"][0]["content"] for x in m.requests()]
    upd = [x for x in p2 if "Updated memory part" in x]
    check(upd and all("Directly output the new content of memory part" in x for x in upd), "P2 sentence in updates")
    check(all("Directly output" not in x for x in p2 if "Your answer:" in x), "P2 not in the final prompt")
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "improve", "server", "check_run.py"), run3,
                        "--expect", str(N), "--eval_dir", EVAL_DIR, "--imp_dir", imp2, "--criteria"],
                       capture_output=True, text=True, encoding="utf-8")
    check(r.returncode == 0, "check_run.py --criteria passes with P2")

    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

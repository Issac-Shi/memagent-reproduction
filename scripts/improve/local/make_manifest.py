"""Build results/<run id>/ from a downloaded run directory: copy the result and trace files, evaluation logs and
summary, and write manifest.json (commits, software, GPU, commands, environment variables, timing, cost, and the
scores and SHA-256 of every result file). Server logs (serve_*.log) are not copied; they are in the run's archive.

Two kinds of runs:
  skip     scripts/improve/server/run_skip.sh (our reading loop, --api recurrent-improved): env_info.json,
           summary.txt, logs/run.log, logs/timing.tsv, ruler_hqa_<L>/<file>.jsonl and ruler_hqa_<L>/traces/.
  authors  scripts/improve/server/diag_b.sh (machine check): group B at 28K with the authors' unmodified loop
           (--api recurrent), plus the fixed-prompt greedy probe (probe_<tag>.json).

Usage (repository root):
  python -I scripts/improve/local/make_manifest.py <skip|authors> <downloaded run dir> <results/<run id>>
         --commit <our commit> --description "..." --launcher "..." [--price 2.18] [--host "..."]
         [--n_questions 128] [--skip_attempt <file name>:<L>:<try>]... [--note "..."]...
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval"))
from utils import normalize_answer  # noqa: E402

ROOT = "/root/autodl-tmp"
TZ = dt.timezone(dt.timedelta(hours=8))
GROUPS = {"MemoryAgent-7B": ("A", "RL-MemoryAgent-7B", "BytedTsinghua-SIA/RL-MemoryAgent-7B"),
          "Qwen-7B": ("B", "Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct")}
LOOP_ENV = {"DATAROOT": f"{ROOT}/hotpotqa", "SERVE_HOST": "127.0.0.1", "SERVE_PORT": "8000",
            "RECURRENT_CHUNK_SIZE": "5000", "RECURRENT_MAX_NEW": "1024",
            "RECURRENT_MAX_CONTEXT_LEN": "100000000000", "VLLM_USE_V1": "0"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def score(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    n = len(rows)
    return dict(n=n,
                sub_em=round(100 * sum(r["judge_sub_em"] for r in rows) / n, 2),
                strict=round(100 * sum(1 for r in rows if r["pred"] and
                                       normalize_answer(r["answer"]) in normalize_answer(r["pred"])) / n, 2),
                no_answer=sum(1 for r in rows if not r["pred"]))


def config_args(c):
    """The arguments run_skip.sh's config_args gives a configuration name (full, q30, qm50, h4, q30h4, h4t256)."""
    m = re.match(r"^(full|(qm|q)([0-9]{2}))?(h([1-9][0-9]?)(t([1-9][0-9]*))?)?$", c)
    if not c or not m or (m.group(1) == "full" and m.group(4)):
        sys.exit(f"not a configuration name: {c}")
    out = []
    if m.group(2):
        out.append(f"--skip_query {m.group(2)} --skip_rate 0.{m.group(3)}")
    if m.group(5):
        out.append(f"--heads {m.group(5)}")
        if m.group(7):
            out.append(f"--head_tokens {m.group(7)}")
    return " ".join(out)


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def log_time(line, year):
    m = re.match(r"\[(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\]", line)
    mo, d, h, mi, s = map(int, m.groups())
    return dt.datetime(year, mo, d, h, mi, s, tzinfo=TZ)


def verify_commit(commit, shas):
    """The improvements/ files that ran (env_info.json) must be those of the given commit."""
    out = {}
    for f, expected in shas.items():
        blob = subprocess.run(["git", "-C", REPO, "show", f"{commit}:improvements/{f}"], capture_output=True,
                              check=True).stdout
        got = hashlib.sha256(blob).hexdigest()
        if got != expected:
            sys.exit(f"improvements/{f} at {commit} has SHA-256 {got}, the run used {expected}")
        out[f] = expected
    return out


def timing_rows(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        rows.append(dict(name=p[0], L=int(p[1]), attempt=int(p[2]), t0=int(p[3]), t1=int(p[4]),
                         results_after=int(p[-1])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["skip", "authors"])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--price", type=float, default=2.18)
    ap.add_argument("--host", default="AutoDL single-GPU instance")
    ap.add_argument("--n_questions", type=int, default=128)
    ap.add_argument("--skip_attempt", action="append", default=[])
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args()
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists; not overwriting")
    server_run = os.path.basename(os.path.normpath(a.src))
    run_id = os.path.basename(os.path.normpath(a.dst))
    year = int(run_id[:4])
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", a.commit], capture_output=True, text=True,
                            check=True).stdout.strip()
    m = dict(run_id=run_id, server_run_id=server_run, description=a.description,
             our_repo=dict(url="https://github.com/Issac-Shi/memagent-reproduction", commit=commit))
    skipped = {tuple(s.rsplit(":", 2)) for s in a.skip_attempt}
    skipped = {(n, int(L), int(t)) for n, L, t in skipped}

    files = []  # (relative path of the result file, group prefix, config, L)
    for d in sorted(os.listdir(a.src)):
        if not d.startswith("ruler_hqa_"):
            continue
        L = int(d.split("_")[-1])
        for f in sorted(os.listdir(os.path.join(a.src, d))):
            if f.endswith(".jsonl"):
                name = f[:-6]
                prefix, cfg = (name.rsplit("-", 1) if a.kind == "skip" else ("Qwen-7B", "authors"))
                files.append((f"{d}/{f}", prefix, cfg, L, name))
    if not files:
        sys.exit("no result files")
    groups = sorted({GROUPS[p][0] for _, p, _, _, _ in files})
    m["group"] = "".join(groups)

    timing = timing_rows(os.path.join(a.src, "logs", "timing.tsv"))
    if a.kind == "skip":
        env = json.load(open(os.path.join(a.src, "env_info.json"), encoding="utf-8"))
        m["our_repo"]["improvements_sha256"] = verify_commit(commit, env["improvements_sha256"])
        m["author_repo"] = dict(url="https://github.com/BytedTsinghua-SIA/MemAgent", commit=env["author_commit"])
        m["environment"] = {k: v for k, v in env.items()
                            if k not in ("collected_at", "author_commit", "improvements_sha256")}
        lines = open(os.path.join(a.src, "logs", "run.log"), encoding="utf-8").read().splitlines()
        start = log_time(next(l for l in lines if "===== Start" in l), year)
        # the last timestamped line ("All done" is written after the archive is packed, so the archived log ends
        # with the last result line, seconds earlier)
        end = log_time(next(l for l in reversed(lines) if re.match(r"\[\d\d-\d\d \d\d:\d\d:\d\d\]", l)), year)
    else:
        envtxt = open(os.path.join(a.src, "logs", "env.txt"), encoding="utf-8").read()
        ver = re.search(r"vllm (\S+) torch (\S+) transformers (\S+)", envtxt)
        gpu = re.search(r"\n(NVIDIA[^\n]+)", envtxt)
        m["author_repo"] = dict(url="https://github.com/BytedTsinghua-SIA/MemAgent",
                                commit=re.search(r"\n([0-9a-f]{40})\n", envtxt).group(1))
        m["environment"] = dict(vllm=ver.group(1), torch=ver.group(2), transformers=ver.group(3),
                                gpu=gpu.group(1).strip(), vllm_use_v1="0")
        lines = open(os.path.join(a.src, "logs", "diag.log"), encoding="utf-8").read().splitlines()
        start = log_time(next(l for l in lines if "===== diag" in l), year)
        end = log_time(next(l for l in lines if "server stopped" in l), year)
    m["environment"]["host"] = a.host

    servers, evals = {}, []
    for rel, prefix, cfg, L, name in files:
        g, model_dir, served = GROUPS[prefix]
        servers[g] = f"VLLM_USE_V1=0 vllm serve {ROOT}/models/{model_dir} --served-model-name {served} --port 8000"
        if a.kind == "skip":
            evals.append(f"python {ROOT}/improvements/ruler_hqa.py --model {served} --tokenizer {ROOT}/models/{model_dir} "
                         f"--api recurrent-improved --length {L} --save_dir {ROOT}/improve_results/{server_run}/ruler_hqa_{L} "
                         f"--save_file {name} --n_proc 256 {config_args(cfg)}".strip())
        else:
            evals.append(f"python ruler_hqa.py --model {served} --tokenizer {ROOT}/models/{model_dir} --api recurrent "
                         f"--length {L} --save_dir {ROOT}/improve_results/{server_run}/ruler_hqa_{L} --save_file {name} "
                         f"--n_proc 256")
    env = dict(LOOP_ENV)
    if a.n_questions != 128:  # smoke run: the first questions of eval_200.json, copied into the run directory
        env["DATAROOT"] = f"{ROOT}/improve_results/{server_run}/data"
    m["commands"] = dict(launcher=a.launcher, cwd="MemAgent/taskutils/memory_eval", servers=servers, eval=evals,
                         env=env)

    eval_seconds, attempts = {}, {}
    for t in timing:
        key = f"{t['name']}_{t['L']}"
        attempts.setdefault(key, []).append(dict(attempt=t["attempt"], seconds=t["t1"] - t["t0"],
                                                 results_after=t["results_after"],
                                                 counted=(t["name"], t["L"], t["attempt"]) not in skipped))
        if (t["name"], t["L"], t["attempt"]) not in skipped:
            eval_seconds[key] = eval_seconds.get(key, 0) + t["t1"] - t["t0"]
    hours = (end - start).total_seconds() / 3600
    m.update(start=start.isoformat(), end=end.isoformat(), eval_seconds=eval_seconds)
    if any(len(v) > 1 or not v[0]["counted"] for v in attempts.values()):
        m["attempts"] = {k: v for k, v in attempts.items() if len(v) > 1 or not v[0]["counted"]}
    m["cost"] = dict(gpu_hours=round(hours, 3), price_cny_per_hour=a.price, estimate_cny=round(hours * a.price, 2),
                     note="From the start to the end of the run, at the instance's hourly price.")
    m["n_questions"] = a.n_questions

    os.makedirs(a.dst)
    results = {}
    for rel, prefix, cfg, L, name in files:
        src = os.path.join(a.src, rel)
        copy(src, os.path.join(a.dst, rel))
        r = score(src)
        r["sha256"] = sha256(src)
        tr = os.path.join(a.src, os.path.dirname(rel), "traces", os.path.basename(rel))
        if os.path.isfile(tr):
            trel = f"{os.path.dirname(rel)}/traces/{os.path.basename(rel)}"
            copy(tr, os.path.join(a.dst, trel))
            r["trace"] = trel
            r["trace_sha256"] = sha256(tr)
        results[rel] = r
    m["results"] = results

    logs = []
    for f in sorted(os.listdir(os.path.join(a.src, "logs"))):
        if f.startswith("serve_") or f.endswith((".tmp", ".pid", ".out")) or f == "DONE":
            continue
        copy(os.path.join(a.src, "logs", f), os.path.join(a.dst, "logs", f))
        logs.append(f"logs/{f}")
    m["logs"] = logs
    extra = []
    for f in sorted(os.listdir(a.src)):
        if f.startswith("probe_") or f.startswith("prompts_") or f == "env_info.json":
            copy(os.path.join(a.src, f), os.path.join(a.dst, f))
            extra.append(f)
    if extra:
        m["other_files"] = {f: sha256(os.path.join(a.dst, f)) for f in extra}

    # summary.txt: the run's own (skip), or one in the reproduction's format (authors)
    if a.kind == "skip":
        copy(os.path.join(a.src, "summary.txt"), os.path.join(a.dst, "summary.txt"))
    else:
        with open(os.path.join(a.dst, "summary.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("name  L  n  sub_em  strict  no_answer\n")
            for rel, prefix, cfg, L, name in files:
                r = results[rel]
                f.write(f"{name}  {L}  {r['n']}  {r['sub_em']}  {r['strict']}  {r['no_answer']}\n")
    m["notes"] = a.note
    with open(os.path.join(a.dst, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"{a.dst}: {len(results)} result files, {len(logs)} logs, {hours:.2f} GPU-hours")


if __name__ == "__main__":
    main()

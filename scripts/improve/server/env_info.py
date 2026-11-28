"""Record the environment of an improvement run: package versions, GPU, the authors' commit, and the SHA-256 of
the improvement files that were run.

Usage: python env_info.py <output json> [improvements dir] [authors' repository dir]
"""
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


out = sys.argv[1]
imp = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/improvements"
author = sys.argv[3] if len(sys.argv) > 3 else "/root/autodl-tmp/MemAgent"

import torch, transformers, vllm  # noqa: E401,E402

info = dict(
    collected_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    python=platform.python_version(),
    vllm=vllm.__version__,
    torch=torch.__version__,
    transformers=transformers.__version__,
    porter_stemmer="improvements/porter_stemmer.py (copied from NLTK 3.8.1)",
    vllm_use_v1=os.environ.get("VLLM_USE_V1"),
    gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader"),
    cpu=sh("lscpu | sed -n 's/^Model name: *//p'"),
    cpus_available=os.cpu_count(),
    cuda_driver=sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"),
    author_commit=sh(f"git -C {author} rev-parse HEAD"),
    improvements_sha256={f: sha256(os.path.join(imp, f)) for f in sorted(os.listdir(imp)) if f.endswith(".py")},
)
with open(out, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print(json.dumps(info, indent=2, ensure_ascii=False))

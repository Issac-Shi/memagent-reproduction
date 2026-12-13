# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified from taskutils/memory_eval/ruler_hqa.py of https://github.com/BytedTsinghua-SIA/MemAgent
# (commit ef4219b). Changes (marked "# [modified]"):
#   - Run it from MemAgent/taskutils/memory_eval, like the original; the authors' utils package is imported from
#     the working directory.
#   - New --api recurrent-improved (recurrent_improved.py) with --heads, --head_tokens, --skip_query,
#     --skip_rate and the scorer options --skip_stem, --skip_title_weight, --skip_combine. It also writes each question's reading trace to <save_dir>/traces/<save_file>.jsonl and adds
#     the number of chunks, chunks read, model calls, tokens and seconds to each result line.
#   - tiktoken is imported only for API models, the unused torch.multiprocessing import is dropped, asyncio is
#     used where uvloop is not installed (Windows tests), and the output files are closed at the end.
# Loading data, resuming, scoring and the result format are unchanged.
import os, csv, json
import sys  # [modified]
sys.path.insert(1, os.getcwd())  # [modified] the authors' utils package (run from MemAgent/taskutils/memory_eval)
import argparse
import time
from tqdm import tqdm
from datasets import load_dataset
import re
from transformers import AutoTokenizer
import string
from collections import Counter
from datasets import load_dataset, concatenate_datasets

from utils import extract_solution,update_answer
from utils.envs import DATAROOT


def calc_metrics(predictions, goldens):
    assert len(predictions) == len(goldens)
    metrics = {'f1': 0, 'prec': 0, 'recall': 0, 'em': 0, 'sub_em': 0, 'total_num': 0}
    for pred, gold in zip(predictions, goldens):
        update_answer(metrics, pred, gold)
    for k, _ in metrics.items():
        if k == 'total_num':
            continue
        metrics[k] = round((metrics[k]/metrics['total_num']), 2)
    return metrics


def run_async(main):  # [modified] uvloop where available, as in the original
    try:
        import uvloop
        return uvloop.run(main)
    except ImportError:
        import asyncio
        return asyncio.run(main)


def get_pred(data, args, out_file):
    model = args.model
    if "gpt" in model or "o1" in model or "o3" in model or "o4" in model or "gemini" in model or "claude" in model:
        import tiktoken  # [modified]
        tokenizer = tiktoken.encoding_for_model("gpt-4o-2024-08-06")
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    traced = False  # [modified]
    if args.api == "openai":
        from utils.openai_api import async_query_llm
        from utils import extract_answer
    elif args.api == "recurrent":
        from utils.recurrent import async_query_llm
        from utils import extract_answer
    elif args.api == "recurrent-improved":  # [modified]
        import functools
        from recurrent_improved import LoopConfig, async_query_llm as _query
        from utils import extract_answer
        cfg = LoopConfig(heads=args.heads, head_tokens=args.head_tokens,
                         skip_query=args.skip_query, skip_rate=args.skip_rate,
                         skip_stem=bool(args.skip_stem), skip_title_weight=args.skip_title_weight,
                         skip_combine=args.skip_combine)
        print(f"LoopConfig: {cfg}")
        async_query_llm = functools.partial(_query, cfg=cfg)
        traced = True
    elif args.api == "recurrent-boxed":
        from utils.recurrent_boxed import async_query_llm
        from utils import extract_boxed_answer as extract_answer
    elif args.api == "boxed":
        from utils.boxed import async_query_llm
        from utils import extract_boxed_answer as extract_answer
    else:
        print(f"Invalid API: {args.api}")
        raise ValueError
    coros = []
    for item in data:
        coro = async_query_llm(item, model, tokenizer, temperature=0.7, top_p=0.95)
        coros.append(coro)
    from utils.aio import async_main, close_async_client
    outputs = run_async(async_main(coros, args.n_proc))  # [modified]
    run_async(async_main([close_async_client()]))  # [modified]
    from collections import defaultdict
    scores = defaultdict(list)
    fout = open(out_file, 'w' if args.force else 'a', encoding='utf-8')
    if traced:  # [modified]
        trace_dir = os.path.join(os.path.dirname(out_file), 'traces')
        os.makedirs(trace_dir, exist_ok=True)
        ftrace = open(os.path.join(trace_dir, os.path.basename(out_file)), 'w' if args.force else 'a', encoding='utf-8')
    for i, (output, item) in enumerate(zip(outputs, data)):
        if traced:  # [modified]
            output, trace = output
        if output == '':
            continue
        response = output.strip()
        pred, _ = extract_solution(response)
        item['response'] = response
        item['answer'] = item["answers"][0]
        item['pred'] = extract_answer(pred) if pred else extract_answer(response)
        item['judge_f1'] = calc_metrics([item["pred"]], [item["answer"]])['f1'] if item["pred"] else 0
        item['judge_em'] = calc_metrics([item["pred"]], [item["answer"]])['em'] if item["pred"] else 0
        item['judge_sub_em'] = calc_metrics([item["pred"]], [item["answer"]])['sub_em'] if item["pred"] else 0
        scores['f1'].append(item['judge_f1'])
        scores['em'].append(item['judge_em'])
        scores['sub_em'].append(item['judge_sub_em'])
        if traced:  # [modified]
            calls = trace['calls']
            item['n_chunks'] = len(trace['chunks'])
            item['n_read'] = sum(c['read'] for c in trace['chunks'])
            item['n_calls'] = len(calls)
            item['prompt_tokens'] = sum(c['prompt_tokens'] or 0 for c in calls)
            item['completion_tokens'] = sum(c['completion_tokens'] or 0 for c in calls)
            item['seconds'] = trace['seconds']
            ftrace.write(json.dumps(trace, ensure_ascii=False) + '\n')
        item.pop('context');fout.write(json.dumps(item, ensure_ascii=False) + '\n')
        if i == 0:
            print("="*40 + "New Item Start" + "="*40)
            print(item['response'])
            print("-"*80)
            print(item['pred'])
            print("-"*80)
            print(item['answer'])
            print("-"*80)
            print(item['judge_sub_em'])
            print("="*40 + "New Item End" + "="*40)
    fout.close()  # [modified]
    if traced:  # [modified]
        ftrace.close()
    print(f"ruler_hqa [{args.length}]")
    for k, v in scores.items():
        print(f"{k}: {round(sum(v) * 100 /len(v), 2)}")
    print(f"Total: {len(data)}")


def main():
    os.makedirs(args.save_dir, exist_ok=True)
    print(args)
    out_file = os.path.join(args.save_dir, args.save_file + ".jsonl")

    dataset = concatenate_datasets([
            load_dataset("json", data_files=f"{DATAROOT}/eval_{args.length}.json", split="train"),
        ])

    print(f"original data len {len(dataset)}")
    # 通过深拷贝生成新数据集
    import copy
    dataset = [copy.deepcopy(item) for _ in range(args.sampling) for item in dataset]
    print(f"sampling data len {len(dataset)}")

    data_all = []
    for idx, item in enumerate(dataset):
        item["_id"] = idx  # 现在每个 item 是独立对象
        data_all.append(item)

    print(data_all[0]["_id"])
    print(data_all[-1]["_id"])

    # cache
    has_data = {}
    if os.path.exists(out_file):
        with open(out_file, encoding='utf-8') as f:
            has_data = {json.loads(line)["_id"]: 0 for line in f}
    data = []
    for item in data_all:
        if item["_id"] not in has_data or args.force:
            data.append(item)
        elif args.force:
            data.append(item)

    get_pred(data, args, out_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=50, choices=[50, 100, 200, 400, 800, 1600, 3200, 6400])
    parser.add_argument("--save_dir", "-s", type=str, default="results/ruler_hqa")
    parser.add_argument("--save_file", "-f", type=str, default="Qwen2.5-7B-Instruct-recurrent")
    parser.add_argument("--model", "-m", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--tokenizer", "-t", type=str, default="/mnt/hdfs/hongli/model/Qwen2.5-7B-Instruct")
    parser.add_argument("--n_proc", "-n", type=int, default=64)
    parser.add_argument("--api", "-a", type=str, default="recurrent")
    parser.add_argument("--sampling", "-p", type=int, default=1)
    parser.add_argument('--force', action='store_true', help='force to overrite')
    # [modified] options of --api recurrent-improved (defaults: the original loop)
    parser.add_argument("--heads", type=int, default=1, help="number of memory heads")
    parser.add_argument("--head_tokens", type=int, default=None, help="max_tokens of each memory update (default RECURRENT_MAX_NEW)")
    parser.add_argument("--skip_query", choices=["none", "q", "qm"], default="none", help="query for chunk skipping")
    parser.add_argument("--skip_rate", type=float, default=0.0, help="target share of chunks to skip")
    parser.add_argument("--skip_stem", type=int, choices=[0, 1], default=1, help="scorer: Porter stemming")
    parser.add_argument("--skip_title_weight", type=float, default=3.0, help="scorer: weight of paragraph title words")
    parser.add_argument("--skip_combine", choices=["sum", "max", "concat"], default="sum",
                        help="scorer: how question and memory scores are combined")
    args = parser.parse_args()
    if args.head_tokens is None:  # [modified]
        from utils.envs import RECURRENT_MAX_NEW
        args.head_tokens = RECURRENT_MAX_NEW
    main()

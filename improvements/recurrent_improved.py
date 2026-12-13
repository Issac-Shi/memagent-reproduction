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
# Modified from taskutils/memory_eval/utils/recurrent.py of https://github.com/BytedTsinghua-SIA/MemAgent
# (commit ef4219b). Changes:
#   - Records each question's reading trace: which chunks were read, the memory after every update, and the
#     tokens and time of every model call.
#   - Optional chunk skipping: a chunk with a low BM25 score is skipped without a model call, and the memory is
#     carried over unchanged (see chunk_scoring.py). By default the scorer uses Porter stemming and counts title
#     words three times, and the question-plus-memory query adds the normalized question and memory scores; these
#     settings were chosen on a validation set disjoint from the test questions
#     (scripts/improve/local/compare_scorers.py).
#   - Optional multi-head memory (after MHM, arXiv:2607.01523): the memory is split into several heads, the model
#     sees all of them, and each update rewrites only the head with the fewest updates so far (ties go to the
#     lowest index); the other heads are kept unchanged.
# With the default LoopConfig (no skipping, one head) every request is identical to the original: same prompts
# (imported from the original module), sampling parameters and max_tokens.
import time
from dataclasses import asdict, dataclass

from utils import extract_solution
from utils.aio import get_async_client
from utils.envs import API_KEY, RECURRENT_CHUNK_SIZE, RECURRENT_MAX_CONTEXT_LEN, RECURRENT_MAX_NEW, URL
from utils.recurrent import NO_MEMORY, TEMPLATE, TEMPLATE_FINAL, clip_long_string

from chunk_scoring import ChunkScorer, chunk_docs, n_reads, read_current

# Multi-head prompts: the original prompts, with the memory shown as numbered parts and one part to rewrite.
# Each line ends in an explicit newline escape, so the space after "<problem>" (as in the original) is kept.
TEMPLATE_MH = (
    "You are presented with a problem, a section of an article that may contain the answer to the problem, and a "
    "previous memory that is divided into {n_heads} parts. Please read the provided section carefully and update "
    "memory part {head} with the new information that helps to answer the problem. Only memory part {head} is "
    "replaced by your output; the other parts are kept unchanged. Be sure to retain all relevant details from "
    "memory part {head} while adding any new, useful information.\n"
    "\n"
    "<problem> \n"
    "{prompt}\n"
    "</problem>\n"
    "\n"
    "{memory}\n"
    "\n"
    "<section>\n"
    "{chunk}\n"
    "</section>\n"
    "\n"
    "Updated memory part {head}:\n"
)

TEMPLATE_MH_FINAL = (
    "You are presented with a problem and a previous memory that is divided into {n_heads} parts. Please answer the "
    "problem based on the previous memory and format your response as follows \"Therefore, the answer is (insert "
    "answer here)\".\n"
    "\n"
    "<problem> \n"
    "{prompt}\n"
    "</problem>\n"
    "\n"
    "{memory}\n"
    "\n"
    "Your answer:\n"
)


# Words of the prompts; the memory often repeats them, so they are not used as query terms.
PROMPT_WORDS = " ".join([TEMPLATE, TEMPLATE_FINAL, TEMPLATE_MH, TEMPLATE_MH_FINAL, NO_MEMORY])


@dataclass(frozen=True)
class LoopConfig:
    heads: int = 1                       # number of memory heads (1 = the original single memory)
    head_tokens: int = RECURRENT_MAX_NEW  # max_tokens of each memory update
    skip_query: str = "none"             # "none" (read every chunk), "q" (question), "qm" (question + memory)
    skip_rate: float = 0.0               # target share of chunks to skip
    skip_stem: bool = True               # scorer: Porter stemming
    skip_title_weight: float = 3.0       # scorer: paragraph title words count this many times
    skip_combine: str = "sum"            # scorer: how the question and memory scores are combined

    def __post_init__(self):
        assert self.heads >= 1 and self.head_tokens >= 1
        assert self.skip_query in ("none", "q", "qm")
        assert self.skip_combine in ("sum", "max", "concat") and self.skip_title_weight >= 1
        assert 0.0 <= self.skip_rate < 1.0
        assert self.skip_query != "none" or self.skip_rate == 0.0


def format_heads(heads):
    return "\n\n".join(f"<memory_{h + 1}>\n{m}\n</memory_{h + 1}>" for h, m in enumerate(heads))


def update_prompt(cfg, prompt, heads, chunk, head):
    if cfg.heads == 1:
        return TEMPLATE.format(prompt=prompt, chunk=chunk, memory=heads[0])
    return TEMPLATE_MH.format(prompt=prompt, chunk=chunk, memory=format_heads(heads),
                              n_heads=cfg.heads, head=head + 1)


def final_prompt(cfg, prompt, heads):
    if cfg.heads == 1:
        return TEMPLATE_FINAL.format(prompt=prompt, memory=heads[0])
    return TEMPLATE_MH_FINAL.format(prompt=prompt, memory=format_heads(heads), n_heads=cfg.heads)


def memory_text(heads):
    return "\n".join(m for m in heads if m != NO_MEMORY)


async def _chat(session, model, msg, max_tokens, temperature, top_p, trace, kind, chunk):
    t0 = time.time()
    async with session.post(
        url=URL + "/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json=dict(model=model,
                  messages=[{"role": "user", "content": msg}],
                  temperature=temperature,
                  top_p=top_p,
                  max_tokens=max_tokens)
    ) as resp:
        status = resp.status
        if status != 200:
            print(f"{status=}, {model=}")
            return None
        data = await resp.json()
    usage = data.get("usage") or {}
    trace["calls"].append(dict(kind=kind, chunk=chunk,
                               prompt_tokens=usage.get("prompt_tokens"),
                               completion_tokens=usage.get("completion_tokens"),
                               seconds=round(time.time() - t0, 3)))
    return data["choices"][0]["message"]["content"]


async def async_query_llm(item, model, tokenizer, cfg=LoopConfig(), temperature=0.7, top_p=0.95, stop=None):
    """Returns (final response, trace); the response is '' if a request failed (the question is then re-run)."""
    idx = item["_id"]
    context = item["context"].strip()
    prompt = item['input'].strip()
    trace = dict(_id=idx, config=asdict(cfg), chunks=[], updates=[], calls=[])
    t_start = time.time()
    session = await get_async_client()
    async with session:
        try:
            max_len = RECURRENT_MAX_CONTEXT_LEN
            input_ids = tokenizer.encode(context)
            if len(input_ids) > max_len:
                input_ids = input_ids[:max_len//2] + input_ids[-max_len//2:]
            pieces = [input_ids[i:i + RECURRENT_CHUNK_SIZE] for i in range(0, len(input_ids), RECURRENT_CHUNK_SIZE)]
            chunks = [tokenizer.decode(p) for p in pieces]
            docs = chunk_docs(chunks)
            heads = [NO_MEMORY] * cfg.heads
            n_updates = [0] * cfg.heads
            skipping = cfg.skip_query != "none"
            budget = n_reads(len(chunks), cfg.skip_rate) if skipping else len(chunks)
            if skipping:
                scorer = ChunkScorer(chunks, prompt, exclude_text=PROMPT_WORDS, stem=cfg.skip_stem,
                                     title_weight=cfg.skip_title_weight, combine=cfg.skip_combine)
                q_scores = scorer.chunk_scores()
            for i, chunk in enumerate(chunks):
                score, read = None, True
                if skipping:
                    if cfg.skip_query == "q":
                        rest = q_scores[i:]
                    else:
                        rest = scorer.chunk_scores(memory=memory_text(heads), start=i)
                    score = rest[0]
                    read = read_current(rest, budget)
                rec = dict(docs=docs[i], tokens=len(pieces[i]), read=read, head=None,
                           score=None if score is None else round(score, 4))
                trace["chunks"].append(rec)
                if not read:
                    continue
                budget -= 1
                h = min(range(cfg.heads), key=lambda k: (n_updates[k], k))
                msg = update_prompt(cfg, prompt, heads, chunk, h)
                if idx == 0:
                    print("user:")
                    print(clip_long_string(msg))
                content = await _chat(session, model, msg, cfg.head_tokens, temperature, top_p, trace, "update", i)
                if content is None:
                    return '', trace
                heads[h], _ = extract_solution(content)
                n_updates[h] += 1
                rec["head"] = h
                trace["updates"].append(dict(chunk=i, head=h, memory=heads[h]))
                if idx == 0:
                    print("assistant:")
                    print(clip_long_string(heads[h]))
            msg = final_prompt(cfg, prompt, heads)
            if idx == 0:
                print("user:")
                print(clip_long_string(msg))
            content = await _chat(session, model, msg, RECURRENT_MAX_NEW, temperature, top_p, trace, "final", None)
            if content is None:
                return '', trace
            if idx == 0:
                print("assistant:")
                print(content)
            trace["seconds"] = round(time.time() - t_start, 3)
            return content, trace
        except KeyboardInterrupt as e:
            raise e
        except Exception:
            import traceback
            traceback.print_exc()
            return '', trace

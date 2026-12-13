# Improvements to the reading loop

Our methods for the final project. Both change only the loop around the released models; no model is trained, and the authors' code in `third_party/MemAgent` stays unmodified.

| File | Origin | Contents |
| --- | --- | --- |
| `chunk_scoring.py` | **Ours** | BM25 score of each chunk, read budget, and the rule that decides whether to read the current chunk |
| `recurrent_improved.py` | Authors' `utils/recurrent.py`, modified | The reading loop with optional chunk skipping and multi-head memory; records a trace of every question |
| `ruler_hqa.py` | Authors' `ruler_hqa.py`, modified | The evaluation script with the options below (`--api recurrent-improved`) |
| `porter_stemmer.py` | NLTK 3.8.1, shortened | Porter stemmer used by the scorer |

The modified files keep their Apache-2.0 headers, which list our changes.

## Methods

- **Relevance-gated reading** (ours): before each chunk, a BM25 score decides whether it is read. A skipped chunk costs no model call and leaves the memory unchanged. The skip rate is set in advance, so a document of *n* chunks is read with exactly *n* − round(*r·n*) reading calls (at least one).
- **Multi-head memory** (idea and update rule from [MHM](https://arxiv.org/abs/2607.01523); our implementation for MemAgent's prompts): the memory is split into heads, and each call rewrites only the least recently updated one.

With the default options the loop sends byte-for-byte the same requests as the authors' loop (checked by `tests/test_loop_mock.py`).

## Options

| Option | Values | Meaning |
| --- | --- | --- |
| `--skip_query` | `none` (default), `q`, `qm` | `none`: read every chunk; `q`: BM25 query of the question; `qm`: BM25 query of the question and the current memory |
| `--skip_rate` | 0 to 1 | Share of chunks to skip |
| `--heads` | 1 (default), 2, … | Number of memory heads |
| `--head_tokens` | 1024 (default) | Maximum tokens of one memory update |
| `--skip_stem`, `--skip_title_weight`, `--skip_combine` | 1, 3, `sum` (defaults) | Scorer settings, chosen on a validation set ([comparison](../docs/scorer_comparison.txt)) |

## Run

The server needs the reproduction environment (steps 1 and 2 of the [main README](../README.md#reproduction-part-1)). Copy `improvements/*.py` to `/root/autodl-tmp/improvements/` and `scripts/improve/server/` to `/root/autodl-tmp/scripts/improve/`. Then run:

```bash
cd /root/autodl-tmp/scripts/improve
bash run_skip.sh smoke    # 16 questions, checks the setup
bash run_skip.sh full     # A and B at 28K and 56K, all skipping configurations
RUN_GROUPS=A LENS=800 CONFIGS="full q30 q50 q70" bash run_skip.sh full    # A at 112K
```

Multi-head configurations (`h4`, `q30h4`) also need a passed format check on the validation set: build it with `scripts/improve/local/build_validation.py`, copy it to `/root/autodl-tmp/hotpotqa_val/`, and run `bash run_skip.sh val`. Then `run_mhm.sh` runs the multi-head stages in order: B twice, A at 28K and 56K, and A at 112K (full read and `h4`). `DEADMAN_MIN` shuts the machine down after that many minutes in any case:

```bash
DATE=2026-11-29 DEADMAN_MIN=1040 setsid nohup bash run_mhm.sh > run_mhm.out 2>&1 &
```

Configuration names: `q30` = BM25 query of the question only, 30% of the chunks skipped; `qm50` = BM25 query of the question and the current memory, 50% skipped; `h4` = four memory heads, every chunk read; `q30h4` = BM25 query of the question only, 30% skipped, with four memory heads.

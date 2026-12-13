# MemAgent: Reproduction and Training-Free Improvements

Final project for DATS-SHU-200 Data Mining, by Jiayue Shi.

**MemAgent** ([arXiv v1](https://arxiv.org/abs/2507.02259v1), ICLR 2026 Oral) answers questions about long documents. It reads the document in 5K-token chunks, overwrites a fixed 1K-token memory after each chunk, and answers from the memory alone. The memory-update policy is trained with reinforcement learning (RL).

This repository has two parts:

1. **Reproduction** of the main long-context QA result with the authors' released weights and unmodified code.
2. **Improvements (our work)**: two changes to the reading loop that need no training. *Relevance-gated reading* skips chunks that BM25 scores as irrelevant to the question. *Multi-head memory* splits the memory so that each update rewrites only one part (after [MHM](https://arxiv.org/abs/2607.01523)).

| What | Where | Origin |
| --- | --- | --- |
| MemAgent evaluation code | [`third_party/MemAgent`](https://github.com/BytedTsinghua-SIA/MemAgent/tree/ef4219b23499a069cb00e5daff4c426d4c600851) | Authors (submodule at `ef4219b`, unmodified) |
| Improved reading loop | [`improvements/`](improvements/README.md) | **Ours**; two files are modified copies of the authors' files, marked in their headers |
| Run, analysis and report scripts, tests | `run_all.sh`, `scripts/`, `tests/` | **Ours** |
| Model outputs and scores | [`results/`](results/README.md) | **Ours** |

## Part 1: Reproduction

### Setup

| Group | Model | How the model reads the document | Role |
| --- | --- | --- | --- |
| A | [RL-MemoryAgent-7B](https://huggingface.co/BytedTsinghua-SIA/RL-MemoryAgent-7B) | Chunk by chunk, 5K tokens at a time. After each chunk it rewrites a 1K-token memory; at the end it answers from the memory alone. | The method (MemAgent) |
| B | Qwen2.5-7B-Instruct, the model A was trained from | The same chunk-by-chunk memory procedure as A | Ablation: memory without RL training |
| C | Qwen2.5-7B-Instruct, context extended to 128K with YaRN | The whole document and the question in a single prompt; no memory | Baseline: standard long-context reading |

- **Benchmark**: RULER-HotpotQA. Each multi-hop question comes with a document in which the passages needed to answer it are mixed with distractor passages. The document is 7K, 14K, 28K, 56K or 112K tokens long (50 to 800 passages). Every length uses the same 128 questions.
- **Scope**: our compute is a single rented RTX 4090 (24 GB), so we run a reduced scope: A and B at 7K–56K, C at 7K–28K.
- **Inference**: vLLM 0.8.2 with default parameters; group C adds `--max-model-len 42000`. We use the V0 engine (`VLLM_USE_V1=0`) because the default V1 engine does not fit in 24 GB ([details](docs/repro_notes.md)).
- **Metric**: sub_em, the accuracy metric in the authors' code. An answer counts as correct if, after normalization, it contains the gold answer or is contained in it.

### Results

Accuracy (%) on 128 questions per cell.

| Group | Source | 7K | 14K | 28K | 56K |
| --- | --- | ---: | ---: | ---: | ---: |
| A: RL-MemoryAgent-7B | Paper (v1, Table 2) | 82.03 | 79.69 | 78.91 | 77.34 |
| | **Ours** | **78.91** | **79.69** | **75.78** | **78.91** |
| B: Qwen2.5-7B, memory without RL | Paper (v1, Fig. 5)\* | 59.38 | 52.34 | 51.56 | 47.66 |
| | **Ours** | **57.81** | **53.91** | **53.12** | **50.00** |
| C: Qwen2.5-7B, full context | Paper (ICLR, Table 1) | 52.34 | 57.03 | 51.56 | 44.53 |
| | **Ours** | **53.12** | **54.69** | **48.44** | — |

\* Fig. 5 shows this curve without numbers. The values are read from the figure's vector graphics.

- **Our results match the paper** (ours vs. paper): every cell of A, B and C is within 3.13 points of the paper, a difference expected from sampling with 128 questions per cell ([details](results/README.md#comparison-with-the-paper)).
- **MemAgent does not degrade with length** (A and B, 7K → 56K): A scores 78.91 at both 7K and 56K, while B, which uses the same memory without RL, drops from 57.81 to 50.00.
- **Memory beats full-context reading** (A vs. C): A is 25–27 points above C at 7K–28K.
- **RL training makes the memory effective** (A vs. B): A is 21–29 points above B at 7K–56K.

## Part 2: Improvements

### Setup

| Method | What changes in the loop | Origin |
| --- | --- | --- |
| Relevance-gated reading | Before each chunk, BM25 scores it against the question, or against the question and the current memory. The lowest-scoring chunks are skipped: no model call, and the memory stays unchanged. The skip rate (30%, 50% or 70%) is fixed in advance. | **Ours** |
| Multi-head memory | The memory is split into four heads of up to 1K tokens. Each call rewrites only the head that was updated least recently. | Idea and update rule from [MHM](https://arxiv.org/abs/2607.01523); adaptation to MemAgent ours |

- **Baseline**: the *full read*, the original loop of the same model, with every chunk read and one memory. It is run again with our loop, so its values differ from Part 1 by sampling.
- **Lengths**: A at 28K, 56K and 112K, B at 28K and 56K, on the same 128 questions as Part 1.
- **Runs**: A is run once. B varies more between runs, so each B configuration is run twice and the two runs are averaged.
- **Metric**: sub_em, as in Part 1. Changes are in points against the full read, tested on the same questions ([intervals and tests](results/README.md#part-2-improvements)).

### Results: relevance-gated reading

Change in accuracy of A in points and, in parentheses, running time as a share of the full read:

| Length | Full read (original) | Skip 30% | Skip 50% | Skip 70% |
| --- | ---: | ---: | ---: | ---: |
| 28K | 75.0 | −0.8 (61%) | −6.3 (42%) | −8.6 (28%) |
| 56K | 77.3 | 0.0 (64%) | −9.4 (40%) | −15.6 (23%) |
| 112K | 77.3 | **+0.8 (60%)** | **−3.1 (40%)** | −7.8 (21%) |

- **Skipping 30% of the chunks causes no measurable loss** (A, all lengths): accuracy changes by −0.8 to +0.8 points, and the running time falls by 36–40%.
- **At 112K, half of the chunks can be skipped** (A, 50% skipped): accuracy falls by 3.1 points (not significant, p = 0.50), and the running time by 60%.
- **The loss comes from skipped evidence** (A): accuracy does not fall on questions whose evidence was all read; on questions with skipped evidence, it falls from 75% in the full read to 36%. In our runs, skipping was safe when the number of chunks read roughly covered the chunks related to the question.
- **The untrained agent loses nothing measurable** (B, up to 70% skipped): fewer updates also mean fewer chances to forget.
- **Adding the memory to the BM25 query does not improve accuracy** (BM25 query: question only vs. question + memory; A and B at 28K and 56K): none of the 12 differences is significant.

### Results: multi-head memory

Four heads of 1K tokens against one, every chunk read. *Forgotten*: share of questions whose answer entered the memory but is missing at the end.

| Setting | One head (original) | Four heads | Change | Forgotten (%) |
| --- | ---: | ---: | ---: | ---: |
| A, 28K | 75.0 | 75.0 | 0.0 | 1.6 → 0.0 |
| A, 56K | 77.3 | 75.0 | −2.3 | 6.3 → 3.1 |
| A, 112K | 77.3 | 75.0 | −2.3 | 6.3 → 1.6 |
| B, 28K | 49.2 | 40.6 | −8.6 | 10.6 → 0.8 |
| B, 56K | 43.4 | 33.2 | −10.2 | 18.9 → 7.5 |

- **Less forgetting does not lead to better answers** (four heads vs. one): accuracy does not change measurably for A and falls for B (p = 0.044 at 28K, p = 0.014 at 56K).
- **Correct heads can be outvoted** (B): when only one of the four heads holds the answer, B answers correctly in 15% of the cases; when all four do, in 85%.

All configurations with confidence intervals are in [`results/`](results/README.md#part-2-improvements).

## Reproduce

```bash
git clone --recursive https://github.com/Issac-Shi/memagent-reproduction.git
```

### Reproduction (Part 1)

The scripts assume an AutoDL GPU instance (Python 3.12, CUDA ≥ 12.4, 24 GB GPU) with the data disk at `/root/autodl-tmp`. Copy `requirements-lock.txt` and `run_all.sh` to `/root/autodl-tmp/`, and the contents of `scripts/server/` to `/root/autodl-tmp/scripts/`. Then run:

```bash
bash /root/autodl-tmp/scripts/step1_install.sh    # locked dependencies (vLLM 0.8.2)
bash /root/autodl-tmp/scripts/step2_download.sh   # authors' code at ef4219b, models, test data
bash /root/autodl-tmp/scripts/step3_make_128k.sh  # YaRN 128K config for group C
bash /root/autodl-tmp/scripts/step4_trial.sh      # group A at 7K
bash /root/autodl-tmp/run_all.sh                  # groups A → C → B at all lengths
```

`run_all.sh` writes the accuracy table to `/root/autodl-tmp/logs/summary.txt`.

### Improvements (Part 2)

See [`improvements/README.md`](improvements/README.md#run).

### Check the results without a GPU

```bash
python -I scripts/local/verify_results.py    # re-scores every answer, checks the manifests
python -m unittest discover -s tests         # gate and loop tests against a mock server
```

[`scripts/report/`](scripts/report/README.md) recomputes every number, table and figure of the final report.

## Repository

| Path | Contents |
| --- | --- |
| `improvements/` | The improved reading loop (Part 2) |
| `results/` | One directory per run: per-question outputs, reading traces, summary, manifest |
| `run_all.sh`, `scripts/server/` | Reproduction runs on the GPU server (Part 1) |
| `scripts/improve/` | Improvement runs (`server/`) and their analysis (`local/`) |
| `scripts/local/` | Re-scores every stored answer and checks each result file against its manifest; needs no GPU |
| `scripts/report/` | Numbers, tables and figures of the final report |
| `tests/` | Tests that need no GPU |
| `requirements-lock.txt` | Locked dependencies (Python 3.12, Linux x86_64) |
| `third_party/MemAgent` | Authors' code (git submodule, pinned at `ef4219b`) |
| `docs/` | [Reproduction notes](docs/repro_notes.md), [test-data statistics](docs/data_stats.md), [scorer comparison](docs/scorer_comparison.txt), [AI usage](docs/AI_USAGE.md) |

## Versions

| Version | Date | Changes |
| --- | --- | --- |
| **v2.0.0 (latest)** | **2026‑12‑13** | **Version submitted with the final report** |
| v1.2.1 | 2026‑12‑13 | Public commit IDs in the reproduction manifests; the multi-head runs and the scorer choice documented |
| v1.2.0 | 2026‑12‑13 | Clearer wording of the improvement results; working link to the authors' code |
| v1.1.0 | 2026‑12‑13 | Improvements to the reading loop, their results and analysis |
| v1.0.0 | 2026‑11‑13 | Version submitted with the HW3 report |
| v0.2.6 | 2026‑11‑12 | Findings worded as conclusions; why our numbers differ slightly from the paper |
| v0.2.5 | 2026‑11‑12 | Clearer setup, comparisons and notes |
| v0.2.4 | 2026‑11‑12 | Changelog wording |
| v0.2.3 | 2026‑11‑12 | Local tool settings no longer tracked |
| v0.2.2 | 2026‑11‑12 | Whole repository in English |
| v0.2.1 | 2026‑11‑12 | README and results summary in English |
| v0.2.0 | 2026‑11‑12 | Baseline reproduction results |
| v0.1.0 | 2026‑11‑12 | Repository setup |

Details: [CHANGELOG.md](CHANGELOG.md).

## License

The authors' code in `third_party/MemAgent` and the modified copies in `improvements/` are under the authors' Apache-2.0 license. `improvements/porter_stemmer.py` comes from NLTK, also under Apache-2.0.

# Results

Each run has its own directory, `<date>_<group>_<description>/`, containing:

- `ruler_hqa_<length>/<method>.jsonl`: the authors' evaluation output, one line per question;
- `summary.txt`: accuracy for each result file;
- `manifest.json`: commits, software versions, GPU, commands, environment variables, and the scores and SHA-256 of each result file;
- `logs/`: evaluation logs.

Improvement runs also contain `ruler_hqa_<length>/traces/<method>.jsonl`: for every question, the chunks read, the memory after each update, and the tokens and time of each model call.

Most improvement runs also contain `env_info.json` (software versions, GPU, the authors' commit and the SHA-256 of our loop's files). Runs with the probe check contain `probe_*.json`: the output of a fixed prompt with greedy decoding, which must match a reference byte for byte before any evaluation, so that all runs of a group use a server that behaves identically.

To check every result file against its manifest (128 questions, SHA-256, recomputed scores):

```bash
python -I scripts/local/verify_results.py
```

Contents: [Part 1: Reproduction](#part-1-reproduction) · [Part 2: Improvements](#part-2-improvements)

## Part 1: Reproduction

### Accuracy (%)

- **sub_em** (main metric): the authors' metric. A prediction is correct if, after normalization, it contains the gold answer or is contained in it.
- **strict** (paper, ICLR version, Appendix A.4): a prediction is correct only if it contains the gold answer.

| Group | Source | 7K | 14K | 28K | 56K |
| --- | --- | ---: | ---: | ---: | ---: |
| A: RL-MemoryAgent-7B | Paper (v1, Table 2) | 82.03 | 79.69 | 78.91 | 77.34 |
| | Ours, sub_em | **78.91** | **79.69** | **75.78** | **78.91** |
| | Ours, strict | 72.66 | 71.09 | 68.75 | 70.31 |
| B: Qwen2.5-7B, memory without RL | Paper (v1, Fig. 5)\* | 59.38 | 52.34 | 51.56 | 47.66 |
| | Ours, sub_em | **57.81** | **53.91** | **53.12** | **50.00** |
| | Ours, strict | 51.56 | 47.66 | 48.44 | 45.31 |
| C: Qwen2.5-7B, full context | Paper (ICLR, Table 1) | 52.34 | 57.03 | 51.56 | 44.53 |
| | Ours, sub_em | **53.12** | **54.69** | **48.44** | — |
| | Ours, strict | 47.66 | 46.09 | 41.41 | — |

\* Fig. 5 shows this curve without numbers. The values are read from the figure's vector graphics.

Each cell has 128 questions. C was run up to 28K. Questions where the code could not extract an answer count as wrong: A has 0 at every length, B has 0 / 2 / 0 / 0, and C has 1 / 3 / 1.

### Comparison with the paper

**Our results agree with the paper.** Every cell is within 3.13 points of the paper's value (at most 4 of 128 questions), the differences go in both directions, and the gaps between groups support the same conclusions as the paper.

All differences below are in percentage points.

**Ours minus paper** (sub_em; positive means ours is higher):

| Group | 7K | 14K | 28K | 56K |
| --- | ---: | ---: | ---: | ---: |
| A: RL-MemoryAgent-7B | −3.12 | 0.00 | −3.13 | +1.57 |
| B: Qwen2.5-7B, memory without RL | −1.57 | +1.57 | +1.56 | +2.34 |
| C: Qwen2.5-7B, full context | +0.78 | −2.34 | −3.12 | — |

**Gaps between groups**:

| Gap | Source | 7K | 14K | 28K | 56K |
| --- | --- | ---: | ---: | ---: | ---: |
| A − C (memory vs. full context) | Paper | 29.69 | 22.66 | 27.35 | 32.81 |
| | Ours, sub_em | 25.79 | 25.00 | 27.34 | — |
| | Ours, strict | 25.00 | 25.00 | 27.34 | — |
| A − B (RL vs. no RL) | Paper | 22.65 | 27.35 | 27.35 | 29.68 |
| | Ours, sub_em | 21.10 | 25.78 | 22.66 | 28.91 |
| | Ours, strict | 21.10 | 23.43 | 20.31 | 25.00 |

- **Our results match the paper** (ours vs. paper): every cell of A, B and C is within 3.13 points of the paper. A does not drop with length (78.91 at 7K and at 56K).
- **Memory beats full-context reading** (A vs. C): A is 25–27 points above C at 7K–28K; the paper's gap is 23–30.
- **RL training makes the memory effective** (A vs. B): A is 21–29 points above B; the paper's gap is 23–30. B declines with length, from 57.81 to 50.00 (paper: 59.38 to 47.66).
- **The gaps do not depend on the scoring rule** (strict scoring): both gaps stay between 20 and 27 points.

#### Sources of the small differences

- **Sampling**: answers are sampled (temperature 0.7, top_p 0.95), so two runs of the same model give slightly different answers. Our single-GPU vLLM server also batches requests differently from the authors' multi-GPU Ray Serve deployment.
- **Sample size**: with 128 questions per cell, one question is worth 0.78 points. The standard error of a single cell is about 3.5 points near 80% accuracy and 4.4 points near 50%; every difference from the paper is smaller than that.
- **Independent evaluation**: PI-Mem ([arXiv:2608.03048](https://arxiv.org/abs/2608.03048), Table 1) reports 75.00–82.81 at 7K–56K for the officially released MemAgent checkpoint. Our A (75.78–79.69) lies in the same range.

### Answer format (A, 7K)

The paper's training template asks for the answer in `\boxed{}` (ICLR version, Table 5), while the evaluation code and Appendix A.4 use "the answer is". We ran both formats at 7K:

| Answer format | sub_em | strict |
| --- | ---: | ---: |
| "the answer is" (`--api recurrent`, used for all results above) | 78.91 | 72.66 |
| `\boxed{}` (`--api recurrent-boxed`) | 78.91 | 67.97 |

## Part 2: Improvements

The methods are described in [`improvements/`](../improvements/README.md). Every configuration is compared with the **full read**, the original loop (every chunk read, one memory), of the same group and length, on the same 128 questions.

- **Change**: difference in sub_em in points, with a 95% paired bootstrap interval over questions; **p**: exact two-sided sign-flip test (for one run, the exact McNemar test).
- **Runs**: A is run once. B varies more between runs, so each B configuration is run twice and the two results of each question are averaged.
- **Reads**: chunks read per question. **Prompt tokens** and **time** are relative to the full read.
- **Evidence read**: share of questions whose supporting sentences (annotated by HotpotQA) all lie in chunks that were read.
- **Forgotten**: share of questions whose answer was in the memory after some update but not at the end (yes/no questions left out).
- **Configuration**: the BM25 query (the question, or the question and the current memory) with the share of chunks skipped, the number of memory heads, or both.
- **File**: the method part of the file name, e.g. `MemoryAgent-7B-q30.jsonl`.

### A: RL-MemoryAgent-7B, 28K

| Configuration | File | sub_em | Change [95% CI] | p | strict | Reads | Prompt tokens | Time | Evidence read | Forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full read | `full` | 75.0 | — | — | 66.4 | 6.1 | 100% | 100% | 100.0 | 1.6 |
| question, 30% | `q30` | 74.2 | −0.8 [−5.5, +3.9] | 1.00 | 66.4 | 4.1 | 67% | 61% | 92.2 | 2.4 |
| question, 50% | `q50` | 68.8 | −6.3 [−13.3, 0.0] | 0.12 | 60.2 | 3.0 | 50% | 42% | 78.9 | 2.4 |
| question, 70% | `q70` | 66.4 | −8.6 [−15.6, −1.6] | 0.035 | 57.8 | 2.0 | 34% | 28% | 59.4 | 0.0 |
| question + memory, 30% | `qm30` | 75.0 | 0.0 [−5.5, +5.5] | 1.00 | 66.4 | 4.1 | 67% | 63% | 95.3 | 1.6 |
| question + memory, 50% | `qm50` | 70.3 | −4.7 [−10.9, +1.6] | 0.21 | 59.4 | 3.0 | 50% | 44% | 78.9 | 0.0 |
| question + memory, 70% | `qm70` | 62.5 | −12.5 [−20.3, −4.7] | 0.004 | 53.9 | 2.0 | 34% | 27% | 60.9 | 0.8 |
| 4 heads | `h4` | 75.0 | 0.0 [−5.5, +5.5] | 1.00 | 68.0 | 6.1 | 109% | 97% | 100.0 | 0.0 |
| question, 30%, 4 heads | `q30h4` | 76.6 | +1.6 [−3.9, +7.0] | 0.79 | 68.0 | 4.1 | 71% | 60% | 92.2 | 0.0 |

### A: RL-MemoryAgent-7B, 56K

| Configuration | File | sub_em | Change [95% CI] | p | strict | Reads | Prompt tokens | Time | Evidence read | Forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full read | `full` | 77.3 | — | — | 70.3 | 11.8 | 100% | 100% | 100.0 | 6.3 |
| question, 30% | `q30` | 77.3 | 0.0 [−6.3, +6.3] | 1.00 | 70.3 | 8.0 | 70% | 64% | 96.9 | 3.1 |
| question, 50% | `q50` | 68.0 | −9.4 [−16.4, −2.3] | 0.023 | 59.4 | 5.8 | 51% | 40% | 76.6 | 1.6 |
| question, 70% | `q70` | 61.7 | −15.6 [−24.2, −7.0] | < 0.001 | 53.9 | 3.8 | 33% | 23% | 60.9 | 0.0 |
| question + memory, 30% | `qm30` | 75.8 | −1.6 [−7.0, +3.9] | 0.79 | 67.2 | 8.0 | 70% | 63% | 96.9 | 1.6 |
| question + memory, 50% | `qm50` | 67.2 | −10.2 [−16.4, −3.9] | 0.004 | 59.4 | 5.8 | 51% | 39% | 79.7 | 0.8 |
| question + memory, 70% | `qm70` | 57.8 | −19.5 [−28.1, −11.7] | < 0.001 | 52.3 | 3.8 | 33% | 24% | 57.8 | 3.1 |
| 4 heads | `h4` | 75.0 | −2.3 [−8.6, +3.1] | 0.61 | 67.2 | 11.8 | 113% | 100% | 100.0 | 3.1 |
| question, 30%, 4 heads | `q30h4` | 75.8 | −1.6 [−7.0, +3.9] | 0.77 | 68.8 | 8.0 | 77% | 59% | 96.9 | 0.0 |

### A: RL-MemoryAgent-7B, 112K

| Configuration | File | sub_em | Change [95% CI] | p | strict | Reads | Prompt tokens | Time | Evidence read | Forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full read | `full` | 77.3 | — | — | 68.8 | 22.9 | 100% | 100% | 100.0 | 6.3 |
| question, 30% | `q30` | 78.1 | +0.8 [−5.5, +7.0] | 1.00 | 68.8 | 15.9 | 70% | 60% | 96.1 | 3.1 |
| question, 50% | `q50` | 74.2 | −3.1 [−10.2, +3.9] | 0.50 | 65.6 | 11.1 | 48% | 40% | 89.8 | 3.1 |
| question, 70% | `q70` | 69.5 | −7.8 [−15.6, 0.0] | 0.087 | 61.7 | 7.0 | 30% | 21% | 65.6 | 2.4 |
| 4 heads | `h4` | 75.0 | −2.3 [−9.4, +3.9] | 0.65 | 68.8 | 22.9 | 118% | 116% | 100.0 | 1.6 |

### B: Qwen2.5-7B, memory without RL, 28K

| Configuration | File | sub_em | Change [95% CI] | p | strict | Reads | Prompt tokens | Time | Evidence read | Forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full read | `full` | 49.2 | — | — | 43.4 | 6.1 | 100% | 100% | 100.0 | 10.6 |
| question, 30% | `q30` | 48.8 | −0.4 [−6.3, +5.5] | 1.00 | 44.1 | 4.1 | 67% | 68% | 92.2 | 6.3 |
| question, 50% | `q50` | 48.8 | −0.4 [−5.9, +4.7] | 1.00 | 44.1 | 3.0 | 51% | 51% | 78.9 | 5.1 |
| question, 70% | `q70` | 46.9 | −2.3 [−9.8, +4.7] | 0.60 | 41.4 | 2.0 | 35% | 34% | 59.4 | 3.1 |
| question + memory, 30% | `qm30` | 47.7 | −1.6 [−7.4, +4.3] | 0.70 | 43.0 | 4.1 | 68% | 70% | 89.8 | 7.1 |
| question + memory, 50% | `qm50` | 45.7 | −3.5 [−9.0, +2.3] | 0.29 | 40.2 | 3.0 | 51% | 50% | 74.2 | 7.5 |
| question + memory, 70% | `qm70` | 43.8 | −5.5 [−12.5, +1.6] | 0.16 | 39.5 | 2.0 | 34% | 32% | 57.4 | 1.6 |
| 4 heads | `h4` | 40.6 | −8.6 [−16.4, −0.8] | 0.044 | 35.5 | 6.1 | 103% | 71% | 100.0 | 0.8 |
| question, 30%, 4 heads | `q30h4` | 46.1 | −3.1 [−10.9, +4.7] | 0.50 | 42.6 | 4.1 | 69% | 49% | 92.2 | 0.0 |

### B: Qwen2.5-7B, memory without RL, 56K

| Configuration | File | sub_em | Change [95% CI] | p | strict | Reads | Prompt tokens | Time | Evidence read | Forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full read | `full` | 43.4 | — | — | 39.5 | 11.8 | 100% | 100% | 100.0 | 18.9 |
| question, 30% | `q30` | 46.1 | +2.7 [−3.1, +9.0] | 0.47 | 40.6 | 8.0 | 71% | 75% | 96.9 | 13.4 |
| question, 50% | `q50` | 41.4 | −2.0 [−9.4, +5.1] | 0.68 | 35.9 | 5.8 | 51% | 54% | 76.6 | 11.4 |
| question, 70% | `q70` | 43.0 | −0.4 [−8.6, +7.8] | 1.00 | 37.5 | 3.8 | 34% | 34% | 60.9 | 3.9 |
| question + memory, 30% | `qm30` | 46.9 | +3.5 [−3.1, +10.2] | 0.37 | 42.2 | 8.0 | 71% | 74% | 94.9 | 12.6 |
| question + memory, 50% | `qm50` | 42.2 | −1.2 [−7.8, +5.5] | 0.82 | 37.9 | 5.8 | 51% | 53% | 78.9 | 9.8 |
| question + memory, 70% | `qm70` | 44.9 | +1.6 [−5.9, +8.6] | 0.76 | 40.2 | 3.8 | 34% | 33% | 62.5 | 3.1 |
| 4 heads | `h4` | 33.2 | −10.2 [−18.0, −2.7] | 0.014 | 28.5 | 11.8 | 103% | 67% | 100.0 | 7.5 |
| question, 30%, 4 heads | `q30h4` | 37.9 | −5.5 [−14.1, +2.7] | 0.24 | 33.2 | 8.0 | 73% | 48% | 96.9 | 4.3 |

### Which run directory holds which configuration

| Directory | Contents |
| --- | --- |
| `2026-11-28_AB_skip` | A (the only run) and B (first run) at 28K and 56K: full read and all skipping configurations |
| `2026-11-29_B_skip-842` | B, second run of the same configurations |
| `2026-11-29_A_mhm` | A with four heads at 28K and 56K |
| `2026-11-29_B_mhm-1`, `2026-11-29_B_mhm-2` | B with four heads at 28K and 56K, first and second run |
| `2026-11-29_A_mhm-112K` | A at 112K: full read and four heads |
| `2026-12-08_A_skip-112K` | A at 112K: skipping 30%, 50% and 70% |

The other improvement directories are checks: smoke tests (`*_skip-smoke-*`), the multi-head format check on the validation set (`2026-11-29_AB_mhm-val`), and repeated full reads of B at 28K that measure its run-to-run variation (`2026-11-29_B_diag-*`, `2026-11-29_B_full-repeat`).

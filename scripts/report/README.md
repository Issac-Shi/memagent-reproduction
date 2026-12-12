# Numbers, tables and figures of the final report

Everything in the report is computed from `results/`. No GPU or model weights are needed.

| Script | Output |
| --- | --- |
| `report_data.py` | `report_data.json`: every number, with paired differences, confidence intervals and tests |
| `report_tables.py` | LaTeX tables |
| `report_figures.py` | Figures (PDF and PNG) |

Three public files are needed besides this repository:

| File | Source |
| --- | --- |
| `data/hotpotqa_eval/eval_{200,400,800}.json` | [BytedTsinghua-SIA/hotpotqa](https://huggingface.co/datasets/BytedTsinghua-SIA/hotpotqa) |
| `data/hotpot_dev/validation-00000-of-00001.parquet` | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa), folder `distractor` |
| `data/qwen_tokenizer/tokenizer.json` | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |

From the repository root, with `pandas`, `pyarrow`, `tokenizers` and `matplotlib` installed:

```bash
python -I scripts/report/report_data.py data out
python -I scripts/report/report_tables.py out out/tables
python -I scripts/report/report_figures.py out out/figures
```

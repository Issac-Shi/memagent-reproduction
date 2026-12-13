# AI Usage

| Tool | Used for |
| --- | --- |
| Claude (claude.ai, Anthropic) | Understanding the MemAgent paper and code; planning the reproduction |
| Claude Code (Anthropic; model Claude Opus 5.5) | Writing the scripts and the modified reading loop in this repository; running the experiments on the GPU server; checking the results |

## Main uses

- **Reproduction**: which paper version the released weights correspond to, where the reference numbers come from, how the evaluation code scores answers, and a step-by-step run plan with a check for each step.
- **Experiments**: implementing chunk skipping and multi-head memory, comparing chunk scorers on the validation set, running the evaluations over SSH, and diagnosing problems on the server.
- **Analysis**: paired comparisons, cost, evidence read, and what happens to the answer in memory.

All accuracy numbers in this repository are computed by scripts from the result files produced on the server. All code and data in this repository have been manually reviewed and verified by the author.

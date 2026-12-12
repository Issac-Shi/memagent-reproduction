# AI Usage

| Tool | Used for |
| --- | --- |
| Claude (claude.ai, Anthropic) | Understanding the MemAgent paper and code; planning the reproduction |
| Claude Code (Anthropic; model Claude Opus 5.5) | Writing the scripts and the modified reading loop in this repository; running the experiments on the GPU server; checking and analyzing the results; drafting the final report |

## Main uses

- **Understanding the paper and code**: which paper version the released weights correspond to, where the reference numbers come from, and how the evaluation code scores answers.
- **Planning**: choosing the groups and document lengths, and writing a step-by-step run plan with a check for each step.
- **Running**: setting up the environment, running the evaluations over SSH, and diagnosing problems such as the vLLM engine failing to start.
- **Checking**: verifying that every result file is complete and recomputing all scores from the model outputs.
- **Improvements (final project)**:
  - implementing the training-free changes to the reading loop (chunk skipping, multi-head memory) in a modified copy of the authors' code;
  - choosing the chunk scorer on a validation set disjoint from the test questions;
  - running the experiments and analyzing them: paired comparisons, efficiency, evidence recall;
  - analyzing why multi-head memory lowered group B's accuracy: whether the answer stayed in memory, and how the final answer depended on the number of heads holding it.
- **Report**: drafting and editing the final report, and generating its tables and figures from the result files.
- **Diagnosing**: for example, a group-B baseline that came out lower on a second machine. This was checked by comparing every request with the authors' loop, by greedy decoding of fixed prompts on both machines, and by repeated runs.

All accuracy numbers in this repository are computed by scripts from the result files produced on the server. All code and data in this repository have been manually reviewed and verified by the author.

"""Fallback prompt P2 of Direction 2, prepared before the runs: used only if the validation run fails its format
criteria (memory tags or truncated updates). Adds one sentence, after MHM's instruction, to the multi-head update
prompt (TEMPLATE_MH) of recurrent_improved.py in the given directory; the single-head prompts and the final prompt
are not changed. Edits the file in place and checks the result by importing it.

Usage: python -I apply_p2_prompt.py <improvements dir>
"""
import importlib.util
import os
import sys

SENTENCE = "Directly output the new content of memory part {head} only, without tags, part numbers or the other parts."
OLD = '''    "memory part {head} while adding any new, useful information.\\n"
    "\\n"
    "<problem> \\n"'''
NEW = '''    "memory part {head} while adding any new, useful information. Directly output the new content of memory part "
    "{head} only, without tags, part numbers or the other parts.\\n"
    "\\n"
    "<problem> \\n"'''

path = os.path.join(sys.argv[1], "recurrent_improved.py")
src = open(path, encoding="utf-8").read()
if src.count(OLD) != 1:
    sys.exit(f"{path}: the TEMPLATE_MH text to change was not found exactly once (already patched?)")
src = src.replace(OLD, NEW).replace(
    "# With the default LoopConfig", "#   - Prompt P2: one more sentence in the multi-head update prompt (apply_p2_prompt.py).\n"
    "# With the default LoopConfig", 1)
open(path, "w", encoding="utf-8", newline="\n").write(src)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [sys.argv[1], os.path.join(REPO, "third_party", "MemAgent", "taskutils", "memory_eval")]
spec = importlib.util.spec_from_file_location("ri_p2", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert SENTENCE in mod.TEMPLATE_MH and SENTENCE.split("{")[0] not in mod.TEMPLATE_MH_FINAL
assert "Directly output" not in mod.TEMPLATE and "Directly output" not in mod.TEMPLATE_FINAL
print(f"P2 applied to {path}")

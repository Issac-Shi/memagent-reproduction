# Check every result file listed in each results/<run>/manifest.json:
#   1) it exists and its SHA-256 matches the manifest;
#   2) it has exactly 128 lines whose _id values are 0-127 (no duplicates, no missing questions); a manifest may set
#      another count in "n_questions" (the 16-question smoke runs);
#   3) the recomputed sub_em / strict / no_answer match the manifest and summary.txt;
#   4) the reading trace, if the manifest lists one, matches its SHA-256.
# Scoring uses normalize_answer from the authors' code (git submodule, unmodified).
# Usage (repository root): python -I scripts/local/verify_results.py [results dir, default results]
# Exit code 0 if every file passes, 1 otherwise.
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'MemAgent', 'taskutils', 'memory_eval'))
from utils import normalize_answer  # noqa: E402

N = 128
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'results')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def score(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8')]
    n = len(rows)
    return rows, dict(
        n=n,
        sub_em=round(100 * sum(x['judge_sub_em'] for x in rows) / n, 2),
        strict=round(100 * sum(1 for x in rows if x['pred'] and normalize_answer(x['answer']) in normalize_answer(x['pred'])) / n, 2),
        no_answer=sum(1 for x in rows if not x['pred']),
    )


bad = []
checked = 0
for run in sorted(os.listdir(root)):
    d = os.path.join(root, run)
    mf = os.path.join(d, 'manifest.json')
    if not os.path.isfile(mf):
        continue
    m = json.load(open(mf, encoding='utf-8'))
    n_exp = m.get('n_questions', N)
    summary = {}
    sp = os.path.join(d, 'summary.txt')
    if os.path.isfile(sp):
        # the first table only, its first six columns (improvement runs add more columns, and after a blank line
        # a multi-head table and a closing line)
        for line in open(sp, encoding='utf-8').read().splitlines()[1:]:
            if not line.strip():
                break
            p = line.split()
            if len(p) < 6 or not p[1].isdigit():
                continue
            name, L, n, sub_em, strict, no_ans = p[:6]
            summary[(name, int(L))] = (int(n), float(sub_em), float(strict), int(no_ans))
    print(f'== {run}')
    for rel, exp in sorted(m['results'].items()):
        p = os.path.join(d, rel)
        tag = f'{run}/{rel}'
        if not os.path.isfile(p):
            bad.append(f'{tag}: file not found')
            continue
        rows, s = score(p)
        ids = sorted(x['_id'] for x in rows)
        errs = []
        if sha256(p) != exp['sha256']:
            errs.append('SHA-256 mismatch')
        if s['n'] != n_exp:
            errs.append(f"{s['n']} lines, expected {n_exp}")
        if ids != list(range(n_exp)):
            errs.append(f'_id values are not 0-{n_exp - 1} ({len(set(ids))} unique)')
        if 'trace_sha256' in exp:
            tp = os.path.join(d, exp['trace'])
            if not os.path.isfile(tp):
                errs.append('trace file not found')
            elif sha256(tp) != exp['trace_sha256']:
                errs.append('trace SHA-256 mismatch')
        for k in ('n', 'sub_em', 'strict', 'no_answer'):
            if s[k] != exp[k]:
                errs.append(f'{k}: recomputed {s[k]}, manifest {exp[k]}')
        name = os.path.basename(rel)[:-6]
        L = int(rel.split('/')[0].split('_')[-1])
        if summary and summary.get((name, L)) != (s['n'], s['sub_em'], s['strict'], s['no_answer']):
            errs.append(f'summary.txt mismatch: {summary.get((name, L))}')
        checked += 1
        flag = 'OK ' if not errs else 'BAD'
        print(f"  {flag} {rel:55s} n={s['n']} sub_em={s['sub_em']:6.2f} strict={s['strict']:6.2f} no_answer={s['no_answer']}")
        bad += [f'{tag}: {e}' for e in errs]

print(f'\nChecked {checked} result files.')
if bad:
    print('FAILED:')
    for b in bad:
        print('  ' + b)
    sys.exit(1)
print('All passed.')

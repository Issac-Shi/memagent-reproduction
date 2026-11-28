#!/usr/bin/env bash
# One-time setup on the GPU server for the improvement runs:
#   - installs nltk 3.8.1 (the Porter stemmer used by chunk scoring) with --no-deps, so no locked package changes;
#   - checks that the stemmer gives the same stems as on the machine where the scorer was chosen;
#   - checks that vllm, torch and transformers are unchanged.
# Usage: bash /root/autodl-tmp/scripts/improve/setup.sh
set -u
export PATH=/root/miniconda3/bin:$PATH
mkdir -p /root/autodl-tmp/tmp && export TMPDIR=/root/autodl-tmp/tmp
EXPECTED_VERSIONS="0.8.2 2.6.0+cu124 4.50.1"

versions() {
  python -c 'import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)' \
    2>/dev/null | tail -1
}

before=$(versions)
echo "vllm torch transformers before: $before"
if ! python -c 'import nltk' 2>/dev/null; then
  # The server's default pip mirror (as in the reproduction's step 1), then the Tsinghua mirror; no proxy.
  pip install --no-cache-dir --no-deps nltk==3.8.1 \
    || pip install --no-cache-dir --no-deps nltk==3.8.1 -i https://pypi.tuna.tsinghua.edu.cn/simple \
    || { echo "✗ pip install nltk failed"; exit 1; }
fi

python - <<'EOF' || { echo "✗ nltk check failed"; exit 1; }
import nltk
from nltk.stem import PorterStemmer
words = ['portrayed', 'portrays', 'government', 'served', 'directed', 'director', 'universities', 'actress',
         'entertainment', 'founded', 'nationality', 'composers']
expected = ['portray', 'portray', 'govern', 'serv', 'direct', 'director', 'univers', 'actress', 'entertain', 'found',
            'nation', 'compos']
got = [PorterStemmer().stem(w) for w in words]
print('nltk', nltk.__version__, got)
assert nltk.__version__ == '3.8.1', 'unexpected nltk version'
assert got == expected, 'stems differ from the ones used to choose the scorer'
EOF

after=$(versions)
echo "vllm torch transformers after:  $after"
if [ "$before" != "$after" ] || [ "$after" != "$EXPECTED_VERSIONS" ]; then
  echo "✗ package versions changed or unexpected (expected $EXPECTED_VERSIONS)"
  exit 1
fi
echo "✓ setup done"

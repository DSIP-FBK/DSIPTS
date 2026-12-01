#!/bin/bash
# Smoke grid of dsipts.JEPA: 9 variants x 3 seeds, all on ONE node (a single srun, so the frontend holds one
# light client only: it has 2 GiB per user). Inside the node 16 runs at a time, 2 threads each.
# From timeseries/JEPA, venv active:
#   srun -p cpu-all -c 32 --mem=64000 --time=03:00:00 bash smoke_jepa.sh /storage3/DSIP/agobbi/Projects/ExpTS/jepa_smoke2
set -u
OUT=$1
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
VARIANTS="causal_last recurrent_last nojepa_last causal_none recurrent_none nojepa_none causal_revin recurrent_revin nojepa_revin"
for v in $VARIANTS; do for s in 0 1 2; do echo "$v $s"; done; done | \
  xargs -P 16 -L 1 bash -c 'python smoke_jepa.py --out "'"$OUT"'" --variant "$0" --seed "$1" --epochs 30 --patience 5 > "'"$OUT"'/logs/$0_s$1.log" 2>&1; echo "done $0 s$1 exit $?"'
python smoke_jepa.py --out "$OUT" --aggregate
n_ok=$(ls "$OUT/results" | wc -l)
echo "results: $n_ok / 27"
[ "$n_ok" -eq 27 ]

#!/bin/bash
# Smoke grid of dsipts.JEPA on the cluster (CPU): every variant x 3 seeds, one srun each, in parallel.
# Run from timeseries/JEPA with the dsipts venv active:  bash smoke_jepa.sh /storage3/DSIP/agobbi/Projects/ExpTS/jepa_smoke2
set -u
OUT=$1
VARIANTS="causal_last recurrent_last nojepa_last causal_none recurrent_none nojepa_none causal_revin recurrent_revin nojepa_revin"
mkdir -p "$OUT/logs"
for v in $VARIANTS; do
  for s in 0 1 2; do
    srun -p cpu-all -c 4 --mem=8000 --time=02:00:00 -J "TS:jepa-smoke2" \
      python smoke_jepa.py --out "$OUT" --variant "$v" --seed "$s" --epochs 30 --patience 5 \
      > "$OUT/logs/${v}_s${s}.log" 2>&1 &
  done
done
wait
python smoke_jepa.py --out "$OUT" --aggregate
n_ok=$(ls "$OUT/results" | wc -l)
echo "results: $n_ok / 27"
[ "$n_ok" -eq 27 ]

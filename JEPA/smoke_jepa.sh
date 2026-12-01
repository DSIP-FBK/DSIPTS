#!/bin/bash
# Smoke grids of dsipts.JEPA (variants x 3 seeds), all on ONE node (a single srun, so the frontend holds one
# light client only: it has 2 GiB per user). Inside the node 16 runs at a time, 2 threads each.
# From timeseries/JEPA, venv active:
#   srun -p cpu-all -c 32 --mem=64000 --time=04:00:00 bash smoke_jepa.sh OUT_DIR GRID EPOCHS PATIENCE
# GRID 2 = normalization x rollout (jepa_smoke2: 30 epochs, patience 5)
# GRID 3 = pretraining + fine-tuning vs joint (jepa_smoke3: 60 epochs, patience 15 > the ~10 pretraining epochs)
set -u
OUT=$1
GRID=${2:-3}
EPOCHS=${3:-60}
PATIENCE=${4:-15}
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ "$GRID" = 2 ]; then
  VARIANTS="causal_last recurrent_last nojepa_last causal_none recurrent_none nojepa_none causal_revin recurrent_revin nojepa_revin"
else
  VARIANTS=""
  for r in causal recurrent; do for m in joint nojepa pre_ft pre_frozenenc pre_probe; do VARIANTS="$VARIANTS ${r}_${m}"; done; done
fi
N_EXP=$(( $(echo $VARIANTS | wc -w) * 3 ))
for v in $VARIANTS; do for s in 0 1 2; do echo "$v $s"; done; done | \
  xargs -P 16 -L 1 bash -c 'python smoke_jepa.py --out "'"$OUT"'" --variant "$0" --seed "$1" --epochs '"$EPOCHS"' --patience '"$PATIENCE"' > "'"$OUT"'/logs/$0_s$1.log" 2>&1; echo "done $0 s$1 exit $?"'
python smoke_jepa.py --out "$OUT" --aggregate
n_ok=$(ls "$OUT/results" | wc -l)
echo "results: $n_ok / $N_EXP"
[ "$n_ok" -eq "$N_EXP" ]

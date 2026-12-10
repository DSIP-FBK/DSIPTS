#!/bin/bash
# JEPA few-shot transfer on electricity (see jepa_elec_fewshot.py). ONE node, from timeseries/JEPA with the venv active:
#   srun -p cpu-all -c 48 --mem=160000 --time=48:00:00 bash jepa_elec_fewshot.sh OUT_DIR
#   SMOKE=1 srun -p cpu-all -c 12 --mem=32000 --time=2:00:00 bash jepa_elec_fewshot.sh OUT_DIR_SMOKE
# Stage 1: the 3 pool models in parallel (8 threads each). Stage 2: target runs, PAR in parallel (2 threads each).
set -u
OUT=$1
mkdir -p "$OUT/logs"
S=""; [ "${SMOKE:-0}" = 1 ] && S="--smoke"
PY="python jepa_elec_fewshot.py"

echo "== stage 1: pool $(date)"
for arm in sup ema sigreg; do
  OMP_NUM_THREADS=${POOL_THREADS:-8} MKL_NUM_THREADS=${POOL_THREADS:-8} \
    $PY pool --out "$OUT" --arm $arm --epochs 30 --patience 5 --pre-epochs 15 $S > "$OUT/logs/pool_$arm.log" 2>&1 &
done
wait
for arm in sup ema sigreg; do
  [ -f "$OUT/pool_${arm}_s0/weights.pt" ] || { echo "pool $arm FAILED, see logs/pool_$arm.log"; exit 1; }
done

echo "== stage 2: target $(date)"
if [ -n "$S" ]; then WEEKS="2"; LRS="5e-4"; SEEDS="0"; else WEEKS="2 4 12 0"; LRS="1e-4 5e-4"; SEEDS="0 1 2"; fi
{
  for w in $WEEKS; do
    echo "sup_zs $w 5e-4 0"
    for arm in scratch sup_ft ema_ft ema_frz sigreg_ft; do for lr in $LRS; do for s in $SEEDS; do
      echo "$arm $w $lr $s"
    done; done; done
  done
} | OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 xargs -P ${PAR:-20} -L 1 bash -c \
  '$0 target --out "'"$OUT"'" --arm $1 --weeks $2 --lr $3 --seed $4 '"$S"' > "'"$OUT"'/logs/$1_w$2_lr$3_s$4.log" 2>&1; echo "done $1 w$2 lr$3 s$4 exit $?"' "$PY"
$PY aggregate --out "$OUT"
n_exp=$(( $(echo $WEEKS | wc -w) * (1 + 5 * $(echo $LRS | wc -w) * $(echo $SEEDS | wc -w)) ))
n_ok=$(ls "$OUT/results" | wc -l)
echo "results: $n_ok / $n_exp  $(date)"
[ "$n_ok" -eq "$n_exp" ]

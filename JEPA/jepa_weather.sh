#!/bin/bash
# dsipts.JEPA on weather: 4 variants x 3 seeds = 12 runs, all in parallel on ONE node (single srun: the frontend holds
# one light client only). From timeseries/JEPA, venv active:
#   srun -p cpu-all -c 24 --mem=96000 --time=16:00:00 bash jepa_weather.sh OUT_DIR [EPOCHS] [PATIENCE] [PRETRAIN_EPOCHS]
set -u
OUT=$1
EPOCHS=${2:-200}
PATIENCE=${3:-30}
PRE=${4:-15}
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
VARIANTS=${VARIANTS:-"causal_nojepa causal_pre_ft recurrent_nojepa recurrent_pre_ft"}   ##run 2: VARIANTS="causal_small recurrent_small causal_lowlr recurrent_lowlr"; run 3: see jepa_weather.py, PAR=15
N_EXP=$(( $(echo $VARIANTS | wc -w) * 3 ))
for v in $VARIANTS; do for s in 0 1 2; do echo "$v $s"; done; done | \
  xargs -P ${PAR:-12} -L 1 bash -c 'python jepa_weather.py --out "'"$OUT"'" --variant "$0" --seed "$1" --epochs '"$EPOCHS"' --patience '"$PATIENCE"' --pretrain-epochs '"$PRE"' > "'"$OUT"'/logs/$0_s$1.log" 2>&1; echo "done $0 s$1 exit $?"'
python jepa_weather.py --out "$OUT" --aggregate
n_ok=$(ls "$OUT/results" | wc -l)
echo "results: $n_ok / $N_EXP"
[ "$n_ok" -eq "$N_EXP" ]

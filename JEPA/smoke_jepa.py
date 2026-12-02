"""End-to-end smoke test of dsipts.JEPA through the full TimeSeries pipeline (CLUSTER ONLY: it trains).

Global forecaster on synthetic series with a hidden state driven by a known-future covariate (the "action"):
    u_t   known future covariate (AR(1) + daily cycle), past AND future variable
    x_t = a x_{t-1} + b u_t          hidden state, per-series a, b
    y_t = x_t + daily cycle + level + noise                 target
    cov   = x + noise                                       past-only covariate
plus the calendar (hour, categorical past + future). One variant (normalization x causal / recurrent / jepa_weight=0)
and one seed per call: trains, reloads the saved model, compares test MAE with persistence (last observed value).

    python smoke_jepa.py --out DIR --variant recurrent_last --seed 0 [--epochs 30 --patience 5]
    python smoke_jepa.py --out DIR --aggregate
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from dsipts import TimeSeries, JEPA

L, H = 168, 24


def make_data(n_groups:int, T:int, seed:int=0)->pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = pd.date_range('2020-01-01', periods=T, freq='h')
    hour = time.hour.values
    out = []
    for g in range(n_groups):
        e = rng.normal(size=T)
        u = np.zeros(T)
        for t in range(1, T):
            u[t] = 0.97*u[t-1]+0.25*e[t]
        u += np.sin(2*np.pi*(hour-14)/24)
        a, b = 0.9+0.08*rng.random(), 0.5+rng.random()
        x = np.zeros(T)
        for t in range(1, T):
            x[t] = a*x[t-1]+b*u[t]
        y = x+0.3*np.sin(2*np.pi*hour/24+g)+10*rng.random()+0.1*rng.normal(size=T)
        out.append(pd.DataFrame({'time': time, 'group': f'g{g}', 'y': y, 'u': u,
                                 'cov': x+0.3*rng.normal(size=T)}))
    return pd.concat(out, ignore_index=True)


def build_ts(df:pd.DataFrame, name:str)->TimeSeries:
    ts = TimeSeries(name, global_forecaster=True)
    ts.load_signal(df, enrich_cat=['hour'], past_variables=['u', 'cov'], future_variables=['u'],
                   target_variables=['y'], group='group', check_past=True)
    return ts


def run(df, out, name, epochs, seed=0, patience=5, **model_kw):
    ts = build_ts(df, name)
    mc = dict(past_steps=L, future_steps=H, past_channels=len(ts.past_variables),
              future_channels=len(ts.future_variables),
              embs_past=[int(ts.dataset[c].nunique()) for c in ts.cat_past_var],
              embs_fut=[int(ts.dataset[c].nunique()) for c in ts.cat_fut_var],
              out_channels=len(ts.target_variables),
              ##the index maps are built from the variable NAMES, exactly as bash_examples/train.py does
              future_num_in_past=[ts.past_variables.index(v) if v in ts.past_variables else -1 for v in ts.future_variables],
              future_cat_in_past=[ts.cat_past_var.index(v) if v in ts.cat_past_var else -1 for v in ts.cat_fut_var],
              quantiles=[], loss_type='l1', optim='torch.optim.AdamW', emb_dim=16,
              patch_len=8, d_model=64, n_head=4, d_ff=128, n_layer_encoder=2, n_layer_predictor=2,
              dropout_rate=0.1, n_context_tokens=4)
    mc.update(model_kw)
    optim_config = dict(lr=1e-3, weight_decay=1e-4)
    torch.manual_seed(seed)   ##the weights are initialised here, before train_model seeds everything
    ts.set_model(JEPA(**mc, optim_config=optim_config, scheduler_config=None, verbose=False),
                 config=dict(model_configs=mc, optim_config=optim_config, scheduler_config=None))
    d = os.path.join(out, f'{name}_s{seed}')
    os.makedirs(d, exist_ok=True)
    split = dict(perc_train=0.6, perc_valid=0.2, past_steps=L, future_steps=H, shift=0, skip_step=1,
                 starting_point=None, normalize_per_group=True, scaler='StandardScaler()')
    ts.dirpath = d   ##as bash_examples/train.py: TimeSeries.load reads the checkpoints from here
    ts.train_model(dirpath=d, split_params=split, batch_size=64, num_workers=0, max_epochs=epochs,
                   patience=patience, auto_lr_find=False, seed=seed)
    ts.save(os.path.join(d, 'model'))
    res = ts.inference_on_set(batch_size=256, num_workers=0, set='test')

    ##reload from disk and check that inference is identical (names/order and EMA target restored)
    ts2 = build_ts(df, name)
    ts2.load(JEPA, os.path.join(d, 'model'), load_last=True)
    res2 = ts2.inference_on_set(batch_size=256, num_workers=0, set='test')
    reload_ok = bool(np.allclose(res['y_pred'].values, res2['y_pred'].values, atol=1e-5))

    last = df[['group', 'time', 'y']].rename(columns={'time': 'prediction_time', 'y': 'y_last'})
    res = res.merge(last, on=['group', 'prediction_time'], how='left')
    mae = float((res['y']-res['y_pred']).abs().mean())
    mae_naive = float((res['y']-res['y_last']).abs().mean())
    by_lag = res.assign(e=(res['y']-res['y_pred']).abs(), n=(res['y']-res['y_last']).abs()).groupby('lag')[['e', 'n']].mean()
    return dict(name=name, seed=seed, epochs_run=int(len(pd.read_csv(os.path.join(d, 'loss.csv')))), mae=mae, mae_naive=mae_naive, mase=mae/mae_naive, reload_ok=reload_ok,
                mase_lag1=float(by_lag['e'].iloc[0]/by_lag['n'].iloc[0]),
                mase_lagH=float(by_lag['e'].iloc[-1]/by_lag['n'].iloc[-1]), n_rows=len(res))


##variant name -> model kwargs. Grid 1 (jepa_smoke2): normalization x {causal, recurrent, no JEPA}.
##Grid 2 (jepa_smoke3, normalization='last'): joint training vs pretraining (latent loss only) + fine-tuning on y
##as in the JEPA papers, with full fine-tune / frozen encoder / probe (frozen encoder and predictor)
##NB the pretraining variants (pre_*) need commit 43e6c132: two-phase training was removed from JEPA.py on 2026-12-02
PRETRAIN_STEPS = 3000   ##~10 epochs with the default data (12 series x 3000 steps, batch 64)
VARIANTS = {}
for _norm in ['last', 'none', 'revin']:
    VARIANTS[f'causal_{_norm}'] = dict(rollout='causal', jepa_weight=1.0, normalization=_norm)
    VARIANTS[f'recurrent_{_norm}'] = dict(rollout='recurrent', jepa_weight=1.0, normalization=_norm)
    VARIANTS[f'nojepa_{_norm}'] = dict(rollout='causal', jepa_weight=0.0, normalization=_norm)
for _r in ['causal', 'recurrent']:
    VARIANTS[f'{_r}_joint'] = dict(rollout=_r, jepa_weight=1.0, normalization='last')
    VARIANTS[f'{_r}_nojepa'] = dict(rollout=_r, jepa_weight=0.0, normalization='last')
    VARIANTS[f'{_r}_pre_ft'] = dict(rollout=_r, jepa_weight=0.0, normalization='last',
                                    pretrain_steps=PRETRAIN_STEPS, finetune_freeze='none')
    VARIANTS[f'{_r}_pre_frozenenc'] = dict(rollout=_r, jepa_weight=0.0, normalization='last',
                                           pretrain_steps=PRETRAIN_STEPS, finetune_freeze='encoder')
    VARIANTS[f'{_r}_pre_probe'] = dict(rollout=_r, jepa_weight=0.0, normalization='last',
                                       pretrain_steps=PRETRAIN_STEPS, finetune_freeze='encoder_predictor')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--variant', default=None, help=f'one of {list(VARIANTS)}; omit with --aggregate')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--groups', type=int, default=12)
    ap.add_argument('--length', type=int, default=3000)
    ap.add_argument('--aggregate', action='store_true', help='collect results/*.json into one table')
    args = ap.parse_args()
    rdir = os.path.join(args.out, 'results')
    os.makedirs(rdir, exist_ok=True)
    if args.aggregate:
        rows = []
        for fn in sorted(os.listdir(rdir)):
            with open(os.path.join(rdir, fn)) as f:
                rows.append(json.load(f))
        tab = pd.DataFrame(rows)
        tab.to_csv(os.path.join(args.out, 'smoke_jepa_all.csv'), index=False)
        agg = tab.groupby('name')[['mase', 'mase_lag1', 'mase_lagH', 'epochs_run']].agg(['mean', 'std']).round(4)
        print(agg.sort_values(('mase', 'mean')).to_string())
        print('reload_ok everywhere:', bool(tab['reload_ok'].all()), '| runs:', len(tab))
    else:
        df = make_data(args.groups, args.length)   ##same data for every variant / seed (data seed fixed)
        res = run(df, args.out, args.variant, args.epochs, seed=args.seed, patience=args.patience,
                  **VARIANTS[args.variant])
        print(res)
        with open(os.path.join(rdir, f'{args.variant}_s{args.seed}.json'), 'w') as f:
            json.dump(res, f, indent=1)

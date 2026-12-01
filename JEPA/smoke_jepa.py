"""End-to-end smoke test of dsipts.JEPA through the full TimeSeries pipeline (CLUSTER ONLY: it trains).

Global forecaster on synthetic series with a hidden state driven by a known-future covariate (the "action"):
    u_t   known future covariate (AR(1) + daily cycle), past AND future variable
    x_t = a x_{t-1} + b u_t          hidden state, per-series a, b
    y_t = x_t + daily cycle + level + noise                 target
    cov   = x + noise                                       past-only covariate
plus the calendar (hour, categorical past + future). Runs JEPA causal, JEPA recurrent and the ablation
jepa_weight=0, reloads the saved model, and compares test MAE with persistence (last observed value).

    python smoke_jepa.py --out /path/to/tmp_dir [--epochs 5] [--groups 12] [--length 3000]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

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


def run(df, out, name, epochs, **model_kw):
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
    ts.set_model(JEPA(**mc, optim_config=optim_config, scheduler_config=None, verbose=False),
                 config=dict(model_configs=mc, optim_config=optim_config, scheduler_config=None))
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    split = dict(perc_train=0.6, perc_valid=0.2, past_steps=L, future_steps=H, shift=0, skip_step=1,
                 starting_point=None, normalize_per_group=True, scaler='StandardScaler()')
    ts.dirpath = d   ##as bash_examples/train.py: TimeSeries.load reads the checkpoints from here
    ts.train_model(dirpath=d, split_params=split, batch_size=64, num_workers=0, max_epochs=epochs,
                   patience=epochs, auto_lr_find=False, seed=0)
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
    return dict(name=name, mae=mae, mae_naive=mae_naive, mase=mae/mae_naive, reload_ok=reload_ok,
                mase_lag1=float(by_lag['e'].iloc[0]/by_lag['n'].iloc[0]),
                mase_lagH=float(by_lag['e'].iloc[-1]/by_lag['n'].iloc[-1]), n_rows=len(res))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--groups', type=int, default=12)
    ap.add_argument('--length', type=int, default=3000)
    args = ap.parse_args()
    df = make_data(args.groups, args.length)
    results = [run(df, args.out, 'jepa_causal', args.epochs, rollout='causal', jepa_weight=1.0),
               run(df, args.out, 'jepa_recurrent', args.epochs, rollout='recurrent', jepa_weight=1.0),
               run(df, args.out, 'no_jepa', args.epochs, rollout='causal', jepa_weight=0.0),
               run(df, args.out, 'jepa_recurrent_revin', args.epochs, rollout='recurrent', jepa_weight=1.0,
                   normalization='revin')]
    tab = pd.DataFrame(results)
    print(tab.to_string(index=False))
    tab.to_csv(os.path.join(args.out, 'smoke_jepa_results.csv'), index=False)
    with open(os.path.join(args.out, 'smoke_jepa_results.json'), 'w') as f:
        json.dump(results, f, indent=1)

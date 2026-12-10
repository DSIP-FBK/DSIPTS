"""Does JEPA pretraining help on NEW series with LITTLE data? Electricity, multi-series (CLUSTER ONLY: it trains).

Design (2026-12-10). 321 hourly clients (2016-07 .. 2019-07); the 7 with > 5 % zeros are dropped. A fixed random 20
are TARGET clients (never seen in pretraining), the others are the POOL. Paper time split 0.7 / 0.1 / 0.2 for everyone:
  pool   : train = the paper training period, validation = first 4 weeks of the paper validation period
  target : train = the last K weeks of the paper training period (K = 2, 4, 12, or 0 = the whole period),
           validation = first 2 weeks of the paper validation period (early stopping only, same for every arm and K),
           test = the paper test period (origins every 6 h)
Model: dsipts JEPA, causal, d 64, patch 12, past 168, future 48, hour + day of week as known future categoricals,
global forecaster (no client embedding), each client scaled with its own training statistics.

Stage 1, pool (one seed): sup = supervised on y (best validation ckpt); ema / sigreg = pure latent pretraining
(pretrain_steps never reached, fixed epochs, LAST ckpt) with the EMA target or LeJEPA SIGReg.
Stage 2, target, arm x K x lr x seed:
  scratch    random init, trained on the K weeks only            (the baseline to beat)
  sup_zs     pool sup applied as is                              (zero-shot, no training)
  sup_ft     pool sup, fine-tuned on the K weeks                 (supervised transfer: THE control for JEPA)
  ema_ft     pool ema, fine-tuned (everything trainable)
  ema_frz    pool ema, encoder frozen, predictor + decoder trained
  sigreg_ft  pool sigreg, fine-tuned
Every trained arm is evaluated with its BEST validation checkpoint (dsipts' train_model leaves the LAST one in ts.model).
Metrics per client on test: MAE, MAE of naive (last observed), seasonal naive 24 h and 168 h; MASE = MAE / naive MAE,
averaged over clients, also per lag band 1-16 / 17-32 / 33-48.

    python jepa_elec_fewshot.py pool   --out DIR --arm sup|ema|sigreg [--seed 0]
    python jepa_elec_fewshot.py target --out DIR --arm ARM --weeks K --lr LR [--seed 0]
    python jepa_elec_fewshot.py aggregate --out DIR
    python jepa_elec_fewshot.py ... --smoke     (tiny: 6 pool clients, 1 epoch, few steps; to test the pipeline)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from dsipts import TimeSeries, JEPA

L, H, PATCH = 168, 48, 12
N_TARGET, ZERO_MAX = 20, 0.05
BANDS = [(1, 16), (17, 32), (33, 48)]
POOL_ARMS = {
    'sup': dict(jepa_weight=0.0),
    'ema': dict(jepa_weight=0.0, pretrain_steps=10**9, latent_target='ema'),
    'sigreg': dict(jepa_weight=0.0, pretrain_steps=10**9, latent_target='sigreg', sigreg_weight=0.1),
}
TARGET_ARMS = {   # arm -> (pool model to start from or None, extra model kwargs, train?)
    'scratch': (None, {}, True),
    'sup_zs': ('sup', {}, False),
    'sup_ft': ('sup', {}, True),
    'ema_ft': ('ema', {}, True),
    'ema_frz': ('ema', dict(finetune_freeze='encoder'), True),
    'sigreg_ft': ('sigreg', {}, True),
}


def load(path:str, smoke:bool=False):
    wide = pd.read_csv(os.path.join(path, 'all_six_datasets/electricity/electricity.csv'))
    wide['time'] = pd.to_datetime(wide.pop('date'))
    clients = [c for c in wide.columns if c!='time' and (wide[c]==0).mean()<=ZERO_MAX]
    rng = np.random.default_rng(0)
    target = sorted(rng.choice(clients, N_TARGET, replace=False).tolist())
    pool = [c for c in clients if c not in target]
    if smoke:
        pool, target = pool[:6], target[:3]
    n = len(wide)
    t = wide['time']
    cut = dict(start=t.iloc[0], train_end=t.iloc[int(0.7*n)-1], val_start=t.iloc[int(0.7*n)],
               test_start=t.iloc[int(0.8*n)], end=t.iloc[-1])
    long = wide.melt(id_vars='time', value_vars=pool+target, var_name='client', value_name='y')
    return long, pool, target, cut


def build_ts(long:pd.DataFrame, clients:list)->TimeSeries:
    ts = TimeSeries('electricity', global_forecaster=True)
    ts.load_signal(long[long.client.isin(clients)].reset_index(drop=True), enrich_cat=['hour', 'dow'],
                   past_variables=[], future_variables=[], target_variables=['y'], group='client', check_past=True)
    return ts


def model_config(ts:TimeSeries, **kw)->tuple:
    mc = dict(past_steps=L, future_steps=H, past_channels=len(ts.past_variables),
              future_channels=len(ts.future_variables),
              embs_past=[int(ts.dataset[c].nunique()) for c in ts.cat_past_var],
              embs_fut=[int(ts.dataset[c].nunique()) for c in ts.cat_fut_var],
              out_channels=len(ts.target_variables),
              future_num_in_past=[ts.past_variables.index(v) if v in ts.past_variables else -1 for v in ts.future_variables],
              future_cat_in_past=[ts.cat_past_var.index(v) if v in ts.cat_past_var else -1 for v in ts.cat_fut_var],
              quantiles=[], loss_type='l1', optim='torch.optim.AdamW', emb_dim=16,
              patch_len=PATCH, d_model=64, n_head=4, d_ff=128, n_layer_encoder=2, n_layer_predictor=2,
              dropout_rate=0.1, n_context_tokens=4, normalization='last', rollout='causal')
    mc.update(kw)
    optim_config = dict(lr=mc.pop('lr', 5e-4), weight_decay=mc.pop('wd', 1e-4))
    return mc, optim_config


def split(cut:dict, train_start, val_weeks:int, skip:int, lazy:bool)->dict:
    td = pd.Timedelta
    return dict(perc_train=None, perc_valid=None, range_train=[train_start, cut['train_end']],
                range_validation=[cut['val_start'], cut['val_start']+td(weeks=val_weeks)-td(hours=1)],
                range_test=[cut['test_start'], cut['end']], past_steps=L, future_steps=H, shift=0,
                skip_step=skip, starting_point=None, scaler='StandardScaler()', normalize_per_group=True, lazy=lazy)


def state_dict(ckpt:str)->dict:
    return torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']


def load_weights(model:JEPA, sd:dict):
    """pool weights -> target model. Only the EMA target encoder / mask predictor (training-time modules) may differ."""
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad = [k for k in miss+unexp if not k.startswith(('target_encoder.', 'mask_predictor.'))]
    assert not bad, f'weights do not match: {bad[:10]}'
    if 'jepa_step' in dict(model.named_buffers()):
        model.jepa_step.zero_()


def train(ts, mc, optim_config, d, sp, batch, epochs, patience, seed, init=None):
    torch.manual_seed(seed)
    model = JEPA(**mc, optim_config=optim_config, scheduler_config=None, verbose=False)
    if init is not None:
        load_weights(model, init)
    ts.set_model(model, config=dict(model_configs=mc, optim_config=optim_config, scheduler_config=None))
    os.makedirs(d, exist_ok=True)
    ts.dirpath = d
    ts.train_model(dirpath=d, split_params=sp, batch_size=batch, num_workers=0, max_epochs=epochs,
                   patience=patience, auto_lr_find=False, seed=seed)
    los = pd.read_csv(os.path.join(d, 'loss.csv'))
    col = 'val_select' if 'val_select' in los and los['val_select'].notna().any() else 'val_loss'
    return los, col


def run_pool(a):
    long, pool, target, cut = load(a.data, a.smoke)
    ts = build_ts(long, pool)
    mc, oc = model_config(ts, **POOL_ARMS[a.arm])
    d = os.path.join(a.out, f'pool_{a.arm}_s{a.seed}')
    pre = a.arm!='sup'
    epochs = 1 if a.smoke else (a.pre_epochs if pre else a.epochs)
    sp = split(cut, cut['start'], 4, a.skip, lazy=True)
    los, col = train(ts, mc, oc, d, sp, a.batch, epochs, epochs+100 if pre else a.patience, a.seed)
    ##sup: best validation ckpt; latent pretraining: the y validation loss is flat (decoder untrained) -> last epoch
    ck = os.path.join(d, 'last.ckpt' if pre else 'checkpoint.ckpt')
    torch.save(state_dict(ck), os.path.join(d, 'weights.pt'))
    info = dict(arm=a.arm, seed=a.seed, n_pool=len(pool), epochs_run=len(los), ckpt=os.path.basename(ck),
                best_epoch=int(los[col].idxmin()) if not pre else None,
                train_jepa_last=float(los['train_jepa'].dropna().iloc[-1]) if 'train_jepa' in los and los['train_jepa'].notna().any() else None)
    with open(os.path.join(d, 'pool.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(info)


def metrics(res:pd.DataFrame, long:pd.DataFrame)->dict:
    ##the target column is renamed y / y_pred by dsipts (target 'y'); add the naive forecasts from the raw series
    raw = long.set_index(['client', 'time'])['y']
    res = res.copy()
    res['time'] = pd.to_datetime(res['time'])
    res['prediction_time'] = pd.to_datetime(res['prediction_time'])
    res['lag'] = res['lag'].astype(int)
    def look(t):
        return raw.reindex(pd.MultiIndex.from_arrays([res['client'], t])).values
    res['naive'] = look(res['prediction_time'])
    for s in (24, 168):
        k = np.ceil(res['lag']/s).astype(int)*s
        res[f'sn{s}'] = look(res['time']-pd.to_timedelta(k, unit='h'))
    assert not res[['naive', 'sn24', 'sn168']].isna().any().any(), 'missing naive values'
    out = {}
    for name, sel in [('all', res['lag']>0)]+[(f'{lo}_{hi}', res['lag'].between(lo, hi)) for lo, hi in BANDS]:
        r = res[sel]
        g = r.assign(e=(r.y-r.y_pred).abs(), n=(r.y-r.naive).abs(), s24=(r.y-r.sn24).abs(),
                     s168=(r.y-r.sn168).abs()).groupby('client')[['e', 'n', 's24', 's168']].mean()
        out[name] = dict(mase=float((g.e/g.n).mean()), mase_sn24=float((g.s24/g.n).mean()),
                         mase_sn168=float((g.s168/g.n).mean()), rel_sn24=float((g.e/g.s24).mean()),
                         mae_norm=float((g.e/g.n.mean()).mean()))
        if name=='all':
            out['per_client'] = {str(c): float(v) for c, v in (g.e/g.n).items()}
    return out


def run_target(a):
    long, pool, target, cut = load(a.data, a.smoke)
    src, extra, trained = TARGET_ARMS[a.arm]
    ts = build_ts(long, target)
    mc, oc = model_config(ts, **extra, lr=a.lr)
    start = cut['start'] if a.weeks==0 else cut['train_end']-pd.Timedelta(weeks=a.weeks)+pd.Timedelta(hours=1)
    sp = split(cut, start, 2, 1, lazy=a.weeks==0)
    name = f'{a.arm}_w{a.weeks}_lr{a.lr:g}_s{a.seed}'
    d = os.path.join(a.out, 'target', name)
    init = None
    if src is not None:
        init = torch.load(os.path.join(a.out, f'pool_{src}_s{a.pool_seed}', 'weights.pt'), map_location='cpu')
    info = dict(arm=a.arm, weeks=a.weeks, lr=a.lr, seed=a.seed, pool_seed=a.pool_seed, n_target=len(target))
    if trained:
        batch = 256 if a.weeks==0 else 64
        epochs = 1 if a.smoke else a.epochs
        los, col = train(ts, mc, oc, d, sp, batch, epochs, a.patience, a.seed, init)
        ts.model.load_state_dict(state_dict(os.path.join(d, 'checkpoint.ckpt')))   ##best, not last
        info.update(epochs_run=len(los), best_epoch=int(los[col].idxmin()), val_best=float(los[col].min()))
    else:
        os.makedirs(d, exist_ok=True)
        torch.manual_seed(a.seed)
        model = JEPA(**mc, optim_config=oc, scheduler_config=None, verbose=False)
        load_weights(model, init)
        ts.set_model(model, config=dict(model_configs=mc, optim_config=oc, scheduler_config=None))
        ts.modifier = None
        ts.split_params = sp
        ts.split_for_train(**sp)                         ##fits the per-client scalers on the K weeks
        val = ts.inference_on_set(batch_size=512, num_workers=0, set='validation', split_params=sp)
        info.update(epochs_run=0, best_epoch=None, val_best=float((val.y-val.y_pred).abs().mean()))
    ts.is_trained = True                                 ##keep the scalers fitted on the K weeks
    sp_test = dict(sp, skip_step=6 if not a.smoke else 24, lazy=False)
    res = ts.inference_on_set(batch_size=512, num_workers=0, set='test', split_params=sp_test)
    info.update(metrics(res, long))
    with open(os.path.join(a.out, 'results', f'{name}.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print({k: v for k, v in info.items() if k!='per_client'})


def run_aggregate(a):
    rdir = os.path.join(a.out, 'results')
    rows = []
    for fn in sorted(os.listdir(rdir)):
        with open(os.path.join(rdir, fn)) as f:
            r = json.load(f)
        row = {k: r[k] for k in ['arm', 'weeks', 'lr', 'seed', 'epochs_run', 'best_epoch', 'val_best']}
        for b in ['all']+[f'{lo}_{hi}' for lo, hi in BANDS]:
            row.update({f'{k}_{b}': v for k, v in r[b].items()})
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, 'elec_fewshot_all.csv'), index=False)
    ##lr chosen per (arm, weeks) on the mean validation loss over seeds: validation-only selection
    v = tab.groupby(['arm', 'weeks', 'lr'])['val_best'].mean().reset_index()
    best = v.loc[v.groupby(['arm', 'weeks'])['val_best'].idxmin(), ['arm', 'weeks', 'lr']]
    sel = tab.merge(best, on=['arm', 'weeks', 'lr'])
    sel.to_csv(os.path.join(a.out, 'elec_fewshot_selected.csv'), index=False)
    print(sel.groupby(['weeks', 'arm'])[['mase_all', 'mase_1_16', 'mase_33_48', 'mase_sn24_all', 'mase_sn168_all', 'epochs_run']]
          .agg(['mean', 'std']).round(4).to_string())
    print('runs:', len(tab))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pool', 'target', 'aggregate'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/storage3/DSIP/agobbi/Projects/ExpTS/data')
    ap.add_argument('--arm', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pool-seed', type=int, default=0)
    ap.add_argument('--weeks', type=int, default=4, help='target training weeks; 0 = whole training period')
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--epochs', type=int, default=200, help='max epochs of supervised training (pool sup / target)')
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--pre-epochs', type=int, default=15, help='epochs of latent pretraining on the pool')
    ap.add_argument('--skip', type=int, default=6, help='pool window stride (hours)')
    ap.add_argument('--batch', type=int, default=256, help='pool batch size')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'results'), exist_ok=True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    if a.stage=='pool':
        assert a.arm in POOL_ARMS, f'--arm one of {list(POOL_ARMS)}'
        run_pool(a)
    elif a.stage=='target':
        assert a.arm in TARGET_ARMS, f'--arm one of {list(TARGET_ARMS)}'
        run_target(a)
    else:
        run_aggregate(a)

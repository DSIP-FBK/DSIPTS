"""dsipts.JEPA on the real weather dataset (CLUSTER ONLY: it trains).

Same data protocol as the persistence paper (bash_examples/config_paper_persistence_weather): target OT (CO2 ppm,
renamed y), the 20 meteo variables as past-only covariates, split 0.7 / 0.1 / 0.2, past 144 (1 day of 10-min steps),
future 60, StandardScaler, l1 loss. The hour of day is added as a known categorical (past AND future), so the JEPA
predictor has an "action" to condition on. One variant and one seed per call; saves the validation and test
predictions (csv.gz, columns lag,time,y,y_pred,prediction_time) so that error per lag, plots and the post-hoc shrink
are computed locally, plus a json summary.

    python jepa_weather.py --out DIR --variant recurrent_pre_ft --seed 0 [--epochs 200 --patience 30]
    python jepa_weather.py --out DIR --aggregate
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from dsipts import TimeSeries, JEPA, read_public_dataset

L, H, BATCH = 144, 60, 64
PERC_TRAIN, PERC_VALID = 0.7, 0.1


def load(path:str)->tuple:
    data, columns = read_public_dataset(path, 'weather')
    return data, sorted(columns)   ##read_public_dataset returns a set: fix the channel order


def build_ts(data:pd.DataFrame, columns:list)->TimeSeries:
    ts = TimeSeries('weather', global_forecaster=False)
    ts.load_signal(data, enrich_cat=['hour'], past_variables=columns, future_variables=[],
                   target_variables=['y'], check_past=True)
    return ts


def run(data, columns, out, name, epochs, seed, patience, pretrain_epochs, **model_kw):
    ts = build_ts(data, columns)
    if model_kw.pop('pretrain', False):
        ##pretraining length in optimizer steps ~ pretrain_epochs epochs of the training set
        model_kw['pretrain_steps'] = int(pretrain_epochs*(PERC_TRAIN*len(data)-L-H)/BATCH)
    mc = dict(past_steps=L, future_steps=H, past_channels=len(ts.past_variables),
              future_channels=len(ts.future_variables),
              embs_past=[int(ts.dataset[c].nunique()) for c in ts.cat_past_var],
              embs_fut=[int(ts.dataset[c].nunique()) for c in ts.cat_fut_var],
              out_channels=len(ts.target_variables),
              future_num_in_past=[ts.past_variables.index(v) if v in ts.past_variables else -1 for v in ts.future_variables],
              future_cat_in_past=[ts.cat_past_var.index(v) if v in ts.cat_past_var else -1 for v in ts.cat_fut_var],
              quantiles=[], loss_type='l1', optim='torch.optim.AdamW', emb_dim=16,
              patch_len=12, d_model=64, n_head=4, d_ff=128, n_layer_encoder=2, n_layer_predictor=2,
              dropout_rate=0.1, n_context_tokens=4, normalization='last')
    mc.update(model_kw)
    optim_config = dict(lr=mc.pop('lr', 5e-4), weight_decay=mc.pop('wd', 1e-4))   ##as the paper's weather config unless the variant sets them
    torch.manual_seed(seed)
    ts.set_model(JEPA(**mc, optim_config=optim_config, scheduler_config=None, verbose=False),
                 config=dict(model_configs=mc, optim_config=optim_config, scheduler_config=None))
    d = os.path.join(out, f'{name}_s{seed}')
    os.makedirs(d, exist_ok=True)
    split = dict(perc_train=PERC_TRAIN, perc_valid=PERC_VALID, past_steps=L, future_steps=H, shift=0, skip_step=1,
                 starting_point=None, scaler='StandardScaler()')
    ts.dirpath = d
    ts.train_model(dirpath=d, split_params=split, batch_size=BATCH, num_workers=0, max_epochs=epochs,
                   patience=patience, auto_lr_find=False, seed=seed)
    ts.save(os.path.join(d, 'model'))

    last = data[['time', 'y']].rename(columns={'time': 'prediction_time', 'y': 'y_last'})
    out_res = {}
    for s in ['validation', 'test']:
        res = ts.inference_on_set(batch_size=256, num_workers=0, set=s)
        res[['lag', 'time', 'y', 'y_pred', 'prediction_time']].to_csv(os.path.join(d, f'pred_{s}.csv.gz'), index=False)
        out_res[s] = res.merge(last, on='prediction_time', how='left')

    ts2 = build_ts(data, columns)
    ts2.load(JEPA, os.path.join(d, 'model'), load_last=True)
    res2 = ts2.inference_on_set(batch_size=256, num_workers=0, set='test')
    reload_ok = bool(np.allclose(out_res['test']['y_pred'].values, res2['y_pred'].values, atol=1e-5))

    res = out_res['test']
    e, n = (res['y']-res['y_pred']).abs(), (res['y']-res['y_last']).abs()
    by_lag = pd.DataFrame({'lag': res['lag'], 'e': e, 'n': n}).groupby('lag').mean()
    mase_lag = by_lag['e']/by_lag['n']
    return dict(name=name, seed=seed, epochs_run=int(len(pd.read_csv(os.path.join(d, 'loss.csv')))),
                pretrain_steps=int(mc.get('pretrain_steps', 0)), mae=float(e.mean()), mae_naive=float(n.mean()),
                mase=float(e.mean()/n.mean()), reload_ok=reload_ok,
                mase_1_20=float(by_lag['e'].iloc[:20].mean()/by_lag['n'].iloc[:20].mean()),
                mase_21_40=float(by_lag['e'].iloc[20:40].mean()/by_lag['n'].iloc[20:40].mean()),
                mase_41_60=float(by_lag['e'].iloc[40:].mean()/by_lag['n'].iloc[40:].mean()),
                mase_by_lag=[float(x) for x in mase_lag.values], n_rows=len(res))


##run 1 (jepa-weather): the four best variants of jepa_smoke3. Run 2 (jepa-weather2): the no-pretraining model
##overfits after 1-6 epochs -> smaller network + more dropout, or lower learning rate
##NB the pre_ft variants need commit 43e6c132: two-phase training was removed from JEPA.py on 2026-12-02 (never helped)
VARIANTS = {}
for _r in ['causal', 'recurrent']:
    VARIANTS[f'{_r}_nojepa'] = dict(rollout=_r, jepa_weight=0.0)
    VARIANTS[f'{_r}_pre_ft'] = dict(rollout=_r, jepa_weight=0.0, pretrain=True, finetune_freeze='none')
    VARIANTS[f'{_r}_small'] = dict(rollout=_r, jepa_weight=0.0, d_model=32, d_ff=64, dropout_rate=0.3)
    VARIANTS[f'{_r}_lowlr'] = dict(rollout=_r, jepa_weight=0.0, lr=1e-4)
##run 3 (jepa-weather3): around the best one (causal, lr 1e-4)
_base = dict(rollout='causal', jepa_weight=0.0, lr=1e-4)
VARIANTS['causal_lowlr_wd'] = dict(_base, wd=1e-2)
VARIANTS['causal_lowlr_big'] = dict(_base, d_model=128, d_ff=256)
VARIANTS['causal_lowlr_drop'] = dict(_base, dropout_rate=0.3)
VARIANTS['causal_lowlr_p6'] = dict(_base, patch_len=6)
VARIANTS['causal_vlowlr'] = dict(_base, lr=3e-5)
##run 4 (jepa-weather4, 2026-12-03): weight EMA (train_model weight_ema 0.999 / 0.9998) and JEPA linear_skip. EMA neutral
##(0.834 vs 0.835), skip much worse (1.137): both removed from dsipts. To reproduce, check out commit 44364ab8.
##run 5 (jepa-weather5): LeJEPA SIGReg instead of the EMA target (latent_target='sigreg'), as an auxiliary loss
##trained jointly with y and as pretraining, each next to its EMA control; Phys-JEPA style physical anchor (the first
##d_model/4 latent dims decode the observations of their patch linearly) at two weights
VARIANTS['causal_lowlr_ema_joint'] = dict(_base, jepa_weight=0.1)
VARIANTS['causal_lowlr_sigreg_joint'] = dict(_base, jepa_weight=0.1, latent_target='sigreg', sigreg_weight=0.05)
VARIANTS['causal_lowlr_pre_ft'] = dict(_base, pretrain=True, finetune_freeze='none')
VARIANTS['causal_lowlr_sigreg_pre_ft'] = dict(_base, pretrain=True, finetune_freeze='none', latent_target='sigreg', sigreg_weight=0.05)
VARIANTS['causal_lowlr_anchor'] = dict(_base, anchor_weight=0.1)
VARIANTS['causal_lowlr_anchor1'] = dict(_base, anchor_weight=1.0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/storage3/DSIP/agobbi/Projects/ExpTS/data')
    ap.add_argument('--variant', default=None, help=f'one of {list(VARIANTS)}; omit with --aggregate')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--pretrain-epochs', type=float, default=15)
    ap.add_argument('--aggregate', action='store_true')
    args = ap.parse_args()
    rdir = os.path.join(args.out, 'results')
    os.makedirs(rdir, exist_ok=True)
    if args.aggregate:
        rows = []
        for fn in sorted(os.listdir(rdir)):
            with open(os.path.join(rdir, fn)) as f:
                rows.append(json.load(f))
        tab = pd.DataFrame(rows)
        tab.drop(columns='mase_by_lag').to_csv(os.path.join(args.out, 'jepa_weather_all.csv'), index=False)
        cols = ['mase', 'mase_1_20', 'mase_21_40', 'mase_41_60', 'epochs_run']
        print(tab.groupby('name')[cols].agg(['mean', 'std']).round(4).sort_values(('mase', 'mean')).to_string())
        print('reload_ok everywhere:', bool(tab['reload_ok'].all()), '| runs:', len(tab))
    else:
        assert args.patience > args.pretrain_epochs, 'patience must exceed the pretraining epochs'
        data, columns = load(args.data)
        res = run(data, columns, args.out, args.variant, args.epochs, args.seed, args.patience,
                  args.pretrain_epochs, **VARIANTS[args.variant])
        print({k: v for k, v in res.items() if k != 'mase_by_lag'})
        with open(os.path.join(rdir, f'{args.variant}_s{args.seed}.json'), 'w') as f:
            json.dump(res, f, indent=1)

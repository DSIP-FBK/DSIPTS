"""Collapse during JEPA PRETRAINING on weather (CLUSTER ONLY: it trains).

Pure pretraining (pretrain_steps larger than the run, so the y loss never enters) with the configs of the run-5
pre_ft variants, for --epochs epochs. Forward hooks record, on every validation pass (the Lightning sanity check
= random init, tagged epoch -1, then the end of each epoch), the states of
  s      online encoder on the past patches
  z      predicted future states (decoder input)
  tgt    target states of the whole window: EMA target encoder ('ema') or online encoder ('sigreg')
and jepa_rank.stats gives effective rank, participation ratio, dead dims, |corr| off-diagonal per epoch.

    python jepa_pretrain_rank.py --out DIR --variant causal_lowlr_pre_ft --seed 0 [--epochs 15]
    python jepa_pretrain_rank.py --out DIR --aggregate
"""
import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from dsipts import JEPA
from jepa_rank import stats
from jepa_weather import BATCH, H, L, PERC_TRAIN, PERC_VALID, VARIANTS, build_ts, load


def main(args):
    data, columns = load(args.data)
    ts = build_ts(data, columns)
    kw = dict(VARIANTS[args.variant])
    assert kw.pop('pretrain', False), 'only the pretraining variants'
    kw.pop('finetune_freeze', None)
    kw['pretrain_steps'] = 10**9          # never leave the pretraining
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
    mc.update(kw)
    optim_config = dict(lr=mc.pop('lr', 5e-4), weight_decay=mc.pop('wd', 1e-4))
    torch.manual_seed(args.seed)
    model = JEPA(**mc, optim_config=optim_config, scheduler_config=None, verbose=False)

    rec = defaultdict(list)          # (epoch, kind) -> list of (rows x d) arrays
    n_p = model.n_p
    def ep():
        return -1 if model.trainer.sanity_checking else int(model.current_epoch)
    def on_enc(mod, inp, out):
        if model.training:
            return
        rec[(ep(), 's' if out.shape[1]==n_p else 'tgt')].append(out.detach().reshape(-1, out.shape[-1]).cpu().numpy())
    def on_tgt(mod, inp, out):
        if not model.training:
            rec[(ep(), 'tgt')].append(out.detach().reshape(-1, out.shape[-1]).cpu().numpy())
    def on_dec(mod, inp):
        if not model.training:
            rec[(ep(), 'z')].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu().numpy())
    model.encoder.register_forward_hook(on_enc)
    if getattr(model, 'target_encoder', None) is not None and model.latent_target=='ema':
        model.target_encoder.register_forward_hook(on_tgt)
    model.decoder.register_forward_pre_hook(on_dec)

    ts.set_model(model, config=dict(model_configs=mc, optim_config=optim_config, scheduler_config=None))
    d = os.path.join(args.out, f'{args.variant}_s{args.seed}')
    os.makedirs(d, exist_ok=True)
    split = dict(perc_train=PERC_TRAIN, perc_valid=PERC_VALID, past_steps=L, future_steps=H, shift=0, skip_step=1,
                 starting_point=None, scaler='StandardScaler()')
    ts.dirpath = d
    ts.train_model(dirpath=d, split_params=split, batch_size=BATCH, num_workers=0, max_epochs=args.epochs,
                   patience=args.epochs+100, auto_lr_find=False, seed=args.seed)

    rng = np.random.default_rng(0)
    rows = []
    for (e, k) in sorted(rec):
        a = np.concatenate(rec[(e, k)])
        if k=='tgt' and model.latent_target=='ema':
            a = (a-a.mean(1, keepdims=True))/np.sqrt(a.var(1, keepdims=True)+1e-5)   # as F.layer_norm in the loss
        if len(a)>args.max_rows:
            a = a[rng.choice(len(a), args.max_rows, replace=False)]
        st = stats(a, 'x')
        rows.append(dict(name=args.variant, seed=args.seed, epoch=e, kind=k, **{c[2:]: v for c, v in st.items()}))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(d, 'rank_by_epoch.csv'), index=False)
    print(tab.pivot_table(index='epoch', columns='kind', values='erank').round(2).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/storage3/DSIP/agobbi/Projects/ExpTS/data')
    ap.add_argument('--variant', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--max-rows', type=int, default=60000)
    ap.add_argument('--aggregate', action='store_true')
    args = ap.parse_args()
    if args.aggregate:
        tab = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(args.out, '*_s[0-9]', 'rank_by_epoch.csv')))])
        tab.to_csv(os.path.join(args.out, 'pretrain_rank_all.csv'), index=False)
        print(tab.groupby(['name', 'kind', 'epoch'])[['erank', 'pr', 'k99', 'dead', 'std_min', 'corr_off']].mean()
              .round(2).to_string())
    else:
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
        main(args)

"""Collapse diagnostic for the trained JEPA weather models (CLUSTER: reads the checkpoints).

For every run dir (<root>/<variant>_s<seed>, with model.pkl + checkpoints) reload the model as jepa_weather.py does,
run inference on the validation set and capture with forward hooks
  s     = encoder states of the past patches      (input of the predictor)
  z_hat = predicted states of the future patches  (input of the decoder)
On each (N x d) matrix compute:
  erank   effective rank, exp(entropy of the normalised covariance eigenvalues) (Roy & Vetterli 2007), in [1, d]
  pr      participation ratio (sum l)^2 / sum l^2, in [1, d]
  k90/k99 principal components for 90 / 99 % of the variance
  std_mean / std_min / dead  per-dim std (mean, min) and number of dims with std < 0.01 (complete collapse)
  corr_off  mean |corr| off the diagonal (what VICReg's covariance term pushes to 0)
Also per patch position (pooled over samples) for z_hat: erank at the first / last future patch.

    python jepa_rank.py --out OUT.csv ROOT1 [ROOT2 ...]
"""
import argparse
import glob
import os
import traceback

import numpy as np
import pandas as pd
import torch

from dsipts import JEPA
from jepa_weather import build_ts, load


def stats(x:np.ndarray, prefix:str)->dict:
    x = x.astype(np.float64)
    x = x-x.mean(0)
    sd = x.std(0)
    c = np.cov(x, rowvar=False)
    lam = np.clip(np.linalg.eigvalsh(c)[::-1], 0, None)
    p = lam/lam.sum()
    pnz = p[p>0]
    cum = np.cumsum(p)
    corr = c/np.outer(sd, sd).clip(1e-12)
    off = np.abs(corr[~np.eye(len(sd), dtype=bool)])
    return {f'{prefix}_erank': float(np.exp(-(pnz*np.log(pnz)).sum())),
            f'{prefix}_pr': float(lam.sum()**2/(lam**2).sum()),
            f'{prefix}_k90': int(np.searchsorted(cum, 0.90)+1),
            f'{prefix}_k99': int(np.searchsorted(cum, 0.99)+1),
            f'{prefix}_std_mean': float(sd.mean()), f'{prefix}_std_min': float(sd.min()),
            f'{prefix}_dead': int((sd<0.01).sum()), f'{prefix}_corr_off': float(off.mean()),
            f'{prefix}_d': int(x.shape[1]), f'{prefix}_n': int(x.shape[0])}


def one(data, columns, d:str, max_rows:int)->dict:
    ts = build_ts(data, columns)
    ts.load(JEPA, os.path.join(d, 'model'), load_last=True)
    m = ts.model
    cap = {'s': [], 'z': []}
    h1 = m.encoder.register_forward_hook(lambda mod, inp, out: cap['s'].append(out.detach().cpu()))
    h2 = m.decoder.register_forward_pre_hook(lambda mod, inp: cap['z'].append(inp[0].detach().cpu()))
    try:
        ts.inference_on_set(batch_size=256, num_workers=0, set='validation')
    finally:
        h1.remove(); h2.remove()
    s, z = torch.cat(cap['s']), torch.cat(cap['z'])        # B x n_p x d, B x n_f x d
    rng = np.random.default_rng(0)
    def flat(t):
        a = t.reshape(-1, t.shape[-1]).numpy()
        return a[rng.choice(len(a), max_rows, replace=False)] if len(a)>max_rows else a
    row = dict(stats(flat(s), 's'), **stats(flat(z), 'z'))
    row['s_last_erank'] = stats(s[:, -1].numpy(), 'x')['x_erank']      # last past patch = context of the forecast
    row['z_first_erank'] = stats(z[:, 0].numpy(), 'x')['x_erank']
    row['z_last_erank'] = stats(z[:, -1].numpy(), 'x')['x_erank']
    row['latent_target'] = getattr(m, 'latent_target', 'ema')
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/storage3/DSIP/agobbi/Projects/ExpTS/data')
    ap.add_argument('--only', default=None, help='comma-separated variant names to keep (default: all)')
    ap.add_argument('--max-rows', type=int, default=60000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    keep = set(args.only.split(',')) if args.only else None
    data, columns = load(args.data)
    rows = []
    for root in args.roots:
        for d in sorted(glob.glob(os.path.join(root, '*_s[0-9]'))):
            name, seed = os.path.basename(d).rsplit('_s', 1)
            if keep is not None and name not in keep:
                continue
            print('==', os.path.basename(root), name, seed, flush=True)
            try:
                r = one(data, columns, d, args.max_rows)
            except Exception:
                traceback.print_exc()
                continue
            rows.append(dict(root=os.path.basename(root), name=name, seed=int(seed), **r))
            pd.DataFrame(rows).to_csv(args.out, index=False)
    tab = pd.DataFrame(rows)
    cols = ['s_erank', 's_pr', 's_k99', 's_dead', 's_corr_off', 'z_erank', 'z_pr', 'z_k99', 'z_dead', 'z_corr_off',
            'z_first_erank', 'z_last_erank']
    print(tab.groupby(['root', 'name'])[cols].mean().round(2).to_string())

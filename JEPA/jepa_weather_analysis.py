"""Local analysis of the jepa_weather run (reads CSVs only, laptop-safe).

    python jepa_weather_analysis.py RESULTS_DIR OUT.json

MASE per lag (naive = last observed value, same rows for every model: inner join on prediction_time, lag) for the
JEPA variants (mean over seeds), the paper's weather references (iTransformer l1, Simple l1, Chronos-2) and JEPA after
the static post-hoc shrink toward persistence (beta per lag fit on validation). Also dumps a few test windows and a
week of lag-1 / lag-60 forecasts for the prediction plots.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

PAPER = '/home/agobbi/Projects/ExpTS/paper_persistence_v3_weather/csv'
DATA = '/home/agobbi/Projects/ExpTS/data/all_six_datasets/weather/weather.csv'
REFS = {'iTransformer l1': 'itransformer_weather_1_loss_type=l1seed=', 'Simple l1': 'simple_weather_1_loss_type=l1seed=',
        'Chronos-2': 'chronos2_weather_1'}
KEY = ['prediction_time', 'lag']


def last_obs():
    d = pd.read_csv(DATA, usecols=['date', 'OT']).rename(columns={'date': 'prediction_time', 'OT': 'y_last'})
    d['prediction_time'] = pd.to_datetime(d['prediction_time'])
    return d


def read_runs(rdir, s):
    out = {}
    for fn in sorted(glob.glob(os.path.join(rdir, f'*_s[0-9]/pred_{s}.csv.gz'))):
        run = os.path.basename(os.path.dirname(fn))
        d = pd.read_csv(fn, parse_dates=['time', 'prediction_time'])
        out[run] = d.groupby(KEY, as_index=False)[['y', 'y_pred']].mean()
    return out


def read_paper(s):
    p = pd.read_csv(os.path.join(PAPER, f'weather_{s}_tot_predictions.csv'),
                    usecols=['lag', 'y', 'y_pred', 'y_q0.5', 'prediction_time', 'model'], parse_dates=['prediction_time'])
    p['y_pred'] = p['y_pred'].fillna(p['y_q0.5'])   ##probabilistic models (Chronos-2): median as point forecast
    out = {}
    for name, pref in REFS.items():
        sub = p[p['model'].str.startswith(pref)]
        for m, g in sub.groupby('model'):
            out[f'{name}|{m}'] = g.groupby(KEY, as_index=False)[['y', 'y_pred']].mean()
    return out


def shrink(val, test, last):
    """static beta per lag (LS on increments) fit on validation, applied to test"""
    v = val.merge(last, on='prediction_time')
    u, w = v['y_pred']-v['y_last'], v['y']-v['y_last']
    beta = (u*w).groupby(v['lag']).sum()/(u*u).groupby(v['lag']).sum()
    t = test.merge(last, on='prediction_time').copy()
    b = t['lag'].map(beta)
    t['y_pred'] = t['y_last']+b*(t['y_pred']-t['y_last'])
    return t[KEY+['y', 'y_pred']], beta


def main(rdir, out_json):
    last = last_obs()
    runs_t, runs_v = read_runs(rdir, 'test'), read_runs(rdir, 'validation')
    paper_t, paper_v = read_paper('test'), read_paper('validation')
    models = dict(runs_t)
    betas = {}
    for r in runs_t:
        models[r+'+shrink'], betas[r] = shrink(runs_v[r], runs_t[r], last)
    for r in paper_t:
        models[r+'+shrink'], _ = shrink(paper_v[r], paper_t[r], last)
    models.update(paper_t)
    ##common rows
    common = None
    for d in models.values():
        k = d[KEY]
        common = k if common is None else common.merge(k, on=KEY)
    common = common.merge(last, on='prediction_time')
    rows = []
    for name, d in models.items():
        x = common.merge(d, on=KEY)
        e, n = (x['y']-x['y_pred']).abs(), (x['y']-x['y_last']).abs()
        g = pd.DataFrame({'lag': x['lag'], 'e': e, 'n': n}).groupby('lag').mean()
        base, shr = name.split('+')[0], name.endswith('+shrink')
        family = base.split('|')[0] if '|' in base else base.rsplit('_s', 1)[0]
        rows.append(dict(model=family+(' + shrink' if shr else ''), run=name, mase=float(e.mean()/n.mean()),
                         **{f'b{a}_{b}': float(g['e'].loc[a:b].mean()/g['n'].loc[a:b].mean()) for a, b in [(1, 20), (21, 40), (41, 60)]},
                         by_lag=(g['e']/g['n']).round(4).tolist()))
    tab = pd.DataFrame(rows)
    agg = tab.groupby('model').agg(mase=('mase', 'mean'), mase_sd=('mase', 'std'), b1_20=('b1_20', 'mean'),
                                   b21_40=('b21_40', 'mean'), b41_60=('b41_60', 'mean'), n=('run', 'size'))
    agg = agg.sort_values('mase')
    pd.set_option('display.width', 200)
    print(agg.round(4).to_string())
    by_lag = {m: np.mean(np.array(g['by_lag'].tolist()), 0).round(4).tolist() for m, g in tab.groupby('model')}
    beta = pd.DataFrame(betas).mean(1) if betas else pd.Series(dtype=float)
    print('mean JEPA validation beta, lags 1/20/40/60:', beta.reindex([1, 20, 40, 60]).round(3).tolist())

    ##prediction plots: seed 0 of each JEPA variant + iTransformer l1 seed 1, some test origins
    plot_models = {r.rsplit('_s', 1)[0]: runs_t[r] for r in runs_t if r.endswith('_s0')}
    it = [k for k in paper_t if k.startswith('iTransformer l1|') and k.endswith('seed=1')]
    if it:
        plot_models['iTransformer l1'] = paper_t[it[0]]
    full = pd.read_csv(DATA, usecols=['date', 'OT']).rename(columns={'date': 'time', 'OT': 'y'})
    full['time'] = pd.to_datetime(full['time'])
    origins = np.sort(common['prediction_time'].unique())
    pick = origins[np.linspace(0, len(origins)-1, 6).astype(int)[1:-1]]
    windows = []
    for o in pick:
        o = pd.Timestamp(o)
        hist = full[(full['time'] > o-pd.Timedelta(minutes=10*144)) & (full['time'] <= o+pd.Timedelta(minutes=600))]
        w = dict(origin=str(o), time=hist['time'].astype(str).tolist(), y=hist['y'].round(2).tolist(), fc={})
        for m, d in plot_models.items():
            s = d[d['prediction_time'] == o].sort_values('lag')
            w['fc'][m] = s['y_pred'].round(2).tolist()
        w['fc_time'] = [str(o+pd.Timedelta(minutes=10*h)) for h in range(1, 61)]
        windows.append(w)
    ##one week of lag-1 and lag-60 forecasts (target time on the x axis)
    t0 = pd.Timestamp(origins[len(origins)//2])
    week = {}
    for lag in [1, 60]:
        sel = {}
        for m, d in plot_models.items():
            s = d[(d['lag'] == lag)].copy()
            s['t'] = s['prediction_time']+pd.Timedelta(minutes=10*lag)
            s = s[(s['t'] >= t0) & (s['t'] < t0+pd.Timedelta(days=7))].sort_values('t')
            sel[m] = s['y_pred'].round(2).tolist()
            sel['_time'] = s['t'].astype(str).tolist()
            sel['_y'] = s['y'].round(2).tolist()
        week[str(lag)] = sel
    json.dump(dict(table=agg.reset_index().round(4).to_dict('records'), by_lag=by_lag,
                   beta=beta.round(3).tolist(), windows=windows, week=week,
                   runs=tab.drop(columns='by_lag').round(4).to_dict('records')), open(out_json, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

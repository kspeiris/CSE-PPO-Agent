"""Read-only access to the saved V2 research artifacts; no ML dependencies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {'Bundled reference experiment': HERE/'data', 'My local results': ROOT/'my_results', 'Repository outputs': ROOT/'outputs'}
METHODS = {'PPO + LSTM': 'PPO LSTM', 'PPO without LSTM': 'PPO no LSTM'}
BENCH = ['Growth NAV', 'Balanced NAV', 'Income NAV', 'Equal-weight buy & hold', 'Monthly equal-weight']
FUNDS = ['Growth','Balanced','Income']
TARGETS = {0:('Growth focus', [80,10,10]), 1:('Balanced focus',[10,80,10]), 2:('Growth + Balanced',[45,45,10]), 3:('Income focus',[10,10,80])}
METRICS = ['Final NAV (LKR)', 'Return %', 'Volatility %', 'Max drawdown %', 'Sharpe rf=0', 'cost']

def _csv(path, columns, dates=()):
    df = pd.read_csv(path)
    missing = set(columns)-set(df.columns)
    if missing or df.empty:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)} or no records')
    for col in dates:
        df[col] = pd.to_datetime(df[col], errors='raise')
    return df

def load_results(folder):
    folder=Path(folder)
    metrics=_csv(folder/'test_metrics.csv',['method','seed']+METRICS)
    for col in METRICS:
        metrics[col]=pd.to_numeric(metrics[col],errors='raise')
    if not np.isfinite(metrics[METRICS].to_numpy()).all():
        raise ValueError('Non-finite test metrics')
    metrics['seed']=metrics.seed.astype(str)
    nav=_csv(folder/'test_nav.csv',['Date']+BENCH, ['Date']).sort_values('Date')
    if nav.Date.duplicated().any() or not np.isfinite(nav.drop(columns='Date').to_numpy(dtype=float)).all() or (nav.drop(columns='Date')<=0).any().any():
        raise ValueError('NAV must contain unique dates and finite positive values')
    if metrics.duplicated(['method','seed']).any(): raise ValueError('Duplicate metric rows')
    for name in BENCH:
        if len(metrics[metrics.method==name])!=1: raise ValueError(f'Missing benchmark {name}')
    runs={}
    for method in METHODS.values():
        subset=metrics[metrics.method==method]
        if subset.empty: raise ValueError(f'No runs for {method}')
        for seed in subset.seed:
            if not seed.isdigit(): raise ValueError('Invalid seed')
            tag='lstm' if method=='PPO LSTM' else 'no_lstm'
            key=f'{method} {seed}'
            weights=_csv(folder/f'allocations_{tag}_{seed}.csv',['Date','NAV','Cost']+FUNDS,['Date']).sort_values('Date')
            actions=_csv(folder/f'actions_{tag}_{seed}.csv',['action','reward','original_NAV','changed_NAV','start_date','end_date'],['start_date','end_date']).sort_values('start_date')
            if key not in nav or not weights.Date.reset_index(drop=True).equals(nav.Date.reset_index(drop=True)) or not np.allclose(weights.NAV,nav[key]):
                raise ValueError(f'NAV / allocation mismatch: {key}')
            if not np.allclose(weights[FUNDS].sum(axis=1),1) or (weights[FUNDS]<-1e-8).any().any() or not actions.action.isin(TARGETS).all():
                raise ValueError(f'Invalid allocation or action: {key}')
            row=subset[subset.seed==seed].iloc[0]
            if not np.isclose(nav[key].iloc[-1],row['Final NAV (LKR)']) or not np.isclose(weights.Cost.sum(),row['cost']):
                raise ValueError(f'Metrics do not match saved run: {key}')
            runs[(method,seed)]={'weights':weights,'actions':actions}
    for _,row in metrics.iterrows():
        key=row.method if row.method in BENCH else f'{row.method} {row.seed}'
        if not np.isclose(nav[key].iloc[-1],row['Final NAV (LKR)']) or not np.isclose((nav[key].iloc[-1]/nav[key].iloc[0]-1)*100,row['Return %']):
            raise ValueError(f'Return / NAV mismatch: {key}')
    return {'metrics':metrics,'nav':nav,'runs':runs,
            'training':_csv(folder/'training.csv',['method','seed','episode','reward']),
            'validation':_csv(folder/'validation_runs.csv',['fold','config','seed','Sharpe rf=0','Return %']),
            'forecast':_csv(folder/'forecast_metrics.csv',['fund','LSTM MAE','Persistence MAE','LSTM RMSE','Persistence RMSE']),
            'fees':_csv(folder/'fee_sensitivity.csv',['method','seed','fee_per_side','Return %','Sharpe rf=0','cost']),
            'audit':_csv(folder/'forecast_audit.csv',['origin','fit_end'],['origin','fit_end']),
            'config':json.loads((folder/'run_config.json').read_text())}

def runs_for(data,method):
    return sorted([s for m,s in data['runs'] if m==method],key=int)

def method_summary(data,method):
    rows=data['metrics'].loc[data['metrics'].method==method,METRICS]
    return rows.mean(),rows.std(ddof=1),len(rows)

def nav_selection(data,method,seed):
    nav=data['nav']
    if seed=='Mean across seeds':
        cols=[f'{method} {s}' for s in runs_for(data,method)]
        return nav[cols].mean(axis=1)
    return nav[f'{method} {seed}']

def drawdown(series):
    return 100*(series/series.cummax()-1)

def replay(nav,columns,start,end,capital):
    mask=nav.Date.between(pd.Timestamp(start),pd.Timestamp(end))
    out=nav.loc[mask,['Date']+list(columns)].copy()
    if out.empty or not np.isfinite(capital) or capital<=0: raise ValueError('Choose a valid date range and positive capital')
    out[columns]=out[columns]/out[columns].iloc[0]*capital
    return out

def fingerprint(folder):
    return tuple((p.name,p.stat().st_mtime_ns,p.stat().st_size) for p in sorted(Path(folder).glob('*')) if p.suffix in ('.csv','.json'))

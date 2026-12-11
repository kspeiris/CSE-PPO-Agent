"""FundOpt | historical PPO portfolio research dashboard."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
import streamlit as st
import pandas as pd
import numpy as np
from data_service import (SOURCES,METHODS,BENCH,FUNDS,TARGETS,METRICS,load_results,fingerprint,
                          runs_for,method_summary,nav_selection,drawdown,replay)
from charts import line,bars,allocation,donut

st.set_page_config(page_title='FundOpt | Research Lab',page_icon='📈',layout='wide',initial_sidebar_state='expanded')
st.markdown('<style>'+ (HERE/'assets/style.css').read_text()+'</style>',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_results(path, revision):
    return load_results(path)

def money(x): return f'Rs. {x:,.0f}'
def pct(x): return f'{x:,.2f}%'
def plot(fig,key): st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'scrollZoom':False,'responsive':True})
def download(df,name,label='Download CSV'):
    st.download_button(label,df.to_csv(index=False).encode('utf-8'),file_name=name,mime='text/csv',key='download_'+name)
def hero(kicker,title,subtitle):
    # All strings supplied here are trusted static copy.
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)
def date_range(nav,key):
    low,high=nav.Date.min().date(),nav.Date.max().date()
    result=st.date_input('Historical date range',(low,high),min_value=low,max_value=high,key=key)
    if not isinstance(result,(tuple,list)) or len(result)!=2:
        st.info('Select both a start and end date.'); st.stop()
    return result

def table(df): st.dataframe(df,hide_index=True,use_container_width=True)

def metric_row(row,base=None):
    cols=st.columns(4)
    cols[0].metric('Final portfolio value',money(row['Final NAV (LKR)']))
    cols[1].metric('Total return',pct(row['Return %']),delta=None if base is None else f"{row['Return %']-base['Return %']:+.2f} pp vs buy & hold")
    cols[2].metric('Sharpe ratio · rf = 0',f"{row['Sharpe rf=0']:.2f}")
    cols[3].metric('Maximum drawdown',pct(row['Max drawdown %']))

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-logo">F</span> FundOpt</div><div class="micro">PORTFOLIO RESEARCH LAB</div><div class="rule"></div>',unsafe_allow_html=True)
    page=st.radio('Workspace',['Overview','Performance analytics','Fund allocations','Agent diagnostics','Historical replay','Research & validation'],label_visibility='collapsed')
    st.markdown('---')
    st.caption('EXPERIMENT SETTINGS')
    available={k:v for k,v in SOURCES.items() if (v/'test_metrics.csv').is_file()}
    if not available:
        st.error('No result dataset found. See README.'); st.stop()
    names=list(available)
    default=names.index('My local results') if 'My local results' in names else names.index('Bundled reference experiment') if 'Bundled reference experiment' in names else 0
    source=st.selectbox('Results source',names,index=default)
    if st.button('Refresh saved results',use_container_width=True):
        cached_results.clear()
    try:
        with st.spinner('Checking saved experiment files…'):
            data=cached_results(str(available[source]),fingerprint(available[source]))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        st.error('Selected experiment cannot be loaded. Check its complete V2 output files or choose the reference experiment.')
        st.caption(str(exc)); st.stop()
    label=st.selectbox('Policy variant',list(METHODS))
    method=METHODS[label]
    seeds=runs_for(data,method)
    seed=st.selectbox('Policy run',['Mean across seeds']+seeds,key='seed_'+method)
    st.markdown('---')
    st.caption('HISTORICAL SIMULATION · LKR')
    st.caption('No live trading or automatic retraining. Research outputs only.')

nav=data['nav']; metrics=data['metrics']; config=data['config']; base=metrics[metrics.method==BENCH[3]].iloc[0]
summary,sd,n=method_summary(data,method)
row=summary if seed=='Mean across seeds' else metrics[(metrics.method==method)&(metrics.seed==seed)].iloc[0]
selected=nav[['Date']+BENCH].copy(); selected[label]=nav_selection(data,method,seed)
start=nav.Date.min().date(); end=nav.Date.max().date(); period=f'{start:%d %b %Y} — {end:%d %b %Y}'
st.caption(f'{source}  ·  {period}  ·  {len(nav):,} observations  ·  {label} / {seed}')

if page=='Overview':
    hero('01 / Portfolio intelligence','Portfolio overview','Explore learned fund allocation strategies, evaluate risk and compare historical portfolio performance.')
    metric_row(row,base)
    st.caption('Full test period. Aggregate cards report arithmetic means of per-seed metrics, not metrics of a single averaged policy.' if seed=='Mean across seeds' else 'Full test period · individual trained policy.')
    left,right=st.columns([1.65,1])
    with left,st.container(border=True):
        st.subheader('Portfolio value')
        st.caption('Selected strategy vs passive benchmarks · LKR')
        plot(line(selected,[label,BENCH[3],BENCH[4]]), 'overview_nav')
    with right,st.container(border=True):
        st.subheader('Return comparison')
        compare=metrics[metrics.method.isin(BENCH)][['method','Return %']].copy()
        compare=pd.concat([compare,pd.DataFrame([{'method':label,'Return %':row['Return %']}])],ignore_index=True).sort_values('Return %')
        plot(bars(compare,'Return %','method',height=370),'overview_bench')
    a,b=st.columns(2)
    with a,st.container(border=True):
        st.subheader('Risk & execution')
        st.metric('Annualized volatility',pct(row['Volatility %']))
        st.metric('Cumulative simulated fees',money(row['cost']))
        st.caption('Annualization assumes 252 observations per year. Fees reflect the saved simulation.')
    with b,st.container(border=True):
        st.subheader('Research snapshot')
        st.markdown(f'**{n} trained runs** for the selected variant. Sample return SD: **{sd["Return %"]:.2f} pp**' if n>1 else '**One trained run**. Seed variability cannot be estimated.')
        st.markdown(f'Initial capital: **{money(selected[label].iloc[0])}**  \nValidation-selected configuration: **{config["config"]["name"]}**')
        st.info('The model uses historical fund NAVs. Past performance does not establish future performance.')
    download(metrics,'experiment_metrics.csv','Export experiment metrics')

elif page=='Performance analytics':
    hero('02 / Performance analytics','Performance & risk','Compare the full investment trajectory, peak-to-trough losses and individual policy runs.')
    dates=date_range(nav,'performance_dates')
    chosen=st.multiselect('Benchmarks',BENCH,default=[BENCH[3],BENCH[0],BENCH[2]])
    columns=[label]+chosen
    filtered=selected[selected.Date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
    if filtered.empty: st.warning('No observations in that date range.'); st.stop()
    with st.container(border=True):
        st.subheader('Historical portfolio NAV')
        plot(line(filtered,columns,height=440),'performance_nav')
    dd=selected[['Date']].copy()
    for col in columns: dd[col]=drawdown(selected[col])
    with st.container(border=True):
        st.subheader('Drawdown from historical peak')
        st.caption('Calculated over the complete test path, then filtered. For an aggregate view, this is the drawdown of the mean NAV path, not mean per-run drawdown.')
        plot(line(dd.loc[filtered.index],columns,height=310,y_title='Drawdown (%)'),'performance_dd')
    st.subheader('Full-period experiment metrics')
    table(metrics.round(3)); download(filtered[['Date']+columns],'filtered_nav.csv')
    st.subheader('Seed stability')
    models=metrics[metrics.method.isin(METHODS.values())]
    plot(bars(models,'seed','Return %','method'),'seed_returns')
    stats=models.groupby('method')['Return %'].agg(['count','mean','std']).reset_index()
    table(stats.round(3))

elif page=='Fund allocations':
    hero('03 / Portfolio composition','Allocation explorer','Inspect realized historical weights and the separate target action chosen by the trained policy.')
    allocation_seed=st.selectbox('Individual policy seed',seeds,index=0 if seed=='Mean across seeds' else seeds.index(seed),key='allocation_seed_'+method)
    if seed=='Mean across seeds': st.caption('An average is not a tradable policy. Choose an individual run for allocations.')
    run=data['runs'][(method,allocation_seed)]; weights=run['weights']; actions=run['actions']
    dates=date_range(nav,'allocation_dates'); filtered=weights[weights.Date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
    if filtered.empty: st.warning('No observations in this period.'); st.stop()
    with st.container(border=True):
        st.subheader('Actual fund allocation over time')
        plot(allocation(filtered),'allocation_history')
    i=st.slider('Historical observation',min_value=0,max_value=max(1,len(filtered)-1),value=max(0,len(filtered)-1),disabled=len(filtered)==1,format='%d')
    current=filtered.iloc[min(i,len(filtered)-1)]; date=current.Date
    st.markdown(f'### Allocation on {date:%d %B %Y}')
    c,d=st.columns([1,1.2])
    with c,st.container(border=True):
        plot(donut(current),'allocation_pie')
        st.metric('Portfolio NAV',money(current.NAV))
    with d,st.container(border=True):
        st.subheader('Realized holdings')
        for f in FUNDS:
            st.write(f'**{f} Fund** · {current[f]*100:.2f}% · {money(current[f]*current.NAV)}')
            st.progress(float(np.clip(current[f],0,1)))
        st.caption(f'Simulated fees on this observation: {money(current.Cost)}')
    active=actions[actions.start_date<=date]
    if not active.empty:
        act=active.iloc[-1]; name,target=TARGETS[int(act.action)]
        st.subheader('Most recent recorded policy decision')
        st.write(f'Action {int(act.action)} · {name} · {act.start_date:%d %b %Y}')
        table(pd.DataFrame({'Fund':FUNDS,'Target weight (%)':target,'Actual weight (%)':[round(current[f]*100,2) for f in FUNDS]}))
        st.caption('Decision target is not the same as actual weights. Execution occurs at the next available NAV and may be gradual.')
    st.subheader('Decision history')
    ledger=actions[actions.start_date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))].copy(); ledger['decision']=ledger.action.map(lambda a:TARGETS[int(a)][0]); table(ledger.round(3))
    download(filtered,'allocation_history.csv'); download(ledger,'decision_history.csv','Download decisions')

elif page=='Agent diagnostics':
    hero('04 / Learning systems','AI agent diagnostics','Inspect PPO learning trajectories, action distribution and the LSTM forecast ablation.')
    training=data['training']; tr=training[training.method==method].copy()
    if seed!='Mean across seeds': tr=tr[tr.seed.astype(str)==seed]
    with st.container(border=True):
        st.subheader('Training reward by episode')
        import plotly.express as px
        from charts import style,PALETTE
        tr['seed']=tr.seed.astype(str)
        fig=px.line(tr,x='episode',y='reward',color='seed',markers=True,color_discrete_sequence=PALETTE)
        plot(style(fig,340,'Episode reward'),'training_reward')
        st.caption('Repeated episodes use the same training history. Reward traces alone do not establish convergence.')
    left,right=st.columns(2)
    with left,st.container(border=True):
        st.subheader('Action distribution')
        diagnostic_seeds=seeds if seed=='Mean across seeds' else [seed]
        actions=pd.concat([data['runs'][(method,s)]['actions'] for s in diagnostic_seeds],ignore_index=True)
        counts=actions.action.value_counts().reindex(list(TARGETS),fill_value=0)
        dist=pd.DataFrame({'Action':[TARGETS[k][0] for k in TARGETS],'Decisions':counts.values})
        plot(bars(dist,'Action','Decisions'),'action_dist')
        st.caption('Counts pooled across selected runs' if len(diagnostic_seeds)>1 else 'Counts for the individual policy')
    with right,st.container(border=True):
        st.subheader('Selected configuration')
        st.json(config['config'])
        st.caption('Configuration read from run_config.json. PPO variants share the selected setting.')
    st.subheader('LSTM forecast quality')
    f=data['forecast'].copy(); f['MAE reduction (%)']=100*(1-f['LSTM MAE']/f['Persistence MAE'].replace(0,np.nan))
    errors=f.melt(id_vars='fund',value_vars=['LSTM MAE','Persistence MAE'],var_name='Model',value_name='MAE')
    plot(bars(errors,'fund','MAE','Model'),'forecast_errors'); table(f.round(6))
    st.caption('Forecast errors measure cumulative three-observation log returns, not percentage accuracy or absolute NAV error.')
    download(tr,'training_rewards.csv'); download(f,'forecast_errors.csv')

elif page=='Historical replay':
    hero('05 / Historical simulation','Portfolio replay','Rebase saved historical trajectories to a hypothetical starting balance and date range.')
    st.info('Replay only: this rescales an existing simulated NAV path. It does not train or run a new policy, reset its historical holdings, or predict future returns.')
    c,d=st.columns([1,1])
    with c: capital=st.number_input('Starting balance (LKR)',min_value=1000.0,max_value=100000000.0,value=300000.0,step=10000.0)
    with d: dates=date_range(nav,'replay_dates')
    columns=[label,BENCH[3]]
    try: simulated=replay(selected,columns,*dates,capital)
    except ValueError as exc: st.warning(str(exc)); st.stop()
    final=float(simulated[label].iloc[-1]); bench=float(simulated[BENCH[3]].iloc[-1]); ret=100*(final/capital-1)
    c,d,e=st.columns(3); c.metric('Rebased ending value',money(final)); d.metric('Period return',pct(ret)); e.metric('Difference vs benchmark',money(final-bench))
    with st.container(border=True):
        st.subheader('Hypothetical balance trajectory')
        plot(line(simulated,columns,height=430),'replay_nav')
    st.caption(f'{len(simulated)} observed dates · Existing realized path, including the saved simulation’s proportional costs. Aggregate path is descriptive only.')
    download(simulated,'historical_replay.csv')

elif page=='Research & validation':
    hero('06 / Research evidence','Validation & methodology','Review model selection, transaction-cost sensitivity, experiment provenance and research limitations.')
    v=data['validation']; st.subheader('Walk-forward validation')
    grouped=v.groupby(['fold','config'],as_index=False)['Sharpe rf=0'].mean(); grouped['fold']=grouped.fold.astype(str)
    plot(bars(grouped,'fold','Sharpe rf=0','config'),'validation_fold'); table(v.round(4)); download(v,'validation_runs.csv')
    st.subheader('Transaction cost sensitivity')
    fees=data['fees']; ff=fees[fees.method==method].copy()
    if seed!='Mean across seeds': ff=ff[ff.seed.astype(str)==seed]
    avg=ff.groupby('fee_per_side',as_index=False)['Return %'].mean(); avg['Fee per side (%)']=avg.fee_per_side*100
    plot(bars(avg,'Fee per side (%)','Return %'),'fees'); table(ff.round(4)); download(ff,'fee_sensitivity.csv')
    audit=data['audit']; violations=int((audit.fit_end>audit.origin).sum())
    c,d=st.columns(2); c.metric('Forecast audit records',f'{len(audit):,}'); d.metric('Fit date after forecast origin',str(violations))
    st.caption('This timestamp check is only one data-causality check, not a complete leakage audit.')
    st.subheader('Methodology & limitations')
    st.markdown('''- **Universe:** three model-generated fund NAV series (Growth, Balanced, Income); not direct trades in the underlying 15 stocks.
- **Decision engine:** PPO-Clip actor–critic; four discrete target allocations; gradual rebalancing with next-observation execution. LSTM-assisted EMA/MACD features in one variant.
- **Evaluation:** chronological training and validation; test dates and seeds from the selected run. Risk-aware log-return reward and assumed commission. Annualization uses 252 observations.
- **Limitations:** limited random seeds and validation configurations; late-2022 data gap; simplified trading costs and tradability; no proof of convergence or statistical significance. The 2023–24 window was already examined in V1, so independently unseen data is required before final claims.
- **Scope:** paper-inspired PPO extension, not an exact reproduction, live trading product or financial advice.''')
    with st.expander('Experiment configuration'): st.json(config)
    st.markdown('**References:** [Lim, Cao & Quek (2022)](https://doi.org/10.1007/s00521-021-06853-3) · [Schulman et al. (2017), PPO](https://arxiv.org/abs/1707.06347)')
    download(data['audit'],'forecast_audit.csv','Download forecast causality audit')

st.markdown('---')
st.caption('FundOpt / Portfolio Research Lab  ·  Historical research simulation  ·  No live signals, investment recommendations or order execution')

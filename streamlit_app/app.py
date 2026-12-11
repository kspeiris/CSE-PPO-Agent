"""FundOpt | historical PPO portfolio research dashboard."""
import sys
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
if str(HERE.parent) not in sys.path: sys.path.insert(0,str(HERE.parent))
import streamlit as st
import pandas as pd
import numpy as np
from data_service import (SOURCES,METHODS,BENCH,FUNDS,TARGETS,METRICS,load_results,fingerprint,
                          runs_for,method_summary,nav_selection,drawdown,replay)
from charts import line,bars,allocation,allocation_comparison,donut,forecast as forecast_chart
from inference_service import result_csv

st.set_page_config(page_title='FundOpt | Research Lab',page_icon='📈',layout='wide',initial_sidebar_state='expanded')
st.markdown('<style>'+ (HERE/'assets/style.css').read_text()+'</style>',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_results(path, revision):
    return load_results(path)

@st.cache_resource(show_spinner=False)
def cached_runtime(source,variant,seed):
    from inference_service import load_runtime
    return load_runtime(source,variant,seed)

@st.cache_resource(show_spinner=False)
def cached_v3_runtime(source,variant,seed):
    from fundopt_v3.inference import load_runtime
    return load_runtime(source,variant,seed)

def money(x): return f'Rs. {x:,.0f}'
def money2(x): return f'LKR {x:,.2f}'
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

def render_optimizer_result(result,title='Inference result'):
    st.subheader(title)
    st.caption(f"{result['variant']} · seed {result['seed']} · as of {result['as_of']} · {result['state_provenance']}")
    a,b,c,d=st.columns(4)
    a.metric('Selected action',f"Action {result['selected_action']}")
    b.metric('Action label',result['action_name'])
    c.metric('Portfolio value',money(result['execution']['value_before_fee_lkr']))
    d.metric('Estimated fee',money(result['execution']['estimated_fee_lkr']))
    st.caption('The policy uses deterministic actor argmax. Probabilities are policy outputs, not calibrated success probabilities or guarantees.')
    probs=pd.DataFrame(result['policy_probabilities']); probs['Probability (%)']=probs.pop('probability')*100
    table(probs[['action','name','Probability (%)']].rename(columns={'action':'Action','name':'Target','Probability (%)':'Policy probability (%)'}).round(4))
    weights=[]
    for fund in ['Growth','Balanced','Income']:
        weights.append({'Fund':fund,
                        'Current weight (%)':100*result['current_weights'][fund]['weight'],
                        'Target weight (%)':100*result['target_weights'][fund]['weight'],
                        'Target amount (LKR)':result['target_weights'][fund]['amount_lkr'],
                        'Post-shift preview (%)':100*result['preview_weights'][fund]['weight'],
                        'Post-shift amount (LKR)':result['preview_weights'][fund]['amount_lkr']})
    st.subheader('Target and execution preview')
    table(pd.DataFrame(weights).round(4))
    st.caption('Post-shift values are a zero-market-movement execution preview using the original 30 percentage-point shift cap and 0.125% fee. They are not future realized holdings.')
    if result['forecast_rows']:
        st.subheader('LSTM three-step forecast')
        f=pd.DataFrame(result['forecast_rows'])
        plot(forecast_chart(f),'optimizer_forecast_'+result['variant'].replace(' ','_'))
        table(f.round(8))
        st.caption('Predicted log returns and their equivalent simple returns. These are retrospective model outputs, not guaranteed future returns.')
    else:
        st.info('PPO without LSTM: forecast-assisted features and LSTM outputs are disabled.')
    with st.expander('Inference provenance and observation'):
        st.json({'ppo_checkpoint':result['ppo_checkpoint'],'lstm_checkpoint':result['lstm_checkpoint'],
                 'lstm_fit_end':result['lstm_fit_end'],'configuration':result['configuration'],
                 'observation_dim':result['observation_dim'],'critic_value':result['critic_value'],
                 'execution':result['execution']})
    csv=result_csv(result)
    st.download_button('Download inference CSV',csv.to_csv(index=False).encode('utf-8'),file_name='fundopt_inference.csv',mime='text/csv',key='inference_csv_'+result['variant'].replace(' ','_'))
    st.download_button('Download inference JSON',json.dumps(result,indent=2).encode('utf-8'),file_name='fundopt_inference.json',mime='application/json',key='inference_json_'+result['variant'].replace(' ','_'))

def render_v3_market_evidence(runtime,result):
    """Show only causal, as-of historical market context behind the decision."""
    as_of=pd.Timestamp(result['as_of'])
    nav_columns=['Growth NAV','Balanced NAV','Income NAV']
    prefix=runtime.nav.loc[:as_of,nav_columns]
    recent=prefix.tail(30).reset_index().rename(columns={'index':'Date'})
    indexed=recent.copy()
    for column in nav_columns:
        indexed[column]=100*indexed[column]/indexed[column].iloc[0]
    st.subheader('Historical market evidence')
    st.caption('Observed NAV context available at the selected historical date; no future rows are used.')
    plot(line(indexed,nav_columns,height=300,y_title='Indexed NAV (first observed = 100)',names={
        'Growth NAV':'Growth','Balanced NAV':'Balanced','Income NAV':'Income'}),'v3_recent_nav')
    current=prefix.iloc[-1]
    five=prefix.iloc[-1]/prefix.iloc[-6]-1 if len(prefix)>=6 else pd.Series(np.nan,index=nav_columns)
    volatility=prefix.pct_change().tail(20).std(ddof=1)*np.sqrt(252)*100
    market_table=pd.DataFrame([
        {'Fund':fund.replace(' NAV',''),'Five-observation return (%)':100*five[fund],
         'Twenty-observation annualized volatility (%)':volatility[fund],
         'Latest NAV (LKR)':current[fund]}
        for fund in nav_columns
    ])
    table(market_table.round(4))
    indicator_rows=[]
    for name,value in zip(result['feature_names'][:19],result['observation'][:19]):
        if 'EMA' in name or 'MACD' in name or name.startswith('Observations'):
            indicator_rows.append({'Policy input':name,'Normalized value':value})
    with st.expander('Technical indicators and causal signal details'):
        table(pd.DataFrame(indicator_rows).round(6))
        table(pd.DataFrame([result['decision_evidence']]).rename(columns={
            'macd_cross_at_as_of':'MACD cross at as-of',
            'observations_since_last_causal_cross':'Observed rows since last causal cross',
            'source_note':'Interpretation'}))

def render_v3_optimizer_result(result,runtime=None):
    st.subheader('V3 learned rebalancing decision')
    st.caption(f"{result['variant']} · seed {result['seed']} · as of {result['as_of']} · {result['state_provenance']}")
    decision_class=result['decision'].lower()
    detail='No immediate simulated trade; the portfolio remains invested and NAV movement can naturally drift weights.' if result['decision']=='HOLD' else 'A target allocation was selected and the capped one-way shift preview is shown below.'
    st.markdown(f'<div class="decision-banner {decision_class}"><span class="decision-label">System-generated decision</span><strong>{result["decision"]}</strong><span>{detail}</span></div>',unsafe_allow_html=True)
    a,b,c,d,e=st.columns(5)
    a.metric('Rebalancing required?',result['decision'])
    b.metric('Selected action',f"Action {result['selected_action']}")
    c.metric('Current value',money2(result['execution']['value_before_fee_lkr']))
    d.metric('Estimated fee',money2(result['execution']['estimated_fee_lkr']))
    e.metric('One-way turnover',f"{100*result['execution']['executed_turnover']:.2f}%")
    a,b,c=st.columns(3)
    a.metric('Post-fee value',money2(result['execution']['value_after_fee_lkr']))
    b.metric('Immediate trade required','YES' if result['trade_required'] else 'NO')
    c.metric('Shift limit',f"{100*result['execution']['shift_limit']:.2f}%")
    if result['decision']=='HOLD':
        st.success('HOLD selected by the frozen V3 policy. No simulated rebalance trades or rebalance fees are applied; future NAV movements may naturally change weights.')
    elif not result['trade_required']:
        st.info('A target-allocation action was selected, but the target already matches current weights at this decision instant; no immediate trade is previewed.')
    else:
        st.warning('REBALANCE selected by the frozen V3 policy. The preview applies the original gradual shift cap and fee assumptions.')
    weights=[]
    for fund in ['Growth','Balanced','Income']:
        current=100*result['current_weights'][fund]['weight']
        target=100*result['target_weights'][fund]['weight']
        preview=100*result['preview_weights'][fund]['weight']
        weights.append({'Fund':fund,'Current weight (%)':current,'Target / HOLD reference (%)':target,
                        'Post-shift weight (%)':preview,'Change (pp)':preview-current,
                        'Post-shift amount (LKR)':result['preview_weights'][fund]['amount_lkr']})
    weight_df=pd.DataFrame(weights).round(4)
    st.subheader('Allocation comparison')
    comparison=pd.DataFrame([
        {'Portfolio':'Current',**{fund:result['current_weights'][fund]['weight'] for fund in ['Growth','Balanced','Income']}},
        {'Portfolio':'Target / HOLD reference',**{fund:result['target_weights'][fund]['weight'] for fund in ['Growth','Balanced','Income']}},
        {'Portfolio':'Post-shift preview',**{fund:result['preview_weights'][fund]['weight'] for fund in ['Growth','Balanced','Income']}},
    ])
    plot(allocation_comparison(comparison),'v3_allocation_comparison')
    st.caption('The chart compares the current state, the selected target or HOLD reference, and the zero-market-movement shift preview.')
    st.subheader('Fund-level execution details')
    table(weight_df)
    st.caption(result['trade_status']+'. Post-shift values are a zero-market-movement execution preview, not future realized holdings.')
    if runtime is not None:
        render_v3_market_evidence(runtime,result)
    if result['forecast_rows']:
        st.subheader('Causal LSTM forecast')
        f=pd.DataFrame(result['forecast_rows'])
        plot(forecast_chart(f),'v3_optimizer_forecast_'+result['variant'].replace(' ','_'))
        table(f.round(8))
        st.caption('Forecast-assisted features are computed from data available by the selected date; these are retrospective model outputs, not guaranteed future returns.')
    else:
        st.info('V3 PPO without LSTM: forecast-assisted features and LSTM outputs are disabled.')
    with st.expander('Advanced model evidence and provenance'):
        st.caption('Policy probabilities are model outputs, not calibrated success probabilities or guarantees.')
        probs=pd.DataFrame(result['policy_probabilities']); probs['Probability (%)']=probs.pop('probability')*100
        table(probs[['action','name','Probability (%)']].rename(columns={'action':'Action','name':'Policy output','Probability (%)':'Policy probability (%)'}).round(4))
        st.subheader('Causal decision evidence')
        table(pd.DataFrame([result['decision_evidence']]).rename(columns={'macd_cross_at_as_of':'MACD cross at as-of','observations_since_last_causal_cross':'Observed rows since last causal cross','source_note':'Interpretation'}))
        st.subheader('Checkpoint and observation contract')
        st.json({'ppo_checkpoint':result['ppo_checkpoint'],'lstm_checkpoint':result['lstm_checkpoint'],
                 'configuration':result['configuration'],'observation_dim':result['observation_dim'],
                 'critic_value':result['critic_value'],'execution':result['execution'],
                 'feature_names':result['feature_names'],'observation':result['observation']})
    from fundopt_v3.inference import result_csv as v3_result_csv
    csv=v3_result_csv(result)
    st.download_button('Download V3 inference CSV',csv.to_csv(index=False).encode('utf-8'),file_name='fundopt_v3_inference.csv',mime='text/csv',key='v3_inference_csv_'+result['variant'].replace(' ','_'))
    st.download_button('Download V3 inference JSON',json.dumps(result,indent=2).encode('utf-8'),file_name='fundopt_v3_inference.json',mime='application/json',key='v3_inference_json_'+result['variant'].replace(' ','_'))

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-logo">F</span> FundOpt</div><div class="micro">PORTFOLIO RESEARCH LAB</div><div class="rule"></div>',unsafe_allow_html=True)
    area=st.radio('Workspace area',['Portfolio Management','Research Analytics'],label_visibility='collapsed',key='workspace_area')
    management_pages=['AI Rebalancing Agent','Overview','Fund allocations']
    research_pages=['Performance analytics','Agent diagnostics','Historical replay','Research & validation']
    st.markdown(f'<div class="sidebar-section">{area}</div>',unsafe_allow_html=True)
    page=st.radio('Workspace',management_pages if area=='Portfolio Management' else research_pages,label_visibility='collapsed',key='workspace_page')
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

elif page=='AI Rebalancing Agent':
    hero('07 / AI rebalancing agent','AI Rebalancing Agent','Analyze a historical portfolio state with the frozen V3 PPO policy and inspect a transparent HOLD or REBALANCE decision.')
    st.subheader('Analyze your portfolio')
    family=st.selectbox('Model family',['V3 learned HOLD / REBALANCE','V2 four-action baseline'],key='optimizer_model_family')
    if family=='V3 learned HOLD / REBALANCE':
        from fundopt_v3.inference import (InferenceError,available_model_sources,available_seeds,
                                          inference_window,run_inference)
        st.warning('V3 is a retrospective research experiment. It has no live CSE feed, does not retrain during inference, and does not execute real trades.')
        sources=available_model_sources()
        if not sources:
            st.error('V3 checkpoints are not available. Run the isolated V3 training workflow first.')
            st.stop()
        with st.expander('Advanced model settings'):
            source=st.selectbox('V3 model artifact source',list(sources),key='v3_inference_source')
            variant=st.selectbox('V3 AI strategy',['V3 PPO + LSTM','V3 PPO without LSTM'],key='v3_inference_variant')
            seeds=available_seeds(source,variant)
            if not seeds:
                st.error('No verified V3 checkpoint seeds are available for the selected strategy.')
                st.stop()
            seed=st.selectbox('V3 trained model seed',seeds,key='v3_inference_seed')
            other_variant='V3 PPO without LSTM' if variant=='V3 PPO + LSTM' else 'V3 PPO + LSTM'
            can_compare=seed in available_seeds(source,other_variant)
            compare=st.checkbox('Compare against the other V3 variant',value=can_compare,disabled=not can_compare,key='v3_inference_compare')
        try:
            runtime=cached_v3_runtime(source,variant,seed)
            low,high=inference_window(runtime)
        except (OSError,ValueError,InferenceError,KeyError,TypeError) as exc:
            st.error('The selected V3 checkpoint or preprocessing artifacts cannot support inference.')
            st.caption(str(exc)); st.stop()
        valid_dates=[date.date() for date in runtime.nav.index if low<=date<=high]
        as_of=st.selectbox('Historical V3 model as-of date',valid_dates,index=0,key='v3_inference_as_of')
        mode=st.selectbox('V3 portfolio initialization mode',['New portfolio (equal-weight reset)','Saved historical continuation'],key='v3_inference_mode')
        capital=300000.0
        if mode=='New portfolio (equal-weight reset)':
            capital=st.number_input('V3 initial investment capital (LKR)',min_value=1000.0,max_value=100000000.0,value=300000.0,step=10000.0,key='v3_inference_capital')
        run=st.button('Analyze portfolio',type='primary',use_container_width=True,key='v3_run_inference')
        signature=('V3',source,variant,seed,str(as_of),mode,float(capital),bool(compare))
        if run:
            try:
                with st.spinner('Loading verified V3 checkpoints and running CPU inference…'):
                    primary=run_inference(runtime,as_of,capital,mode)
                    comparison_result=None
                    if compare:
                        other_runtime=cached_v3_runtime(source,other_variant,seed)
                        comparison_result=run_inference(other_runtime,as_of,capital,mode)
                st.session_state['v3_optimizer_signature']=signature
                st.session_state['v3_optimizer_primary']=primary
                st.session_state['v3_optimizer_comparison']=comparison_result
            except (OSError,ValueError,InferenceError,KeyError,TypeError,RuntimeError) as exc:
                st.error('V3 inference could not be completed without violating the five-action model/data contract.')
                st.caption(str(exc))
        if st.session_state.get('v3_optimizer_signature')==signature:
            primary=st.session_state['v3_optimizer_primary']
            render_v3_optimizer_result(primary,runtime)
            other=st.session_state.get('v3_optimizer_comparison')
            if other is not None:
                st.subheader('V3 PPO + LSTM vs V3 PPO without LSTM')
                comparison_table=pd.DataFrame([{
                    'Variant':result['variant'],
                    'Decision':result['decision'],
                    'Selected action':f"Action {result['selected_action']}",
                    'Estimated fee (LKR)':result['execution']['estimated_fee_lkr'],
                    **{f'{fund} target (%)':100*result['target_weights'][fund]['weight'] for fund in ['Growth','Balanced','Income']},
                } for result in [primary,other]])
                table(comparison_table.round(4))
                st.caption('Variant differences are descriptive model outputs, not proof that either model is superior.')
                st.download_button('Download V3 comparison JSON',json.dumps([primary,other],indent=2).encode('utf-8'),file_name='fundopt_v3_model_comparison.json',mime='application/json',key='v3_inference_comparison_json')
    else:
        from inference_service import (InferenceError,available_model_sources,available_seeds,
                                       comparison,inference_window,run_inference)
        st.subheader('V2 baseline inference')
        st.warning('Retrospective V2 research inference only. This workspace has no live CSE feed, does not retrain models, and is not an investment recommendation.')
        sources=available_model_sources()
        if not sources:
            st.error('No repository-owned PPO checkpoints and provenance files are available. The bundled dashboard data does not include checkpoints.')
            st.stop()
        source=st.selectbox('Model artifact source',list(sources),key='inference_source')
        variant=st.selectbox('AI strategy',['PPO + LSTM','PPO without LSTM'],key='inference_variant')
        seeds=available_seeds(source,variant)
        if not seeds:
            st.error('No verified checkpoint seeds are available for the selected source and strategy.')
            st.stop()
        seed=st.selectbox('Trained model seed',seeds,key='inference_seed')
        try:
            runtime=cached_runtime(source,variant,seed)
            low,high=inference_window(runtime)
        except (OSError,ValueError,InferenceError,KeyError,TypeError) as exc:
            st.error('The selected checkpoint or preprocessing artifacts cannot support inference.')
            st.caption(str(exc)); st.stop()
        valid_dates=[date.date() for date in runtime.nav.index if low<=date<=high]
        as_of=st.selectbox('Historical model as-of date',valid_dates,index=0,key='inference_as_of')
        mode=st.selectbox('Portfolio initialization mode',['New portfolio (equal-weight reset)','Saved historical continuation'],key='inference_mode')
        capital=300000.0
        if mode=='New portfolio (equal-weight reset)':
            capital=st.number_input('Initial investment capital (LKR)',min_value=1000.0,max_value=100000000.0,value=300000.0,step=10000.0,key='inference_capital')
        other_variant='PPO without LSTM' if variant=='PPO + LSTM' else 'PPO + LSTM'
        can_compare=seed in available_seeds(source,other_variant)
        compare=st.checkbox('Compare against the other trained variant at the same date and state',value=can_compare,disabled=not can_compare,key='inference_compare')
        run=st.button('Run AI optimization',type='primary',use_container_width=True)
        signature=(source,variant,seed,str(as_of),mode,float(capital),bool(compare))
        if run:
            try:
                with st.spinner('Loading verified checkpoints and running CPU inference…'):
                    if compare:
                        other_runtime=cached_runtime(source,other_variant,seed)
                        pair=comparison(runtime,other_runtime,as_of,capital,mode)
                        primary,comparison_result=pair
                    else:
                        primary=run_inference(runtime,as_of,capital,mode)
                        comparison_result=None
                st.session_state['optimizer_signature']=signature
                st.session_state['optimizer_primary']=primary
                st.session_state['optimizer_comparison']=comparison_result
            except (OSError,ValueError,InferenceError,KeyError,TypeError,RuntimeError) as exc:
                st.error('Inference could not be completed without violating the saved model/data contract.')
                st.caption(str(exc))
        if st.session_state.get('optimizer_signature')==signature:
            primary=st.session_state['optimizer_primary']
            render_optimizer_result(primary)
            other=st.session_state.get('optimizer_comparison')
            if other is not None:
                st.subheader('PPO + LSTM vs PPO without LSTM')
                comparison_table=pd.DataFrame([{
                    'Variant':result['variant'],
                    'Selected action':f"Action {result['selected_action']}",
                    'Action label':result['action_name'],
                    **{f'{fund} target (%)':100*result['target_weights'][fund]['weight'] for fund in ['Growth','Balanced','Income']},
                } for result in [primary,other]])
                table(comparison_table.round(4))
                if primary['selected_action']==other['selected_action']:
                    st.info('Both variants selected the same discrete action for this date and initialized state.')
                else:
                    st.info('The variants selected different actions. This difference alone is not evidence that either variant is superior.')
                st.download_button('Download comparison JSON',json.dumps([primary,other],indent=2).encode('utf-8'),file_name='fundopt_model_comparison.json',mime='application/json',key='inference_comparison_json')

st.markdown('---')
st.caption('FundOpt / Portfolio Research Lab  ·  Historical research simulation  ·  No live signals, investment recommendations or order execution')

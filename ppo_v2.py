"""Research-only PPO with causal forecasts and next-close execution."""
from ppo_agent import *
import json
WARM=240
SEEDS=[42,73,101]
CONFIGS=[dict(name='A',episodes=20,lr=.0003,risk=.25),dict(name='B',episodes=35,lr=.0001,risk=.75)]
class Forecast(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm=nn.LSTM(3,32,batch_first=True); self.out=nn.Linear(32,9)
    def forward(self,x): return self.out(self.lstm(x)[0][:,-1]).reshape(-1,3,3)

def forecasts(nav,cut):
    r=np.vstack([np.zeros(3),np.diff(np.log(nav.to_numpy()),axis=0)]); pred=np.zeros((len(nav),3,3)); audit=np.full(len(nav),-1)
    for start in list(range(WARM,cut,180))+[cut]:
        end=min(start+180,cut) if start<cut else len(nav)
        torch.manual_seed(19); mu=r[1:start+1].mean(0); sd=r[1:start+1].std(0).clip(1e-6); z=(r-mu)/sd
        ids=range(7,start-2); X=torch.tensor(np.stack([z[t-6:t+1] for t in ids]),dtype=torch.float32); Y=torch.tensor(np.stack([z[t+1:t+4] for t in ids]),dtype=torch.float32)
        m=Forecast(); opt=torch.optim.Adam(m.parameters(),lr=.001)
        for _ in range(8):
            for b in torch.randperm(len(X)).split(64):
                loss=(m(X[b])-Y[b]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): pred[start:end]=m(torch.tensor(np.stack([z[t-6:t+1] for t in range(start,end)]),dtype=torch.float32)).numpy()*sd+mu
        audit[start:end]=start; ck=dict(model_state=m.state_dict(),mean=mu.tolist(),std=sd.tolist(),fit_end=start)
    assert np.all(audit[WARM:]<=np.arange(WARM,len(nav)))
    return pred,audit,ck

def features(nav,cut,pred=None):
    p=nav.to_numpy(); a,b,c=[nav.ewm(span=k,adjust=False).mean().to_numpy() for k in [6,12,26]]; sig=pd.DataFrame(b-c).ewm(span=9,adjust=False).mean().to_numpy(); h=(b-c-sig)/p
    observed=np.column_stack([a/p-1,h]); extra=np.zeros_like(observed); event=h
    if pred is not None:
        a,b,c,sig,p=[x.copy() for x in [a,b,c,sig,p]]
        for k in range(3):
            p*=np.exp(pred[:,k]); a+=(p-a)*2/7; b+=(p-b)*2/13; c+=(p-c)*2/27; sig+=(b-c-sig)*2/10
        event=(b-c-sig)/p; extra=np.column_stack([a/p-1,event])
    cross=np.r_[False,np.any(np.sign(event[1:])!=np.sign(event[:-1]),axis=1)]; since=np.zeros(len(nav)); last=0
    for i in range(len(nav)):
        if cross[i]: last=i
        since[i]=i-last
    f=np.column_stack([observed,extra,since,nav.pct_change(5).fillna(0),nav.pct_change().rolling(20).std().fillna(0)])
    mu=f[WARM:cut+1].mean(0); sd=f[WARM:cut+1].std(0).clip(1e-8)
    return np.clip((f-mu)/sd,-8,8).astype(np.float32),cross,mu,sd

class Env(Portfolio):
    def __init__(self,nav,f,cross,start,end,risk=.25,fee=FEE):
        super().__init__(nav,f,start,end); self.cross=cross; self.risk=risk; self.fee=fee; self.prices=nav.to_numpy()
    def reset(self): self.peak=START; return super().reset()
    def obs(self): return np.r_[self.f[self.t],self.w,np.log(self.v/START),self.v/self.peak-1].astype(np.float32)
    def step(self,a):
        t=self.t; end=min(t+10,self.end); hits=np.flatnonzero(self.cross[t+1:end+1]); end=t+1+int(hits[0]) if len(hits) else end
        original=self.v*np.dot(self.w,self.prices[end]/self.prices[t]); daily=[]
        for d in range(t,end):
            prev=self.v; gross=self.w*(1+self.r[d]); factor=gross.sum(); self.v*=factor; self.w=gross/factor
            delta=TARGETS[a]-self.w; new=self.w+delta*min(1.,SHIFT/max(np.abs(delta).sum()/2,1e-12)); cost=self.v*self.fee*np.abs(new-self.w).sum(); self.v-=cost; self.w=new; self.peak=max(self.peak,self.v)
            daily.append(np.log(self.v/prev)); self.rows.append((d+1,self.v,*self.w,cost))
        daily=np.asarray(daily); reward=100*(daily.sum()-self.risk*np.maximum(-daily,0).sum()); self.actions.append((t,end,a,reward,original,self.v)); self.t=end
        return self.obs(),float(reward),end==self.end

class AC(nn.Module):
    def __init__(self,n):
        super().__init__(); self.actor=nn.Sequential(nn.Linear(n,100),nn.Tanh(),nn.Linear(100,4)); self.critic=nn.Sequential(nn.Linear(n,100),nn.Tanh(),nn.Linear(100,1))
    def forward(self,x): return Categorical(logits=self.actor(x)),self.critic(x).squeeze(-1)

def fit(env,cfg,seed):
    np.random.seed(seed); torch.manual_seed(seed); model=AC(len(env.reset())); opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']); history=[]
    for ep in range(cfg['episodes']):
        s=env.reset(); done=False; ss=[]; aa=[]; ll=[]; vv=[]; rr=[]; lengths=[]
        while not done:
            with torch.no_grad(): dist,v=model(torch.tensor(s)); a=dist.sample(); lp=dist.log_prob(a)
            ss.append(s); aa.append(a.item()); ll.append(lp.item()); vv.append(v.item()); t=env.t; s,r,done=env.step(a.item()); rr.append(r); lengths.append(env.t-t)
        adv=np.zeros(len(rr),np.float32); gae=0.; nxt=0.
        for i in reversed(range(len(rr))):
            g=.99**lengths[i]; gae=rr[i]+g*nxt-vv[i]+g*.95**lengths[i]*gae; adv[i]=gae; nxt=vv[i]
        ret=torch.tensor(adv+np.asarray(vv),dtype=torch.float32); A=torch.tensor((adv-adv.mean())/(adv.std()+1e-8)); S=torch.tensor(np.stack(ss)); act=torch.tensor(aa); old=torch.tensor(ll)
        for _ in range(4):
            for b in torch.randperm(len(rr)).split(64):
                dist,v=model(S[b]); ratio=(dist.log_prob(act[b])-old[b]).exp(); loss=-torch.minimum(ratio*A[b],ratio.clamp(.8,1.2)*A[b]).mean()+.5*(v-ret[b]).square().mean()-.01*dist.entropy().mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
        history.append(sum(rr))
    return model.eval(),history

def monthly(nav):
    w=EQUAL.copy(); v=START; values=[v]; costs=0
    for i in range(1,len(nav)):
        g=w*nav.iloc[i].to_numpy()/nav.iloc[i-1].to_numpy(); v*=g.sum(); w=g/g.sum()
        if nav.index[i].month!=nav.index[i-1].month:
            c=v*FEE*np.abs(w-EQUAL).sum(); costs+=c; v-=c; w=EQUAL.copy()
        values.append(v)
    return pd.Series(values,index=nav.index),costs

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx'); p.add_argument('--out',type=Path,default=ROOT/'outputs'); p.add_argument('--quick',action='store_true'); args=p.parse_args(); torch.set_num_threads(1)
    nav,*_=load(args.data); out=args.out; out.mkdir(exist_ok=True,parents=True); cut=lambda y:nav.index.searchsorted(f'{y}-12-31',side='right')-1
    configs=CONFIGS if not args.quick else [dict(CONFIGS[0],episodes=2)]; vs=SEEDS[:2] if not args.quick else SEEDS[:1]; seeds=SEEDS if not args.quick else SEEDS[:1]; vr=[]
    for year in [2020,2021]:
        c=cut(year); end=cut(year+1); part=nav.iloc[:end+1]; pred,_,_=forecasts(part,c); f,x,_,_=features(part,c,pred)
        for cfg in configs:
            for seed in vs:
                model,_=fit(Env(part,f,x,WARM,c,cfg['risk']),cfg,seed); v,_=evaluate(model,Env(part,f,x,c+1,end,cfg['risk'])); m=metrics(v.NAV); vr.append(dict(fold=year+1,config=cfg['name'],seed=seed,**m)); print('VAL',year+1,cfg['name'],seed,m['Sharpe rf=0'],flush=True)
    val=pd.DataFrame(vr); val.to_csv(out/'validation_runs.csv',index=False); winner=val.groupby('config')['Sharpe rf=0'].mean().idxmax(); cfg=next(c for c in configs if c['name']==winner); print('SELECTED',cfg,flush=True)
    c=cut(2022); start=c+1; end=len(nav)-1; pred,audit,ck=forecasts(nav,c); torch.save(ck,out/'lstm_model.pt'); raw=nav.iloc[start:]; curves=raw/raw.iloc[0]*START; curves['Equal-weight buy & hold']=curves.mean(1); curves['Monthly equal-weight'],mc=monthly(raw)
    rows=[dict(method=k,seed='-',**metrics(curves[k]),cost=mc if k=='Monthly equal-weight' else 0) for k in curves]; history=[]; fees=[]
    ids=np.arange(start,end-2); actual=np.log(nav.to_numpy()[ids+3]/nav.to_numpy()[ids]); forecast=pred[ids].sum(1)
    pd.DataFrame({'fund':FUNDS,'LSTM MAE':np.abs(forecast-actual).mean(0),'Persistence MAE':np.abs(actual).mean(0),'LSTM RMSE':np.sqrt(((forecast-actual)**2).mean(0)),'Persistence RMSE':np.sqrt((actual**2).mean(0))}).to_csv(out/'forecast_metrics.csv',index=False)
    pd.DataFrame({'origin':nav.index[WARM:],'fit_end':nav.index[audit[WARM:]],**{f'{i}_{k}':pred[WARM:,k,i] for i in range(3) for k in range(3)}}).to_csv(out/'forecast_audit.csv',index=False)
    for variant in ['PPO LSTM','PPO no LSTM']:
        f,x,mu,sd=features(nav,c,pred if variant=='PPO LSTM' else None)
        for seed in seeds:
            model,h=fit(Env(nav,f,x,WARM,c,cfg['risk']),cfg,seed); v,acts=evaluate(model,Env(nav,f,x,start,end,cfg['risk'])); tag=('lstm' if variant=='PPO LSTM' else 'no_lstm')+f'_{seed}'; m=metrics(v.NAV); rows.append(dict(method=variant,seed=seed,**m,cost=v.Cost.sum())); curves[f'{variant} {seed}']=v.NAV
            torch.save(dict(model_state=model.state_dict(),input_dim=f.shape[1]+5,mean=mu.tolist(),std=sd.tolist(),config=cfg,seed=seed,variant=variant),out/f'ppo_{tag}.pt'); v.to_csv(out/f'allocations_{tag}.csv'); acts.to_csv(out/f'actions_{tag}.csv',index=False); history.extend(dict(method=variant,seed=seed,episode=i+1,reward=r) for i,r in enumerate(h))
            for fee in [0.,.00125,.0025]:
                z,_=evaluate(model,Env(nav,f,x,start,end,cfg['risk'],fee)); fees.append(dict(method=variant,seed=seed,fee_per_side=fee,**metrics(z.NAV),cost=z.Cost.sum()))
            print('TEST',variant,seed,m,flush=True)
    tab=pd.DataFrame(rows); tab.to_csv(out/'test_metrics.csv',index=False); curves.to_csv(out/'test_nav.csv'); hist=pd.DataFrame(history); hist.to_csv(out/'training.csv',index=False); pd.DataFrame(fees).to_csv(out/'fee_sensitivity.csv',index=False)
    agg=tab[tab.seed!='-'].groupby('method')[['Return %','Sharpe rf=0','Max drawdown %','cost']].agg(['mean','std']); agg.to_csv(out/'seed_summary.csv'); (out/'run_config.json').write_text(json.dumps(dict(config=cfg,validation_seeds=vs,test_seeds=seeds,train_start=str(nav.index[WARM]),train_end=str(nav.index[c]),test_start=str(nav.index[start]),test_end=str(nav.index[end])),indent=2))
    for data,title,name in [(curves[['Equal-weight buy & hold','Monthly equal-weight','Growth NAV','Income NAV',f'PPO LSTM {seeds[0]}',f'PPO no LSTM {seeds[0]}']],'Held-out NAV, seed 42','test_nav'),(pd.read_csv(out/f'allocations_lstm_{seeds[0]}.csv',index_col=0)[['Growth','Balanced','Income']],'PPO LSTM weights, seed 42','allocations'),(hist.pivot(index='episode',columns=['method','seed'],values='reward'),'Training episode reward','training')]:
        ax=data.plot(figsize=(11,5),title=title); ax.grid(alpha=.2); plt.tight_layout(); plt.savefig(out/f'{name}.png',dpi=140); plt.close()
    print(tab.round(3).to_string(index=False)); print(agg.round(3))
if __name__=='__main__': main()

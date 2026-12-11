"""Research simulation: PPO-Clip with 10-trading-observation decisions and fund NAVs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FUNDS = ['Growth NAV','Balanced NAV','Income NAV']
TARGETS = np.array([[.8,.1,.1],[.1,.8,.1],[.45,.45,.1],[.1,.1,.8]])
START, FEE, SHIFT, HORIZON = 300000., .00125, .30, 10
EQUAL = np.ones(3)/3

def load(path):
    nav = pd.read_excel(path, sheet_name='Daily NAV & Drawdown', usecols=['Date']+FUNDS)
    nav['Date'] = pd.to_datetime(nav.Date)
    nav = nav.set_index('Date').sort_index().astype(float)
    assert nav.index.is_unique and np.isfinite(nav.to_numpy()).all() and (nav>0).all().all()
    tr = nav.index.searchsorted('2021-12-31',side='right')-1
    va = nav.index.searchsorted('2022-12-31',side='right')-1
    ema = nav.ewm(span=6,adjust=False).mean()
    ez = (ema-ema.rolling(15).mean())/ema.rolling(15).std().clip(lower=1e-9)
    macd = nav.ewm(span=12,adjust=False).mean()-nav.ewm(span=26,adjust=False).mean()
    hist = macd-macd.ewm(span=9,adjust=False).mean()
    h = (hist/nav).rolling(6).mean()
    cross = (np.sign(hist).diff()!=0).any(axis=1).to_numpy()
    since = np.zeros(len(nav)); last=0
    for i in range(len(nav)):
        if cross[i]: last=i
        since[i]=i-last
    f = np.column_stack([ez.iloc[:,0],h.iloc[:,0],ez.iloc[:,1],h.iloc[:,1],since])
    mu=f[40:tr+1].mean(0); sd=f[40:tr+1].std(0).clip(1e-8)
    f=np.nan_to_num(np.clip((f-mu)/sd,-10,10))
    return nav, f, tr, va, mu, sd

class Portfolio:
    def __init__(self, nav, features, start, end, gradual=True):
        self.nav=nav; self.f=features; self.start=start; self.end=end; self.gradual=gradual
        self.r=nav.to_numpy()[1:]/nav.to_numpy()[:-1]-1
    def reset(self):
        self.t=self.start; self.v=START; self.w=EQUAL.copy()
        self.rows=[(self.t,self.v,*self.w,0.)]; self.actions=[]
        return self.obs()
    def obs(self):
        return np.r_[self.f[self.t],self.w,np.log(self.v/START)].astype(np.float32)
    def step(self,a):
        t=self.t; end=min(t+HORIZON,self.end); target=TARGETS[a]
        original=self.v*np.dot(self.w,self.nav.iloc[end].to_numpy()/self.nav.iloc[t].to_numpy())
        for d in range(t,end):
            delta=target-self.w; turnover=np.abs(delta).sum()/2
            new=self.w+delta*(min(1,SHIFT/max(turnover,1e-12)) if self.gradual else 1)
            cost=self.v*FEE*np.abs(new-self.w).sum()
            gross=new*(1+self.r[d]); factor=gross.sum()
            self.v=(self.v-cost)*factor; self.w=gross/factor
            self.rows.append((d+1,self.v,*self.w,cost))
        tsf=.5+.5*(t-self.start)/(self.end-self.start)
        reward=(self.v-original)/original*tsf+self.v/1e7
        self.actions.append((t,end,a,reward,original,self.v))
        self.t=end
        return self.obs(),float(reward),end==self.end
    def frame(self):
        df=pd.DataFrame(self.rows,columns=['i','NAV','Growth','Balanced','Income','Cost'])
        df.index=self.nav.index[df.pop('i').to_numpy(int)]
        assert np.allclose(df[['Growth','Balanced','Income']].sum(axis=1),1)
        assert len(df)==self.end-self.start+1
        return df

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(9,100),nn.Tanh(),nn.Linear(100,4))
        self.critic=nn.Sequential(nn.Linear(9,100),nn.Tanh(),nn.Linear(100,1))
    def forward(self,x):
        return Categorical(logits=self.actor(x)),self.critic(x).squeeze(-1)

def train(env, episodes, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    model=ActorCritic(); opt=torch.optim.Adam(model.parameters(),lr=3e-4); history=[]
    for ep in range(episodes):
        s=env.reset(); done=False; ss=[]; aa=[]; ll=[]; vv=[]; rr=[]
        while not done:
            with torch.no_grad():
                dist,v=model(torch.tensor(s)); a=dist.sample(); lp=dist.log_prob(a)
            ss.append(s); aa.append(a.item()); ll.append(lp.item()); vv.append(v.item())
            s,r,done=env.step(a.item()); rr.append(r)
        # Generalized advantage estimation, full episodes terminate at split end.
        adv=np.zeros(len(rr),np.float32); gae=0.; nxt=0.
        for i in reversed(range(len(rr))):
            gae=rr[i]+.99*nxt-vv[i]+.99*.95*gae; adv[i]=gae; nxt=vv[i]
        ret=torch.tensor(adv+np.asarray(vv),dtype=torch.float32)
        A=torch.tensor((adv-adv.mean())/(adv.std()+1e-8)); S=torch.tensor(np.stack(ss)); act=torch.tensor(aa); old=torch.tensor(ll)
        for _ in range(4):
            for b in torch.randperm(len(rr)).split(64):
                dist,v=model(S[b]); ratio=(dist.log_prob(act[b])-old[b]).exp()
                policy=-torch.minimum(ratio*A[b],ratio.clamp(.8,1.2)*A[b]).mean()
                loss=policy+.5*(v-ret[b]).square().mean()-.01*dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
        history.append(sum(rr))
    return model.eval(),history

def evaluate(model,env):
    s=env.reset(); done=False
    while not done:
        with torch.no_grad(): a=int(model.actor(torch.tensor(s)).argmax())
        s,_,done=env.step(a)
    acts=pd.DataFrame(env.actions,columns=['start_i','end_i','action','reward','original_NAV','changed_NAV'])
    for col in ['start_i','end_i']: acts[col.replace('_i','_date')]=env.nav.index[acts.pop(col).to_numpy(int)]
    return env.frame(),acts

def metrics(s):
    r=s.pct_change().dropna(); sd=r.std()
    return {'Final NAV (LKR)':s.iloc[-1], 'Return %':100*(s.iloc[-1]/s.iloc[0]-1),'Volatility %':100*sd*np.sqrt(252),'Max drawdown %':100*(s/s.cummax()-1).min(),'Sharpe rf=0':r.mean()/sd*np.sqrt(252) if sd>0 else np.nan}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx'); p.add_argument('--episodes',type=int,default=60); p.add_argument('--seed',type=int,default=42); p.add_argument('--full',action='store_true'); p.add_argument('--out',type=Path,default=ROOT/'outputs'); args=p.parse_args()
    if args.episodes<1: p.error('--episodes must be positive')
    torch.set_num_threads(1); nav,f,tr,va,mu,sd=load(args.data); gradual=not args.full
    print('Observations:',len(nav),'Train end:',nav.index[tr],'Validation end:',nav.index[va],flush=True)
    model,history=train(Portfolio(nav,f,40,tr,gradual),args.episodes,args.seed)
    val,_=evaluate(model,Portfolio(nav,f,tr+1,va,gradual)); test,actions=evaluate(model,Portfolio(nav,f,va+1,len(nav)-1,gradual))
    base=nav.loc[test.index]/nav.loc[test.index[0]]*START
    curves=base.copy(); curves['Equal-weight buy & hold']=base.mean(axis=1); curves['PPO']=test.NAV
    summary=pd.DataFrame({c:metrics(curves[c]) for c in curves}).T
    summary['Trading cost LKR']=0.; summary.loc['PPO','Trading cost LKR']=test.Cost.sum()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    torch.save({'model_state':model.state_dict(),'feature_mean':mu.tolist(),'feature_std':sd.tolist(),'gradual':gradual,'seed':args.seed},out/'ppo_model.pt')
    summary.to_csv(out/'test_metrics.csv'); curves.to_csv(out/'test_nav.csv'); test.to_csv(out/'daily_allocations.csv'); actions.to_csv(out/'actions.csv',index=False); val.to_csv(out/'validation.csv'); pd.DataFrame({'episode':range(1,len(history)+1),'reward':history}).to_csv(out/'training_rewards.csv',index=False)
    for data,title,name in [(curves,'Held-out portfolio NAV (LKR)','test_nav'),(test[['Growth','Balanced','Income']],'Daily fund weights','allocations'),(pd.Series(history,index=range(1,len(history)+1)),'PPO training reward','training')]:
        ax=data.plot(figsize=(10,5),title=title); ax.grid(alpha=.2); plt.tight_layout(); plt.savefig(out/f'{name}.png',dpi=140); plt.close()
    print('Validation return %:',round(metrics(val.NAV)['Return %'],2)); print(summary.round(3).to_string()); print('Action counts:',actions.action.value_counts().to_dict())
if __name__=='__main__': main()

import json,numpy as np,pandas as pd,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('D:/tw-stock/research/p11_live_eval.py',encoding='utf-8').read())
x=pd.read_pickle('D:/tmp/p10_x.pkl')[['date','sid','r5','r10','r20','liq','tp10_10']];x=x[x.date>='2017']
sc_=pd.read_pickle('D:/tmp/p8_score.pkl');print(sc_.columns.tolist(),len(sc_))
col=[c for c in sc_.columns if c not in('date','sid')];col='score' if 'score' in col else col[-1]
m=x.merge(sc_[['date','sid',col]].rename(columns={col:'s'}),on=['date','sid']);
tx=pd.DataFrame(json.load(open(B+'price_TAIEX.json',encoding='utf-8')));tx=tx.set_index('date')['close'];bear=(tx<tx.rolling(200).mean());print('taiex from',tx.index[0])
def daily(H):
    q=m.dropna(subset=[f'r{H}','s']);g=q.groupby('date')
    a=g[f'r{H}'].mean();h=q[q.s>=80].groupby('date')[f'r{H}'].mean();w=(q[q.s>=80][f'r{H}']<COST).groupby(q[q.s>=80].date).mean()
    rk=pd.DataFrame({'date':q.date,'a':g['s'].rank(),'b':g[f'r{H}'].rank()});ic=rk.groupby('date')[['a','b']].corr().iloc[0::2,1].droplevel(1)
    return pd.DataFrame({'ex':h-a,'hi':h,'lose':w,'ic':ic}).dropna()
def live(H):
    out=[]
    for f in sorted(glob.glob(B+'log_m/*.json')):
        d=os.path.basename(f)[:-5];i=days.index(d)
        if i+H>=len(days):continue
        lg=json.load(open(f));r=[]
        for s,v in lg.items():
            t=trade(s,i,None,H) if v is not None else None
            if t and t!='limit':r.append((v,t[0]+COST))
        r=pd.DataFrame(r,columns=['v','r']);out.append((d,r[r.v>=80].r.mean()-r.r.mean(),r[r.v>=80].r.mean(),(r[r.v>=80].r<COST).mean(),r.rank().corr().iloc[0,1]))
    return pd.DataFrame(out,columns=['d','ex','hi','lose','ic']).set_index('d')
for H in(5,10,20):
    D=daily(H);b=bear.reindex(D.index).fillna(False)
    print(f'\nH={H} hist: ex {D.ex.mean():+.4f} ic {D.ic.mean():+.3f} lose {D.lose.mean():.3f} | bear n={int(b.sum())} ex {D.ex[b].mean():+.4f} ic {D.ic[b].mean():+.3f} lose {D.lose[b].mean():.3f} hi {D.hi[b].mean():+.4f}')
    if H<20:
        L=live(H);n=len(L);R=D.rolling(n).mean().dropna();rb=R[b.reindex(R.index)]
        print(f'live n={n} ex {L.ex.mean():+.4f} hi {L.hi.mean():+.4f} lose {L.lose.mean():.3f} ic {L.ic.mean():+.3f} | hist rolling{n} share as bad: ex {(R.ex<=L.ex.mean()).mean():.3f} ic {(R.ic<=L.ic.mean()).mean():.3f} (bear: ex {(rb.ex<=L.ex.mean()).mean():.3f} ic {(rb.ic<=L.ic.mean()).mean():.3f})')
        y=R[(R.ex<=L.ex.mean())];print('years as bad',y.index.str[:4].value_counts().sort_index().to_dict())
        # what happened over the next 60 trading days after equally bad windows (H20 excess)
o=pd.read_pickle('D:/tmp/p7_oos.pkl');q=x.drop(columns='liq').merge(o,on=['date','sid']);q=q[q.liq>=5e7]
for H in(5,20):
    z=q.dropna(subset=[f'r{H}']);t=z.sort_values('pred',ascending=False).groupby('date').head(10);e=t.groupby('date')[f'r{H}'].mean()-z.groupby('date')[f'r{H}'].mean();b=bear.reindex(e.index).fillna(False)
    print(f'surge top10 H{H} (no TP): ex {e.mean():+.4f}, lose {(t[f"r{H}"]<COST).mean():.3f}, median {t[f"r{H}"].median():+.4f} | bear ex {e[b].mean():+.4f} lose {(t[t.date.map(bear).fillna(False).astype(bool)][f"r{H}"]<COST).mean():.3f}')
    if H==5: print('5-cohort rolling dist of ex pctl 5/50/95',np.round(e.rolling(5).mean().quantile([.05,.5,.95]).values,4))
print('\nPROFILE by score, pooled logs: trailing move before the log day, daily vol, then return after')
C=W['c'];r20=C/C.shift(20)-1;vol=C.pct_change().rolling(20).std();pf=[]
for f in sorted(glob.glob(B+'log_m/*.json')):
    d=os.path.basename(f)[:-5];lg={s:v for s,v in json.load(open(f)).items() if v is not None and s in C}
    pf+=[(d,s,v,r20.loc[d,s],vol.loc[d,s]) for s,v in lg.items()]
pf=pd.DataFrame(pf,columns=['d','s','v','r20','vol']);pf['b']=pd.cut(pf.v,[-1,20,40,60,79.9,100]);print(pf.groupby('b',observed=True)[['r20','vol']].median().round(3))
print('\nSTOP sim: every score>=80 pick, buy next open, 4xATR stop (3-15%), max 20d')
st=[]
for f in sorted(glob.glob(B+'log_m/*.json')):
    d=os.path.basename(f)[:-5];i=days.index(d)
    if i+1>=len(days):continue
    for s,v in json.load(open(f)).items():
        if v is None or v<80 or s not in C:continue
        c,h,l,op=(W[k][s].values for k in 'chlo');t=trade(s,i)
        if not t or t=='limit':continue
        tr=np.nanmax([h[i-13:i+1]-l[i-13:i+1],abs(h[i-13:i+1]-c[i-14:i]),abs(l[i-13:i+1]-c[i-14:i])],0).mean();e=op[i+1];sl=e-min(max(4*tr,.03*e),.15*e)
        r=t[0];hit=0
        for k in range(i+1,len(days)):
            if l[k]<=sl:r=min(sl,op[k])/e-1-COST;hit=1;break
        st.append((d,t[0],r,hit))
st=pd.DataFrame(st,columns=['d','hold','stop','hit']);print(len(st),st[['hold','stop','hit']].mean().round(4).to_dict(),'of those hit: final if held',round(st[st.hit==1].hold.mean(),4),'realised',round(st[st.hit==1].stop.mean(),4));print(st.groupby('d')[['hold','stop','hit']].mean().round(3).to_string())

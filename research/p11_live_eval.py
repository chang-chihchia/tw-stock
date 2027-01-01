import json,glob,os,numpy as np,pandas as pd
B='D:/tmp/p11_data/'
rows=[]
for f in sorted(glob.glob(B+'official/*.json')):
    d=os.path.basename(f)[:-5]
    if not d.startswith('20'):continue
    for s,v in json.load(open(f,encoding='utf-8')).items():
        if len(v)>=4 and v[3]:rows.append((s,d,*v[:4]))
P=pd.DataFrame(rows,columns=['sid','d','o','h','l','c'])
W={k:P.pivot(index='d',columns='sid',values=k).astype(float) for k in 'ohlc'}
days=list(W['c'].index);print('days',days[0],days[-1],len(days),'since 12-04',len([x for x in days if x>'2026-12-04']))
dc=W['c'].pct_change();big=dc.loc['2026-12-04':].abs()>0.105
print('moves>10.5% (corporate action/new listing):',[(s,d,round(dc.loc[d,s],3)) for d in big.index for s in big.columns[big.loc[d]]][:20])
COST=0.00585
def trade(s,i,tp=None,H=20):
    """logged on days[i]; buy next open; mark to latest close or exit"""
    if i+1>=len(days) or s not in W['c']:return None
    C=W['c'][s].values;O=W['o'][s].values;Hh=W['h'][s].values;L=W['l'][s].values
    e=O[i+1]
    if not e>0 or not C[i]>0:return None
    if e/C[i]-1>=.095:return 'limit'
    j=min(i+H,len(days)-1);mx=np.nanmax(Hh[i+1:j+1])/e-1;mn=np.nanmin(L[i+1:j+1])/e-1
    last=C[i+1:j+1];last=last[~np.isnan(last)]
    r=last[-1]/e-1
    if tp:
        for k in range(i+1,j+1):
            if Hh[k]>=e*(1+tp):r=max(tp,O[k]/e-1) if k>i+1 else tp;break
    return r-COST,mx,mn,e/C[i]-1
def grp(sids,i,tp=None):
    t=[trade(s,i,tp) for s in sids];lim=sum(x=='limit' for x in t);t=[x for x in t if x and x!='limit']
    return pd.DataFrame(t,columns=['r','mx','mn','gap']),lim
names={}
print('\n=== SURGE list (site default top10, +20% TP) ===')
allS=[]
for f in sorted(glob.glob(B+'log_s/*.json')):
    d=os.path.basename(f)[:-5];i=days.index(d)
    if i+1>=len(days):continue
    lg=json.load(open(f));el=[(v[0],s) for s,v in lg.items() if (v[1] or 0)*1e4>=5e7]
    top=[s for _,s in sorted(el,key=lambda x:-x[0])[:10]]
    t,lim=grp(top,i,.2);a,_=grp(list(lg),i,.2);q,_=grp([s for _,s in el],i,.2);z=trade('0050',i)
    allS.append((d,t,a,z[0],q));print(d,'buy',days[i+1],'hold',len(days)-1-i,'top',f"{t.r.mean():+.3f}",'win',int((t.r>0).sum()),'/',len(t),'hit20',int((t.mx>=.2).sum()),'lim',lim,'| all',f"{a.r.mean():+.3f}",'liq',f"{q.r.mean():+.3f}",'0050',f"{z[0]:+.3f}",'gap',f"{t.gap.mean():+.3f}",top)
T=pd.concat([x[1] for x in allS]);print('pooled',len(T),T.r.mean(),T.r.median(),(T.r>0).mean(),'hit',(T.mx>=.2).mean(),'dd15',(T.mn<=-.15).mean())
print('\n=== SCORE >=80 ===')
sc=[]
liqm=None
for f in sorted(glob.glob(B+'log_m/*.json')):
    d=os.path.basename(f)[:-5];i=days.index(d)
    if i+1>=len(days):continue
    lg=json.load(open(f));hi=[s for s,v in lg.items() if v is not None and v>=80];lo=[s for s,v in lg.items() if v is not None and v<=20]
    t,lim=grp(hi,i);a,_=grp(list(lg),i);b,_=grp(lo,i);z=trade('0050',i)
    ks=[(v,trade(s,i)) for s,v in lg.items() if v is not None];ks=[(v,x[0]) for v,x in ks if x and x!='limit']
    ic=pd.DataFrame(ks).rank().corr().iloc[0,1]
    sc.append((t.r.mean(),a.r.mean(),b.r.mean(),z[0],ic,(t.r>0).mean(),(a.r>0).mean()));print(d,'buy',days[i+1],'hold',len(days)-1-i,'n',len(t),'hi',f"{t.r.mean():+.3f}",'win',f"{(t.r>0).mean():.2f}",'all',f"{a.r.mean():+.3f}",'win',f"{(a.r>0).mean():.2f}",'low',f"{b.r.mean():+.3f}",'0050',f"{z[0]:+.3f}",'ic',round(ic,3))
print('mean',np.round(np.mean(sc,0),4))
tx=pd.DataFrame(json.load(open(B+'price_TAIEX.json',encoding='utf-8')));tx=tx[tx.date>='2026-11-25'][['date','open','close']];print(tx.to_string(index=False))

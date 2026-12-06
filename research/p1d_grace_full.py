# P1d 全市場檢查（看到網站模型結果後才加做）。需要 /tmp/p1_oos_20.pkl、/tmp/p02b_fdf.pkl、/tmp/hist_off.pkl（見 p1_run.py、p02b_build.py）
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,'pipeline'); import model as M
o=pd.read_pickle('/tmp/p1_oos_20.pkl')[['date','sid','pred']]
o['rk']=o.groupby('date').pred.rank(pct=True)
f=pd.read_pickle('/tmp/p02b_fdf.pkl')[['date','sid','d_ma200','excl60']]
df,ev=pd.read_pickle('/tmp/hist_off.pkl')
b=df[df.sid=='0050'].copy(); b=b[b.c.notna()]; bench=pd.Series((1+b.R.fillna(0)).cumprod().values,index=b.date.values)
st=df[df.sid.str.match(r'^[1-9]\d{3}$')&df.c.notna()][['sid','date','R']]
rows=[]
for sid,g in st.groupby('sid'):
    tr=pd.Series((1+g.R.fillna(0)).cumprod().values,index=g.date.values)
    h=pd.DataFrame(index=tr.index).join(o[o.sid==sid].set_index('date')[['rk']]).join(f[f.sid==sid].set_index('date')[['d_ma200','excl60']])
    rk=h.rk.values; ma=h.d_ma200.values; ex=h.excl60.fillna(True).values; dates=tr.index.values; c=tr.values; n=len(c)
    for bi in range(1,n-61):
        if np.isnan(rk[bi]) or rk[bi]<0.8 or (not np.isnan(rk[bi-1]) and rk[bi-1]>=0.8) or np.isnan(rk[bi-1]) or ex[bi]: continue
        e=bi+60
        for t in range(bi+1,e):
            if np.isnan(rk[t]) or np.isnan(ma[t]): break
            if ma[t]<0 and rk[t]<0.8:
                bs,bt=bench.get(dates[t]),bench.get(dates[e])
                if bs is None or bt is None: break
                hold=c[e]/c[t]-1; sw=bt/bs-1-M.HOLD_SWITCH_COST
                rows.append((sid,dates[t],t-bi,hold,sw,hold-sw)); break
x=pd.DataFrame(rows,columns=['sid','date','d','hold','sw','adv']); x['y']=x.date.str[:4]; yy=x.groupby('y').adv.mean()
res={"n":len(x),"stocks":int(x.sid.nunique()),"adv":float(x.adv.mean()),"adv_med":float(x.adv.median()),"p_hold_better":float((x.adv>0).mean()),
 "hold":float(x.hold.mean()),"sw":float(x.sw.mean()),"hold_p10":float(np.percentile(x.hold,10)),"sw_p10":float(np.percentile(x.sw,10)),
 "years":len(yy),"years_hold_better":int((yy>0).sum()),"by_year":yy.to_dict()}
print(json.dumps(res,indent=1,default=float))
r=json.load(open('research/reports/p1d_grace.json')); r['full_market']=res; json.dump(r,open('research/reports/p1d_grace.json','w'),ensure_ascii=False,indent=1,default=float)

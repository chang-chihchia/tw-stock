import json,glob,os,numpy as np,pandas as pd
B='D:/tmp/p11_data/'
sc=pd.read_pickle('D:/tmp/p8_score.pkl');oo=pd.read_pickle('D:/tmp/p7_oos.pkl');print('oos last',sc.date.max(),oo.date.max())
def lg(k,d):return json.load(open(B+f'{k}/{d}.json'))
for d in sorted(os.path.basename(f)[:-5] for f in glob.glob(B+'log_m/*.json')):
    a=pd.Series({s:v for s,v in lg('log_m',d).items() if v is not None},dtype=float);b=sc[sc.date==d].set_index('sid').score;j=a.index.intersection(b.index)
    msg=f'{d} live n={len(a)} oos n={len(b)} corr={a[j].corr(b[j],method="spearman"):.3f} top80 overlap={len(set(a[a>=80].index)&set(b[b>=80].index))}/{(a>=80).sum()}' if len(j) else f'{d} live n={len(a)} no oos'
    print(msg)
for d in ['2026-12-16']:
    a=pd.Series({s:v[0] for s,v in lg('log_s',d).items()});b=oo[oo.date==d].set_index('sid').pred;j=a.index.intersection(b.index);print('surge',d,len(j),a[j].corr(b[j],method='spearman') if len(j) else None)
x=pd.read_pickle('D:/tmp/p10_x.pkl')[['date','sid','r5','r10','r20','liq']];x=x[x.date>='2017'].merge(sc,on=['date','sid'])
x['m']=x.date.str[:7]
def tab(H):
    q=x.dropna(subset=[f'r{H}']);a=q.groupby('date')[f'r{H}'].mean();h=q[q.score>=80].groupby('date')[f'r{H}'].mean();l=q[q.score<=20].groupby('date')[f'r{H}'].mean()
    rk=pd.DataFrame({'date':q.date,'a':q.groupby('date').score.rank(),'b':q.groupby('date')[f'r{H}'].rank()});ic=rk.groupby('date')[['a','b']].corr().iloc[0::2,1].droplevel(1)
    t=pd.DataFrame({'hi_ex':h-a,'lo_ex':l-a,'all':a,'ic':ic});return t
t=tab(20);t['m']=t.index.str[:7];print('monthly H20, last 14 months\n',t.groupby('m').mean().tail(14).round(4).to_string())
print('yearly H20\n',t.assign(y=t.index.str[:4]).groupby('y')[['hi_ex','lo_ex','all','ic']].mean().round(4).to_string())
mm=t.groupby('m').hi_ex.mean();print('months hi_ex<0:',(mm<0).sum(),'/',len(mm),'worst5',mm.nsmallest(5).round(4).to_dict())
# profile historically
df=pd.read_pickle('D:/tmp/tw_load_all.pkl')[0][['sid','date','R']];df=df[df.date>='2016-11'];df=df.sort_values(['sid','date']);g=df.groupby('sid').R
df['r20']=np.exp(g.transform(lambda r:np.log1p(r.fillna(0).clip(-.5,.5)).rolling(20).sum()))-1;df['vol']=g.transform(lambda r:r.rolling(20).std())
z=sc.merge(df,on=['date','sid']);z['b']=pd.cut(z.score,[-1,20,40,60,79.9,100]);z['y']=z.date.str[:4]
print('hist profile\n',z.groupby('b',observed=True)[['r20','vol']].median().round(3).to_string());hz=z[z.score>=80].groupby('y')[['r20','vol']].median().round(3);print(hz.T.to_string());print('2026 by month hi\n',z[(z.score>=80)&(z.y=='2026')].assign(m=lambda q:q.date.str[:7]).groupby('m')[['r20','vol']].median().round(3).T.to_string())

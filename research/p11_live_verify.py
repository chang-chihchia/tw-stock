import json,glob,os,re
from statistics import mean,median
B='D:/tmp/p11_data/'
O={os.path.basename(f)[:-5]:json.load(open(f,encoding='utf-8')) for f in glob.glob(B+'official/20*.json')};D=sorted(O)
bad=[(d,s,round(O[d][s][3]/O[p][s][3]-1,3)) for p,d in zip(D,D[1:]) if d>'2026-12-04' for s in O[d] if re.match(r'^[1-9]\d{3}$',s) and s in O[p] and O[p][s][3] and O[d][s][3] and abs(O[d][s][3]/O[p][s][3]-1)>.102]
print('common stocks moving >10.2%:',len(bad),bad[:12])
end=O[D[-1]];hi=[];al=[];z=[];allpicks=[]
for f in sorted(glob.glob(B+'log_m/*.json')):
    d=os.path.basename(f)[:-5];i=D.index(d)
    if i+1>=len(D):continue
    n=O[D[i+1]];r={}
    for s,v in json.load(open(f)).items():
        if v is None or s not in n or s not in O[d] or s not in end or not n[s][0] or not end[s][3]:continue
        if n[s][0]/O[d][s][3]-1>=.095:continue
        r[s]=(v,end[s][3]/n[s][0]-1-.00585)
    h=[x for v,x in r.values() if v>=80];hi.append(mean(h));al.append(mean(x for v,x in r.values()));z.append(end['0050'][3]/n['0050'][0]-1-.00585);allpicks+=h
print('score>=80',round(mean(hi),4),'all',round(mean(al),4),'0050',round(mean(z),4),'beats all',sum(a>b for a,b in zip(hi,al)),'beats 0050',sum(a>b for a,b in zip(hi,z)),'positive',sum(a>0 for a in hi),'/',len(hi),'pick win',round(mean(x>0 for x in allpicks),3),'median',round(median(allpicks),4))
g=[];
for f in sorted(glob.glob(B+'log_s/*.json')):
    d=os.path.basename(f)[:-5];i=D.index(d)
    if i+1>=len(D):continue
    lg=json.load(open(f));top=sorted([s for s,v in lg.items() if (v[1] or 0)>=5000],key=lambda s:-lg[s][0])[:10];q=[]
    for s in top:
        e=O[D[i+1]][s][0];r=end[s][3]/e-1
        for k in D[i+1:]:
            if O[k][s][1]>=e*1.2:r=.2 if k==D[i+1] else max(.2,O[k][s][0]/e-1);break
        q.append(r-.00585)
    g.append(mean(q))
print('surge',round(mean(g),4),[round(x,3) for x in g]);print('2330 sample',O['2026-12-07']['2330'],end['2330'])

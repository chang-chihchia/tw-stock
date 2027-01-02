"""P13 事後補充（懷疑派要求；不影響判定）：資料缺口對噴出名單的影響、0050 同期間年化
  python research/p13_extra.py <raw 資料夾>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p13_panel_tests as T
M = T.M
B = sys.argv[1]
p = pd.DataFrame(json.load(open(B + "/price_0050.json", encoding="utf-8"))).sort_values("date").set_index("date")["close"]
dv = {x["date"]: x["stock_and_cache_dividend"] for x in json.load(open(B + "/div_0050.json", encoding="utf-8"))}
r = (p + pd.Series(dv).reindex(p.index).fillna(0)) / p.shift(1)
sp = r[(r < 0.6)]
print("0050 分割日", sp.round(3).to_dict())
r[sp.index] *= (1 / sp).round()
for a, b in (("2017-01-03", "2026-10-30"), ("2017-01-03", "2026-12-31")):
    q = r[(r.index > a) & (r.index <= b)].cumprod()
    print(a, b, "0050 含息年化", round(q.iloc[-1] ** (245 / len(q)) - 1, 4), "最大回撤", round((q / q.cummax() - 1).min(), 4))
f = pd.read_pickle(T.T + "p13_feat.pkl")
f = f[~f["excl"]]
f["tg"] = f.groupby("date")["maxg"].rank(pct=True) - 0.5
tr = f[f["maxg"].notna() & (f["lend"] <= "2026-12-04")]
m = M._model().fit(tr[T.OLD], tr["tg"])
te = f[(f["date"] >= "2026-12-07") & (f["liq"] >= 5e7)].copy()
del f, tr
for n, c in (("ok", T.OLD), ("hole", [T.HC.get(k, k) for k in T.OLD])):
    X = te[c].copy(); X.columns = T.OLD
    te[n] = m.predict(X)
for d, g in te.groupby("date"):
    print(d, "相關", round(g["ok"].corr(g["hole"], method="spearman"), 4), "前 10 相同", len(set(g.nlargest(10, "ok")["sid"]) & set(g.nlargest(10, "hole")["sid"])))

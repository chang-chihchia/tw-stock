"""P13 事後補充（不判定）：噴出前 10 名裡，綜合分數 ≥ 80 和 < 80 的股票，歷史表現有沒有差？
  規則同 p13：成交 ≥ 5,000 萬、隔天開盤買、+20% 停利或第 20 天賣、含成本滑價，2017-01～2026-10，1.4 版（本益比修正後）"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p13_panel_tests as T, p12_falling_knife as P
M = T.M
P.DEV = T.T + "p13_all.pkl"
f = pd.read_pickle(T.T + "p13_feat.pkl")[["date", "sid", "liq"]]
f = f[(f["liq"] >= 5e7) & (f["date"] <= T.END)]
for t in ("score", "surge"):
    f = f.merge(pd.read_pickle(T.T + f"p13_{t}_new.pkl").rename(columns={"pred": t}), on=["date", "sid"])
f = f.merge(P.labels(), on=["date", "sid"]).dropna(subset=["hold"])
f = f[f["gap"] < P.LIMIT]
c = M.COST_ROUND + 2 * np.where(f["liq"] >= 1e8, 0.001, 0.002)
f["nt"], f["nh"] = f["tp"] - c, f["hold"] - c
t = f.sort_values(["date", "surge", "sid"], ascending=[True, False, True]).groupby("date").head(10).copy()
t["hi"] = t["score"] >= 80
for n, g in (("噴出前10 分數>=80", t[t["hi"]]), ("噴出前10 分數<80", t[~t["hi"]]), ("  其中 60~79", t[t["score"].between(60, 79.999)]), ("  其中 <40", t[t["score"] < 40]),
             ("全部股票", f), ("分數>=80 全部", f[f["score"] >= 80])):
    print(n, len(g), "占前10", round(len(g) / len(t), 3), "碰到+20%", round(g["hit"].mean(), 3), "每筆淨", round(g["nt"].mean(), 4), "抱滿20天", round(g["nh"].mean(), 4), "虧>15%", round((g["nt"] < -.15).mean(), 3))
a = t[t["hi"]].groupby("date")["nt"].mean(); b = t[~t["hi"]].groupby("date")["nt"].mean(); d = (a - b).dropna()
print("同一天 >=80 減 <80", len(d), round(d.mean(), 4), P.boot(d.values, d.index.str[:7]), "較好年數", int((d.groupby(d.index.str[:4]).mean() > 0).sum()))

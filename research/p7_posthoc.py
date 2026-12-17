# 事後：B 假設收盤漲停也買得到（上限的上限）；以及前 10 檔中當天收盤漲停的檔，隔天開盤平均跳空多少
"""P7 事後（看完主要結果才加做，不列入判定）：執行方式同 p7_gap.py eval，需要 $TW_TMP/p7_oos.pkl"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "pipeline"))
import p7_gap as P, model as M
lab = P._labels(); o = pd.read_pickle(P.OOS)
x = o.merge(lab, on=["date","sid"]).dropna(subset=["tpA","tpB","gap","dchg"]).sort_values(["date","pred"], ascending=[True,False])
x = x[x["liq"] >= M.SURGE_LIQ]
days = {d: g for d, g in x.groupby("date") if len(g) >= 30}; dates = sorted(days)
top = pd.concat([days[d].head(10) for d in dates])
c = M.COST_ROUND
res = {}
for k, f in {"B_fill": lambda g: (g["tpB"] - c).mean(),
             "A_real": lambda g: np.where(g["gap"] >= P.LIMIT, 0, g["tpA"] - c).mean()}.items():
    res[k] = P.port({d: float(f(days[d].head(10))) for d in dates}, dates)
lim = top["dchg"] >= P.LIMIT
res["closelimit_next_gap_mean"] = float(top.loc[lim, "gap"].mean())
res["closelimit_next_openlimit"] = float((top.loc[lim, "gap"] >= P.LIMIT).mean())
res["other_next_gap_mean"] = float(top.loc[~lim, "gap"].mean())
res["closelimit_tpA_mean"] = float(top.loc[lim, "tpA"].mean()); res["other_tpA_mean"] = float(top.loc[~lim, "tpA"].mean())
print(json.dumps(res, indent=1))
json.dump(res, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "reports", "p7_gap_posthoc.json"),"w"), indent=1)

"""P13 事後補充（不判定）：網站文字要用的同口徑數字
  成交 ≥ 5,000 萬、隔天開盤買（開盤漲停放現金）、含成本滑價、名單日 2017-01～2026-10、1.4 版模型
  1. 噴出前 10：中途曾跌超過 15% 的比例、分段年化；2. 分數前 10：全部 vs 只挑年線上的；3. 同期 0050"""
import json, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p13_panel_tests as T, p12_falling_knife as P
M, D = T.M, T.T
P.DEV = D + "p13_all.pkl"
f = pd.read_pickle(D + "p13_feat.pkl")[["date", "sid", "liq", "d_ma200"]]
f = f[(f["liq"] >= 5e7) & (f["date"] >= "2017-01-01") & (f["date"] <= T.END)]
for t in ("score", "surge"):
    f = f.merge(pd.read_pickle(D + f"p13_{t}_new.pkl").rename(columns={"pred": t}), on=["date", "sid"])
f = f.merge(P.labels(), on=["date", "sid"]).dropna(subset=["hold"]).reset_index(drop=True)
c = M.COST_ROUND + 2 * np.where(f["liq"] >= 1e8, 0.001, 0.002)
f["nt"], f["nh"], f["buy"] = f["tp"] - c, f["hold"] - c, f["gap"] < P.LIMIT


def top(x, col, ret):
    t = x.sort_values(["date", col, "sid"], ascending=[True, False, True]).groupby("date").head(10)
    return t, (t[ret].where(t["buy"], 0.0).groupby(t["date"]).sum() / 10).reindex(sorted(f["date"].unique())).fillna(0)


r0 = pd.DataFrame(json.load(open(D + "p11_data/price_0050.json", encoding="utf-8"))).sort_values("date").set_index("date")["close"]
dv = {x["date"]: x["stock_and_cache_dividend"] for x in json.load(open(sys.argv[1] + "/div_0050.json", encoding="utf-8"))}
g = (r0 + pd.Series(dv).reindex(r0.index).fillna(0)) / r0.shift(1)
s = g[g < 0.6]; g[s.index] *= (1 / s).round()
ST, SL = top(f, "surge", "nt"); AT, AL = top(f, "score", "nh"); BT, BL = top(f[f["d_ma200"] >= 0], "score", "nh"); CT, CL = top(f[f["d_ma200"] < 0], "score", "nh")
for n, t, l in (("噴出前10", ST, SL), ("分數前10", AT, AL), ("分數前10 只挑年線上", BT, BL), ("分數前10 只挑年線下", CT, CL)):
    z = P.port(l, list(l.index)); print(n, "每筆", round(l.mean(), 4), "碰+20%", round(t["hit"].mean(), 3), {k: round(v, 3) for k, v in z.items()})
d = BL - AL; y = d.groupby(d.index.str[:4]).mean(); print("年線上 − 全部", round(d.mean(), 4), P.boot(d.values, d.index.str[:7]), "較好年數", int((y > 0).sum()), y.round(4).to_dict())
print("分數前10 在年線下的比例", round((AT["d_ma200"] < 0).mean(), 3), "全部股票碰+20%", round(f["hit"].mean(), 3))
for a, b in (("2017", "2020"), ("2021", "2023"), ("2024", "2026"), ("2017", "2026")):
    i = [x for x in SL.index if a <= x[:4] <= b]; q = g[(g.index > i[0]) & (g.index <= i[-1])].cumprod()
    print(a, b, "噴出", round(P.port(SL[i], i)["cagr_med"], 3), "分數", round(P.port(AL[i], i)["cagr_med"], 3), "0050", round(q.iloc[-1] ** (245 / len(q)) - 1, 3), "0050 回撤", round((q / q.cummax() - 1).min(), 3))
with open(D + "p13_all.pkl", "rb") as fh:
    a = pickle.load(fh)[0]
k = set(ST["sid"]); a = a[a["sid"].isin(k) & a["c"].notna()][["sid", "date", "o", "l", "c", "R"]].sort_values(["sid", "date"]); out = []
for sid, x in a.groupby("sid"):
    w = ST[ST["sid"] == sid]["date"]; ds = x["date"].values; tr = np.cumprod(1 + x["R"].fillna(0).values); q = tr / x["c"].values; lo, op = x["l"].values * q, x["o"].values * q; pos = {v: i for i, v in enumerate(ds)}
    for v in w:
        i = pos[v]
        if i + 1 < len(ds):
            out.append(np.nanmin(lo[i + 1:i + 21]) / op[i + 1] - 1)
out = np.array(out); print("噴出前10 20天內曾跌超過15%", round(np.nanmean(out <= -.15), 3), "跌超過20%", round(np.nanmean(out <= -.2), 3))

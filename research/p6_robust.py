"""P6 穩健性（事後加做，不列入及格判定；結果好到要先排除「其實買不到／成本吃光」）：
  1. 流動性：只挑前 20 日平均成交 ≥ 5,000 萬、≥ 1 億的股票
  2. 滑價：每次進出各多扣 0.3%、0.5%（小型股開盤買、停利賣的實際成本）
  3. 漲停買不到：隔天開盤 ≥ 前一天收盤 +9.5% 的，當作買不到，改挑下一檔
  4. 分段：2017–2020、2021–2023、2024–2026 各自的年化
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M
lab = pd.read_pickle("/tmp/p6_labels.pkl")
new = pd.read_pickle("/tmp/p6_oos.pkl").rename(columns={"pred": "s"})
f = pd.read_pickle("/tmp/p02b_fdf.pkl")[["date", "sid", "liq"]]
df, _ = pd.read_pickle("/tmp/hist_off.pkl")
df = df[df["c"].notna()][["sid", "date", "o", "c"]].sort_values(["sid", "date"])
df["gap_next"] = df.groupby("sid")["o"].shift(-1) / df["c"] - 1          # 隔天開盤相對今天收盤（未還原，看漲停）
x = new.merge(lab, on=["date", "sid"]).merge(f, on=["date", "sid"], how="left").merge(df[["sid", "date", "gap_next"]], on=["sid", "date"], how="left")
x = x.dropna(subset=["tp20"])
by_all = {d: g for d, g in x.groupby("date")}
dates = sorted(by_all)

def run(liq=0, slip=0.0, nolimit=False, d0="0", d1="9", top=10, step=20):
    out = []
    for k in range(step):
        p, curve = 1.0, []
        for d in dates[k::step]:
            if not (d0 <= d <= d1): continue
            g = by_all[d]
            if liq: g = g[g["liq"] >= liq]
            if nolimit: g = g[~(g["gap_next"] >= 0.095)]
            if len(g) < 30: continue
            r = g.nlargest(top, "s")["tp20"].mean() - M.COST_ROUND - 2 * slip
            p *= 1 + r; curve.append(p)
        yrs = len(curve) * step / 245; c = np.array(curve)
        out.append((c[-1] ** (1 / yrs) - 1, float((c / np.maximum.accumulate(c) - 1).min())))
    a = np.array(out)
    return {"cagr_med": round(float(np.median(a[:, 0])), 3), "cagr_lo": round(float(a[:, 0].min()), 3), "mdd_med": round(float(np.median(a[:, 1])), 3), "mdd_worst": round(float(a[:, 1].min()), 3)}

res = {}
for name, kw in [("base", {}), ("liq5000w", {"liq": 5e7}), ("liq1e8", {"liq": 1e8}), ("slip0.3", {"slip": 0.003}), ("slip0.5", {"slip": 0.005}),
                 ("no_limitup", {"nolimit": True}), ("liq5000w+slip0.3+nolimit", {"liq": 5e7, "slip": 0.003, "nolimit": True}),
                 ("2017-2020", {"d0": "2017", "d1": "2020-12-31"}), ("2021-2023", {"d0": "2021", "d1": "2023-12-31"}), ("2024-2026", {"d0": "2024", "d1": "2026-12-31"})]:
    res[name] = run(**kw); print(name, res[name])
# 0050 分段
R, _ = pd.read_pickle("/tmp/p3_wide.pkl"); b = R["0050"].fillna(0)
for a_, b_ in (("2017", "2020-12-31"), ("2021", "2023-12-31"), ("2024", "2026-12-04")):
    bb = b[(b.index >= a_) & (b.index <= b_)]; eq = np.cumprod(1 + bb.values)
    res[f"0050_{a_}"] = round(float(eq[-1] ** (245 / len(bb)) - 1), 3); print("0050", a_, res[f"0050_{a_}"])
top = x[x.groupby("date")["s"].rank(ascending=False, method="first") <= 10]
res["picks_liq_median"] = float(top["liq"].median()); res["picks_limitup_next_open"] = float((top["gap_next"] >= 0.095).mean())
print("picks liq median", res["picks_liq_median"] / 1e8, "億; share limit-up next open", res["picks_limitup_next_open"])
json.dump(res, open(os.path.join(HERE, "reports", "p6_robust.json"), "w"), ensure_ascii=False, indent=1)

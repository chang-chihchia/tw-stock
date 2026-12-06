"""P1d：持股買進後 60 天內，碰到「年線下、分數低於 80」（持股健檢的『出場換股』）時，該不該照規則換掉？

情境：分數升進前 20%（80 分以上）那天買進（第 b 天）。第 t 天（b < t < b+60）第一次落入「出場換股」狀況。
比較：
  A. 照規則在 t 賣掉、改買 0050，到 b+60（換股扣 0.45%）
  B. 續抱到 b+60
差＝B−A。另外對照：買進已超過 60 天才落入同一個狀況（原本的規則：之後 60 天續抱 vs 換 0050）。
判定（事先定）：B 平均較好、而且 ≥ 2/3 的年份 B 較好，才把「60 天內不提醒換股」放進持股健檢。
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import engine as E, model as M

o = pd.read_pickle("/tmp/p1b_site_oos.pkl")
b0, _ = E.clean_and_check("0050")
bench = pd.Series(b0["close"].values, index=b0["date"].values)
o["rk"] = o.groupby("date")["pred"].rank(pct=True)
rows = []
for sid, g in o.groupby("sid"):
    p, _ = E.clean_and_check(sid)
    c = pd.Series(p["close"].values, index=p["date"].values)
    ma = c.rolling(200).mean()
    ex = pd.Series(p["exclude"].values, index=p["date"].values)
    g = g.set_index("date").reindex(c.index)
    rk = g["rk"].values
    dates = c.index.values
    n = len(c)
    hi = rk >= 0.8
    for b in range(1, n - 61):
        if not (hi[b] and not hi[b - 1]) or np.isnan(rk[b]):
            continue
        if ex.values[b:b + 61].any() or np.isnan(ma.values[b]):
            continue
        e = b + 60
        for t in range(b + 1, e):
            if np.isnan(rk[t]):
                break
            if c.values[t] < ma.values[t] and rk[t] < 0.8:
                bs, bt = bench.get(dates[t]), bench.get(dates[e])
                if bs is None or bt is None:
                    break
                hold = c.values[e] / c.values[t] - 1
                sw = bt / bs - 1 - M.HOLD_SWITCH_COST
                rows.append({"sid": sid, "date": dates[t], "d": t - b, "hold": hold, "sw": sw, "adv": hold - sw})
                break
x = pd.DataFrame(rows)
x["y"] = x["date"].str[:4]
yy = x.groupby("y")["adv"].mean()
res = {"n": int(len(x)), "stocks": int(x["sid"].nunique()), "adv": float(x["adv"].mean()), "adv_med": float(x["adv"].median()),
       "p_hold_better": float((x["adv"] > 0).mean()), "hold": float(x["hold"].mean()), "sw": float(x["sw"].mean()),
       "hold_p10": float(np.percentile(x["hold"], 10)), "sw_p10": float(np.percentile(x["sw"], 10)),
       "years": int(len(yy)), "years_hold_better": int((yy > 0).sum()), "by_year": yy.to_dict(),
       "days_since_buy_med": float(x["d"].median())}
res["adopt"] = bool(res["adv"] > 0 and res["years_hold_better"] >= 2 / 3 * res["years"])
json.dump(res, open(os.path.join(HERE, "reports", "p1d_grace.json"), "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))

"""P5：大盤急跌或跌破年線時，「先不買／只買一半」能不能減少虧損（2026-12-16）。

  python3 research/p5_regime.py   → research/reports/p5_regime.json

背景：使用者 12/2～12/4 照分數買進，剛好遇到大盤急跌（0050 兩週跌 11～13%），連續停損。
問題：網站的買進建議要不要加上大盤狀況？

資料：P0-2c 全市場模型的樣本外預測，分數用網站現在的「近 5 日平均」（P4）。
組合：PROTOCOL 的前 10 名組合（每 20 個交易日換股、扣來回成本，20 種起始日）。
大盤狀況（換股那天，用當天收盤以前的資料）：
  急跌＝大盤近 20 個交易日跌超過 5%；年線下＝大盤在 200 日均線下。

比較的做法（看結果前寫下）：
  base  一直買前 10 名
  V1    急跌時，這 20 天放現金
  V2    年線下時，這 20 天放現金
  V3    急跌或年線下時，只買一半（另一半放現金）

事先定好的採用標準（每一種做法都跟 base 比）：
  1. 最大回撤（20 種起始日的中位數）至少改善 3 個百分點
  2. 年化報酬（中位數）不能比 base 低超過 1 個百分點
  3. 最差起始日的最大回撤不能變差
  三項都通過才算有效；有好幾種通過時，選回撤改善最多的。都沒通過 → 網站不加大盤規則，只把過去急跌時高分股的實際表現寫出來。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M  # noqa: E402


def sim(by, dates, mode, reg, top=10, step=20):
    out = []
    for k in range(step):
        port, prev, curve, inv_days = 1.0, set(), [], 0
        for d in dates[k::step]:
            g = by[d]
            if len(g) < 30:
                continue
            crash, below = reg.get(d, (False, False))
            w = 1.0
            if mode == "V1" and crash:
                w = 0.0
            elif mode == "V2" and below:
                w = 0.0
            elif mode == "V3" and (crash or below):
                w = 0.5
            pick = set(g.nlargest(top, "pred")["sid"]) if w > 0 else set()
            r = 0.0
            if pick:
                new = len(pick - prev) / top if prev else 1.0
                r = w * (g[g["sid"].isin(pick)]["fwd"].mean() - new * M.COST_ROUND)
                inv_days += 1
            prev = pick
            port *= 1 + r
            curve.append(port)
        yrs = len(curve) * step / 245
        c = np.array(curve)
        out.append((c[-1] ** (1 / yrs) - 1, float((c / np.maximum.accumulate(c) - 1).min()), inv_days / max(1, len(curve))))
    a = np.array(out)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min()), "invested": float(np.median(a[:, 2]))}


def main():
    o = pd.read_pickle("/tmp/p02c_oos_full.pkl")[["date", "sid", "pred", "fwd"]]
    o = M.smooth(o).dropna(subset=["fwd"])
    f = pd.read_pickle("/tmp/p02b_fdf.pkl")[["date", "mkt_ma200", "mkt_r20"]].dropna().drop_duplicates("date").set_index("date")
    reg = {d: (bool(r.mkt_r20 < -0.05), bool(r.mkt_ma200 < 0)) for d, r in f.iterrows()}
    by = {d: g for d, g in o.groupby("date")}
    dates = sorted(by)
    res = {m: sim(by, dates, m, reg) for m in ("base", "V1", "V2", "V3")}
    b = res["base"]
    for m in ("V1", "V2", "V3"):
        r = res[m]
        r["mdd_gain"] = r["mdd_med"] - b["mdd_med"]
        r["cagr_diff"] = r["cagr_med"] - b["cagr_med"]
        r["worst_diff"] = r["mdd_worst"] - b["mdd_worst"]
        r["pass"] = bool(r["mdd_gain"] >= 0.03 and r["cagr_diff"] >= -0.01 and r["worst_diff"] >= 0)
    ok = [m for m in ("V1", "V2", "V3") if res[m]["pass"]]
    res["chosen"] = max(ok, key=lambda m: res[m]["mdd_gain"]) if ok else None
    # 參考：急跌那天買進前 20% 高分股，之後 20 天的結果（單一股票）
    o["rk"] = o.groupby("date")["pred"].rank(pct=True)
    o["crash"] = o["date"].map(lambda d: reg.get(d, (False, False))[0])
    hi = o[o["rk"] >= 0.8]
    res["single_high_in_crash"] = {"n_days": int(o[o["crash"]]["date"].nunique()),
                                   "mean": float(hi[hi["crash"]]["fwd"].mean()), "p10": float(hi[hi["crash"]]["fwd"].quantile(.1)),
                                   "win": float((hi[hi["crash"]]["fwd"] > 0).mean()),
                                   "mean_normal": float(hi[~hi["crash"]]["fwd"].mean()), "win_normal": float((hi[~hi["crash"]]["fwd"] > 0).mean())}
    json.dump(res, open(os.path.join(HERE, "reports", "p5_regime.json"), "w"), ensure_ascii=False, indent=1)
    for m in ("base", "V1", "V2", "V3"):
        r = res[m]
        print(f"{m:4s} 年化 {r['cagr_med']*100:6.2f}%（{r['cagr_lo']*100:.1f}～{r['cagr_hi']*100:.1f}） 回撤中位 {r['mdd_med']*100:6.2f}% 最差 {r['mdd_worst']*100:6.2f}% "
              f"投入比例 {r['invested']*100:4.0f}% " + ("" if m == "base" else f"Δ回撤 {r['mdd_gain']*100:+.2f} Δ年化 {r['cagr_diff']*100:+.2f} Δ最差 {r['worst_diff']*100:+.2f} pass={r['pass']}"))
    print("chosen", res["chosen"]); print(res["single_high_in_crash"])


if __name__ == "__main__":
    main()

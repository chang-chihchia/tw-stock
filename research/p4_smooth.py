"""P4：網站分數改用「近 5 日平均」會不會變差（2026-12-10）。

  python3 research/p4_smooth.py   → research/reports/p4_smooth.json、終端輸出 Markdown 表

背景：使用者發現分數每天跳動，總覽的「升到／掉出 80」一直出現，不知道該怎麼判斷。
A＝單日分數（網站現在用的：當天全市場百分位）；B＝同一檔最近 5 個交易日分數的平均（不足 5 天就用有的天數）。
模型、資料、樣本完全一樣（P0-2c 全市場模型的樣本外預測），只換「顯示哪個分數」。

事先定好的判定（PROTOCOL v2，看結果前寫下）：
  這是「使用體驗修正」，用非劣性規則：
  1. IC 差值（B−A）的 95% 信賴區間下限 ≥ −0.010（月區塊 bootstrap）
  2. 前 10 名組合最大回撤（20 種起始日中位數）惡化不超過 3 個百分點；最差起始日惡化 > 5pp 要說明
  另外兩個目標（也要達到才採用）：
  3. 穩定度：隔天分數跟今天的相關 ≥ 0.98（A 約 0.94）
  4. 總覽的變化提示減少一半以上：A＝單日分數跨過 80；B＝5 日平均從 75 以下升到 80 以上、或從 85 以上掉到 80 以下（緩衝區）
  輔助（不列入判定）：60 日報酬的 IC（網站建議抱約 3 個月）、分數最高 20% 贏平均多少。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare as C  # noqa: E402


def crossings_raw(s):
    a = s.values
    return int(((a[1:] >= 80) != (a[:-1] >= 80)).sum())


def crossings_hyst(s):
    """緩衝區：在 80 以上的狀態要掉到 80 以下、而且之前在 85 以上才算掉出；升到 80 以上要之前在 75 以下"""
    n, state, lo, hi = 0, None, None, None
    for v in s.values:
        if state is None:
            state = v >= 80
            lo = hi = v
            continue
        lo, hi = min(lo, v), max(hi, v)
        if not state and v >= 80 and lo < 75:
            n, state, lo, hi = n + 1, True, v, v
        elif state and v < 80 and hi >= 85:
            n, state, lo, hi = n + 1, False, v, v
        elif not state and v >= 80:          # 在 75～80 之間晃上來：不算變化，但狀態改成 80 以上
            state, lo, hi = True, v, v
        elif state and v < 80:
            state, lo, hi = False, v, v
    return n


def main():
    o = pd.read_pickle("/tmp/p02c_oos_full.pkl")[["date", "sid", "pred", "fwd", "kind", "excl"]]
    o = o.sort_values(["sid", "date"]).reset_index(drop=True)
    o["sc"] = o.groupby("date")["pred"].rank(pct=True) * 100
    o["m5"] = o.groupby("sid")["sc"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    A = o[["date", "sid", "pred", "fwd", "kind", "excl"]].copy()
    B = A.copy()
    B["pred"] = o["m5"].values
    r = C.paired(A, B, "單日分數", "近 5 日平均", step=20, block="M")
    ok, why = C.verdict(r, kind="fix")
    g = o.groupby("sid")
    stab = {"A": float(o["sc"].corr(g["sc"].shift(1))), "B": float(o["m5"].corr(g["m5"].shift(1)))}
    # 變化提示：每 100 檔股票、每個交易日平均出現幾次
    days = o["date"].nunique()
    ca = sum(crossings_raw(s) for _, s in g["sc"])
    # B 的 80 用 5 日平均的「當天全市場百分位」：先把平均分數換回當天排名，跟網站顯示一致
    o["m5r"] = o.groupby("date")["m5"].rank(pct=True) * 100
    cb = sum(crossings_hyst(s) for _, s in o.groupby("sid")["m5r"])
    per = lambda c: c / o.groupby("date").size().mean() / days * 100
    alerts = {"A_per100_per_day": per(ca), "B_per100_per_day": per(cb), "reduction": 1 - cb / ca}
    # 輔助：60 日
    f = pd.read_pickle("/tmp/p02b_fdf.pkl")[["date", "sid", "fwd60", "excl60"]]
    x = o.merge(f, on=["date", "sid"], how="left")
    x = x[x["fwd60"].notna() & ~x["excl60"].fillna(True).astype(bool)]
    ic60 = {}
    for c in ("sc", "m5r"):
        d = x.groupby("date").apply(lambda t: t[c].corr(t["fwd60"], method="spearman"))
        q = x.groupby("date").apply(lambda t: t.loc[t[c] >= 80, "fwd60"].mean() - t["fwd60"].mean())
        ic60[c] = {"ic": float(d.mean()), "q5": float(q.mean())}
    res = {"paired": {k: v for k, v in r.items() if k != "names"}, "verdict": [ok, why], "stability": stab, "alerts": alerts,
           "h60": ic60, "pass": bool(ok and stab["B"] >= 0.98 and alerts["reduction"] >= 0.5)}
    json.dump(res, open(os.path.join(HERE, "reports", "p4_smooth.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(C.fmt(r, kind="fix"))
    print("verdict", ok, why)
    print("stability", stab)
    print("alerts", alerts)
    print("h60", ic60)
    print("PASS", res["pass"])


if __name__ == "__main__":
    main()

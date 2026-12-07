"""P2：持股健檢規則在全市場重驗。

  python3 research/p2_hold_market.py     → research/reports/p2_hold_market.json

背景：網站的分數已經換成全市場模型（P0-2c），但持股健檢的 6 種狀況、各自的建議（續抱／換股／差不多）
和卡片上的統計，都還是用自選股 119 檔回測的。P1d 的經驗是：119 檔通過的規則，到全市場可能不成立。

資料：全市場模型（P0-2c full，網站目前用的）樣本外分數 2017～；60 日報酬用市場日曆、含息、
下市＝最後一次成交後當現金（不會因為下市而被丟掉，避免倖存者偏差）；期間有特殊事件的排除（excl60）。

狀況分組（跟網站完全一樣）：rk＝當天分數百分位，up＝收盤在 200 日均線上，dd＝離一年（252 交易日）最高收盤
  switch    年線下、dd > −40%、rk < 0.8          網站建議：出場換股
  deep_hi   年線下、dd ≤ −40%、rk ≥ 0.5          網站建議：續抱
  deep      年線下、dd ≤ −40%、rk < 0.5          網站建議：差不多（續抱或減碼）
  hi_below  年線下、dd > −40%、rk ≥ 0.8          網站建議：續抱，守停損
  hold      年線上、rk < 0.8                      網站建議：續抱
  hold_hi   年線上、rk ≥ 0.8                      網站建議：續抱

比較：adv＝續抱 60 個交易日的報酬 −（同期 0050 含息報酬 − 換股成本 0.45%）。
另外報告「換成當天分數前 20% 的股票（等權重，成本 0.585%）」當參考，不列入判定。

事先定好的判定（看結果前寫下）：每一種狀況，用「每天的平均 adv」：
  續抱較好：季區塊 bootstrap 95% 信賴區間下限 > 0，或 10 年中 ≥ 7 年平均 adv > 0（且整體平均 > 0）
  換股較好：信賴區間上限 < 0，或 ≥ 7 年平均 adv < 0（且整體平均 < 0）
  其他：差不多
結論跟網站目前的建議一致 → 沿用，只把卡片上的數字換成全市場；不一致 → 依結果改建議（另外提出，不在這支程式改）。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import compare as C  # noqa: E402
import model as M  # noqa: E402

COST_ETF = M.HOLD_SWITCH_COST
COST_STK = 0.001425 * 2 + 0.003
EXPECT = {"switch": "換股較好", "deep_hi": "續抱較好", "deep": "差不多", "hi_below": "續抱較好", "hold": "續抱較好", "hold_hi": "續抱較好"}


def dd_and_bench():
    cache = "/tmp/p2_dd.pkl"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    df, _ = pd.read_pickle("/tmp/hist_off.pkl")
    df = df[df["c"].notna()][["sid", "date", "R"]]
    b = df[df["sid"] == "0050"]
    bench = pd.Series(np.cumprod(1 + b["R"].fillna(0).values), index=b["date"].values)
    st = df[df["sid"].str.match(r"^[1-9]\d{3}$")]
    del df
    parts = []
    for sid, g in st.groupby("sid", sort=False):
        tr = pd.Series(np.cumprod(1 + g["R"].fillna(0).values))
        dd = tr / tr.rolling(252, min_periods=120).max() - 1
        parts.append(pd.DataFrame({"sid": sid, "date": g["date"].values, "dd": dd.values.astype("float32")}))
    out = (pd.concat(parts, ignore_index=True), bench)
    pd.to_pickle(out, cache)
    return out


def main():
    ddt, bench = dd_and_bench()
    o = pd.read_pickle("/tmp/p02c_oos_full.pkl")[["date", "sid", "pred"]]
    o["rk"] = o.groupby("date")["pred"].rank(pct=True)
    f = pd.read_pickle("/tmp/p02b_fdf.pkl")[["date", "sid", "d_ma200", "fwd60", "lend60", "kind60", "excl60", "liq"]]
    x = o.merge(f, on=["date", "sid"], how="left").merge(ddt, on=["date", "sid"], how="left")
    del f, ddt
    n0 = len(x)
    x = x[x["fwd60"].notna() & ~x["excl60"].fillna(True).astype(bool) & x["d_ma200"].notna() & x["dd"].notna()].copy()
    bd = bench.to_dict()
    x["b60"] = [bd.get(e, np.nan) / bd.get(d, np.nan) - 1 for d, e in zip(x["date"], x["lend60"])]
    x = x[x["b60"].notna()]
    # 參考：換成當天分數前 20%（等權重）抱 60 天
    top = x[x["rk"] >= 0.8].groupby("date")["fwd60"].mean().rename("top60")
    x = x.join(top, on="date")
    x["adv"] = x["fwd60"] - (x["b60"] - COST_ETF)
    x["adv_top"] = x["fwd60"] - (x["top60"] - COST_STK)
    up, deep, hi = x["d_ma200"] > 0, x["dd"] < -0.4, x["rk"] >= 0.8
    masks = {"switch": ~up & ~deep & ~hi, "deep_hi": ~up & deep & (x["rk"] >= 0.5), "deep": ~up & deep & (x["rk"] < 0.5),
             "hi_below": ~up & ~deep & hi, "hold": up & ~hi, "hold_hi": up & hi}
    out = evaluate(x, masks, np.random.default_rng(0))
    big = x["liq"] >= 1e8          # 穩健性（事後加做、不列入判定）：每天平均成交 1 億以上
    out_big = evaluate(x[big], {k: v[big] for k, v in masks.items()}, np.random.default_rng(0), tag="liq>=1e8")
    res = {"sample": {"rows_oos": int(n0), "rows_used": int(len(x)), "stocks": int(x["sid"].nunique()),
                      "start": x["date"].min(), "end": x["date"].max(), "delisted_rows": int((x["kind60"] == "delisted").sum())},
           "classes": out, "liquid_1e8": out_big}
    try:
        site = json.load(open(os.path.join(HERE, "..", "site", "index.json")))
        res["site_119"] = site.get("hold_rules")
    except OSError:
        pass
    json.dump(res, open(os.path.join(HERE, "reports", "p2_hold_market.json"), "w"), ensure_ascii=False, indent=1, default=float)


def evaluate(x, masks, rng, tag=""):
    res = {"classes": {}}
    for k, name in M.HOLD_RULES:
        t = x[masks[k]]
        daily = t.groupby("date")["adv"].mean()
        lo, hi_ = C.boot_ci(daily, rng, block="Q")
        yy = t.groupby(t["date"].str[:4])["adv"].mean()
        pos, neg = int((yy > 0).sum()), int((yy < 0).sum())
        m = float(daily.mean())
        if (lo > 0 or pos >= 7) and m > 0:
            v = "續抱較好"
        elif (hi_ < 0 or neg >= 7) and m < 0:
            v = "換股較好"
        else:
            v = "差不多"
        res["classes"][k] = {
            "name": name, "n": int(len(t)), "stocks": int(t["sid"].nunique()), "days": int(len(daily)),
            "hold": float(t["fwd60"].mean()), "hold_med": float(t["fwd60"].median()), "etf": float((t["b60"] - COST_ETF).mean()),
            "adv": float(t["adv"].mean()), "adv_med": float(t["adv"].median()), "adv_daily": m, "ci": [lo, hi_],
            "pwin": float((t["adv"] > 0).mean()), "worst10": float(np.percentile(t["fwd60"], 10)),
            "years": int(len(yy)), "years_pos": pos, "years_neg": neg, "by_year": {a: float(b) for a, b in yy.items()},
            "delisted": int((t["kind60"] == "delisted").sum()),
            "adv_top": float(t["adv_top"].mean()), "adv_top_ci": list(C.boot_ci(t.groupby("date")["adv_top"].mean().dropna(), rng, block="Q")),
            "verdict": v, "site_advice": EXPECT[k], "same": v == EXPECT[k]}
        print(tag, k, v, "expected", EXPECT[k], round(m, 4), [round(lo, 4), round(hi_, 4)], f"{pos}+/{neg}-", len(t))
    return res["classes"]

if __name__ == "__main__":
    main()

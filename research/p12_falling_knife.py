"""P12：高分名單和噴出名單，要不要排除「近期暴跌、震盪又太大」的股票？（2027-01-01）

  python research/p12_falling_knife.py   → research/reports/p12_falling_knife.json
  需要 $TW_TMP/p8_score.pkl（網站分數的樣本外值 0～100）、p7_oos.pkl（噴出模型樣本外預測＋成交金額）、$TW_MARKET_DEVCACHE

背景：P11（事後檢討）發現 2026 年 11、12 月的高分股變成剛暴跌、高波動的股票，而且表現差。這裡用歷史資料驗證「排除」有沒有用。

== 只測一條主規則（下面稱「接刀股」）==
  第 t 天收盤時，近 60 個交易日含息報酬 ≤ −25%，而且近 20 天每日報酬標準差 ≥ 4%。兩個都成立才算。
  門檻是看過 P11 的 2026-11、12 月資料後訂的整數，所以名單日 2026-11-01 以後的資料不拿來判定，只另外列出參考。

== 共同設定 ==
期間：名單日 2017-01-01～2026-10-31，walk-forward 樣本外。只看前 20 日平均成交金額 ≥ 5,000 萬的股票（網站預設門檻）。
進場：隔天開盤買，隔天開盤漲 ≥ 9.5% 視為買不到（不算；在組合裡那一格放現金）。含息還原。
成本：手續費＋證交稅（M.COST_ROUND）＋買賣各一次滑價（1 億以上 0.1%、以下 0.2%，每邊）。
下市股票：抱到一半就沒有資料的，用最後一個收盤價結算，不刪掉。

== A. 分數 ≥ 80 的股票 ==
抱 20 天收盤賣。每一筆接刀股減去同一天其他高分股的平均，得到「接刀差距」。
及格（全部都要過）：
  A0 樣本夠：接刀股 ≥ 500 筆、分布在 ≥ 24 個月、至少 7 年每年 ≥ 20 筆。不夠 → 「無法判定」，不採用。
  A1 接刀差距平均 ≤ −1.0 個百分點，而且月區塊 bootstrap（2,000 次）95% 信賴區間上限 < 0。
  A2 接刀差距為負的年份 ≥ 70%（只算有 ≥ 20 筆的年份）。
  A3 前 10 名組合（每 20 天換、20 種起始日）：排除後用下一名補上，年化中位數不低於原本，最大回撤中位數惡化不超過 3pp。

== B. 噴出名單前 10 ==
+20% 停利，否則第 20 天收盤賣。排除接刀股後用下一名補上，跟原本的前 10 逐日配對。
及格（全部都要過）：
  B1 每筆平均淨報酬改善 ≥ +0.5pp，而且月區塊 bootstrap 95% 信賴區間下限 > 0。
  B2 較好的年份 ≥ 7 年（2017–2026 共 10 年）。
  B3 碰到 +20% 的比例下降不超過 3pp；組合最大回撤中位數惡化不超過 3pp。

A、B 分開判定。過了才跟使用者討論改網站；沒過就不改。
只報告、不判定（不能拿來改判定）：換門檻（−15%／−35%、3%／5%）、只看暴跌、只看高波動、大盤年線上／下、2026-11 以後。
PROTOCOL 第 3 節的 IC 條件不適用（沒有改模型的排序），回撤條件照用。
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M  # noqa: E402

TMP = os.environ.get("TW_TMP", "/tmp")
DEV = os.environ.get("TW_MARKET_DEVCACHE", os.path.join(TMP, "tw_load_all.pkl"))
DROP, VOL, H, TP, LIMIT, LIQ = -0.25, 0.04, 20, 0.20, 0.095, 5e7
END = "2026-10-31"


def labels():
    with open(DEV, "rb") as fh:
        df = pickle.load(fh)[0]
    df = df[df["c"].notna() & df["sid"].str.match(r"^[1-9]\d{3}$")][["sid", "date", "o", "h", "c", "R"]]
    last = df["date"].max()
    out = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date")
        n = len(g)
        if n < 30:
            continue
        R = g["R"].fillna(0).values
        c = np.cumprod(1 + R)
        f = c / g["c"].values
        o = g["o"].values * f
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        h = g["h"].values * f
        h = np.maximum(np.where(np.isfinite(h) & (h > 0), h, c), np.maximum(o, c))
        dead = g["date"].values[-1] < last
        i = np.arange(n)
        e = np.full(n, np.nan)
        e[:-1] = o[1:]
        j = i + H
        ok = (j < n) | (dead & (i + 1 < n))
        hold = np.where(ok, c[np.minimum(j, n - 1)] / e - 1, np.nan)
        tp = hold.copy()
        done = np.zeros(n, bool)
        for k in range(1, H + 1):
            q = np.minimum(i + k, n - 1)
            hit = ok & ~done & (i + k < n) & (h[q] >= e * (1 + TP))
            tp[hit] = np.maximum(o[q][hit] / e[hit] - 1, TP)
            done |= hit
        r60 = np.full(n, np.nan)
        r60[60:] = c[60:] / c[:-60] - 1
        out.append(pd.DataFrame({"sid": sid, "date": g["date"].values, "gap": e / c - 1, "hold": hold, "tp": tp,
                                 "hit": np.where(ok, done, np.nan).astype(float), "r60": r60,
                                 "vol": pd.Series(R).rolling(20).std().values}))
    return pd.concat(out, ignore_index=True)


def boot(v, month, n=2000):
    """月區塊 bootstrap：整個月一起重抽"""
    g = pd.DataFrame({"v": v, "m": month}).groupby("m")["v"].agg(["sum", "size"]).values
    k = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    return [float(x) for x in np.percentile(g[k, 0].sum(1) / g[k, 1].sum(1), [2.5, 97.5])]


def port(lst, dates):
    a = []
    for k in range(H):
        cc = np.cumprod([1 + lst[d] for d in dates[k::H]])
        a.append((cc[-1] ** (245 / (len(cc) * H)) - 1, (cc / np.maximum.accumulate(np.r_[1, cc])[1:] - 1).min()))
    a = np.array(a)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def knife_gap(x, flag):
    """接刀股每一筆 − 同一天其他高分股平均"""
    b = x[x["buy"]]
    base = b[~flag[b.index]].groupby("date")["nh"].mean().rename("base")
    k = b[flag[b.index]].join(base, on="date").dropna(subset=["base"])
    k = k.assign(d=k["nh"] - k["base"])
    if not len(k):
        return {"n": 0}, k
    return {"n": int(len(k)), "months": int(k["ym"].nunique()), "knife_net": float(k["nh"].mean()),
            "other_net": float(k["base"].mean()), "diff": float(k["d"].mean()), "ci": boot(k["d"].values, k["ym"].values),
            "median_diff": float(k["d"].median()), "win": float((k["nh"] > 0).mean())}, k


def top10(x, col, ret, flag=None):
    y = x if flag is None else x[~flag]
    t = y.sort_values(["date", col, "sid"], ascending=[True, False, True]).groupby("date").head(10)
    return t, (t[ret].where(t["buy"], 0.0).groupby(t["date"]).sum() / 10)


def pair(x, col, ret, flag):
    t0, l0 = top10(x, col, ret)
    t1, l1 = top10(x, col, ret, flag)
    dates = sorted(l0.index)
    l1 = l1.reindex(dates).fillna(0)
    d = (l1 - l0)
    yr = d.groupby(d.index.str[:4]).mean()
    return {"base_net": float(l0.mean()), "new_net": float(l1.mean()), "diff": float(d.mean()),
            "ci": boot(d.values, d.index.str[:7]), "years_better": int((yr > 0).sum()), "years": int(len(yr)),
            "by_year": {k: round(float(v), 4) for k, v in yr.items()}, "replaced_share": float(flag[t0.index].mean()),
            "base_hit": float(t0["hit"].mean()), "new_hit": float(t1["hit"].mean()),
            "base": port(l0, dates), "new": port(l1, dates)}


def main():
    lab = labels()
    o = pd.read_pickle(os.path.join(TMP, "p7_oos.pkl")).merge(pd.read_pickle(os.path.join(TMP, "p8_score.pkl")), on=["date", "sid"])
    x = o[o["liq"] >= LIQ].merge(lab, on=["date", "sid"]).dropna(subset=["hold", "r60", "vol"]).reset_index(drop=True)
    cost = M.COST_ROUND + 2 * np.where(x["liq"] >= 1e8, 0.001, 0.002)
    x["nh"], x["nt"], x["buy"] = x["hold"] - cost, x["tp"] - cost, x["gap"] < LIMIT
    x["ym"], x["yr"] = x["date"].str[:7], x["date"].str[:4]
    late = x[x["date"] > END].copy()
    x = x[x["date"] <= END].copy()
    hi = x[x["score"] >= 80]
    F = lambda z, dr=DROP, v=VOL: (z["r60"] <= dr) & (z["vol"] >= v)
    res = {"period": [x["date"].min(), x["date"].max()], "rows": len(x), "rule": {"r60": DROP, "vol": VOL}}

    a, k = knife_gap(hi, F(hi))
    y = k.groupby("yr")["d"].agg(["size", "mean"])
    yy = y[y["size"] >= 20]
    a["by_year"] = {i: [int(r["size"]), round(float(r["mean"]), 4)] for i, r in y.iterrows()}
    a["share_of_high"] = float(F(hi).mean())
    a["top10"] = pair(x, "score", "nh", F(x))
    T = a["top10"]
    a["pass"] = {"A0": bool(a["n"] >= 500 and a["months"] >= 24 and len(yy) >= 7),
                 "A1": bool(a["diff"] <= -0.01 and a["ci"][1] < 0),
                 "A2": bool(len(yy) and (yy["mean"] < 0).mean() >= 0.7),
                 "A3": bool(T["new"]["cagr_med"] >= T["base"]["cagr_med"] and T["base"]["mdd_med"] - T["new"]["mdd_med"] <= 0.03)}
    a["years_neg"], a["years_enough"] = int((yy["mean"] < 0).sum()), int(len(yy))
    res["A"] = a

    b = pair(x, "pred", "nt", F(x))
    b["pass"] = {"B1": bool(b["diff"] >= 0.005 and b["ci"][0] > 0), "B2": bool(b["years_better"] >= 7),
                 "B3": bool(b["base_hit"] - b["new_hit"] <= 0.03 and b["base"]["mdd_med"] - b["new"]["mdd_med"] <= 0.03)}
    res["B"] = b

    # 以下只報告、不判定
    ref = {}
    V = {"-15%/4%": (-.15, .04), "-35%/4%": (-.35, .04), "-25%/3%": (-.25, .03), "-25%/5%": (-.25, .05),
         "只看暴跌-25%": (-.25, 0), "只看波動4%": (9, .04)}
    for name, (dr, v) in V.items():
        p = pair(x, "pred", "nt", F(x, dr, v))
        q = pair(x, "score", "nh", F(x, dr, v))
        ref[name] = {"A": knife_gap(hi, F(hi, dr, v))[0], "A_top10_cagr": [q["base"]["cagr_med"], q["new"]["cagr_med"]],
                     "B": {i: p[i] for i in ("diff", "ci", "years_better", "replaced_share")}}
    with open(DEV, "rb") as fh:
        m = pickle.load(fh)[0]
    m = m[m["sid"] == "0050"].sort_values("date")
    if len(m):
        tr = (1 + m["R"].fillna(0)).cumprod()
        below = set(m["date"][tr < tr.rolling(240).mean()])
        for nm, s in (("0050 年線下", hi["date"].isin(below)), ("0050 年線上", ~hi["date"].isin(below))):
            ref[nm] = knife_gap(hi[s], F(hi[s]))[0]
    lh = late[late["score"] >= 80]
    ref["2026-11 以後（不判定）"] = {"dates": [late["date"].min(), late["date"].max()] if len(late) else None, "A": knife_gap(lh, F(lh))[0],
                                "share_of_high": float(F(lh).mean()) if len(lh) else None}
    res["reference"] = ref
    json.dump(res, open(os.path.join(HERE, "reports", "p12_falling_knife.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

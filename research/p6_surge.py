"""P6：「噴出模型」——挑出未來一個月最可能大漲的股票（2026-12-16）。

  python3 research/p6_surge.py labels   → /tmp/p6_labels.pkl（每檔每天的最大漲幅、照停利規則的報酬）
  python3 research/p6_surge.py train    → /tmp/p6_oos.pkl（walk-forward 樣本外預測）
  python3 research/p6_surge.py eval     → research/reports/p6_surge.json

使用者的目標：「把未來一個月最有可能噴上去的股票挑出來，噴得越多越好」。
現在的分數預測的是「20 日報酬在全部股票裡的排名」，比較像挑穩穩贏的；這裡換一個預測目標重新訓練。

資料：全市場（P0-2c 同一個股票池、同一組 29 項特徵），walk-forward（每年只用以前的資料訓練），2017 起。
價格：官方日資料，含息還原（開高低收都乘同一個還原係數）。

預測目標（主要）：隔天開盤買進後 20 個交易日內，最高價最多漲到多少（當天排名）。
進出場（主要）：隔天開盤買；20 天內盤中碰到 +20% 就賣（開盤就跳過 +20% 用開盤價）；沒碰到就第 20 天收盤賣。
   中途下市：最後一次成交價出場。扣來回成本（手續費＋證交稅，同 PROTOCOL）。
次要（只報告、不列入判定）：停利 +15%、+30%、不設停利（第 20 天收盤）；以及每檔的最大回檔。

比較對象：同一套進出場規則下，用現在網站的分數（P4 的 5 日平均）挑的前 10 名；0050 同期（含息）。

事先定好的及格標準（看結果前寫下）：
  1. 噴出命中率：每天機率最高的 10 檔，20 天內最高漲到 +20% 以上的比例，是「全部股票」的 2 倍以上，而且 10 年中至少 7 年做到。
  2. 賺錢：照主要進出場規則，每 20 個交易日換一次前 10 名（20 種起始日），年化報酬中位數同時贏過
     「現在的分數、同樣規則」和 0050 同期年化。
  3. 一定要一起報告的風險：挑出來的股票 20 天內最多跌超過 15% 的比例、組合的最大回撤（中位數與最差），
     不設門檻，但最大回撤比 0050 差 10 個百分點以上要明寫。
  1、2 都通過才算及格，網站才會加「這個月最可能噴的股票」。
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

H, TP_MAIN, TPS = 20, 0.20, (0.15, 0.20, 0.30, None)
LAB = "/tmp/p6_labels.pkl"
OOS = "/tmp/p6_oos.pkl"


def tp_key(tp):
    return "none" if tp is None else f"tp{int(tp * 100)}"


def labels():
    df, _ = pd.read_pickle("/tmp/hist_off.pkl")
    df = df[df["c"].notna() & df["sid"].str.match(r"^[1-9]\d{3}$")][["date", "sid", "o", "h", "l", "c", "R"]]
    out = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date")
        n = len(g)
        if n < H + 2:
            continue
        tr = np.cumprod(1 + g["R"].fillna(0).values)
        f = tr / g["c"].values
        o, h, l, c = (g[k].values * f for k in ("o", "h", "l", "c"))
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        h = np.where(np.isfinite(h) & (h > 0), h, c)
        l = np.where(np.isfinite(l) & (l > 0), l, c)
        res = {k: np.full(n, np.nan) for k in ["maxg", "maxdd"] + [tp_key(t) for t in TPS]}
        for t in range(n - 1):
            e = o[t + 1]
            j = min(n, t + 1 + H)                      # 隔天起最多 20 個交易日（下市就到最後一天）
            hh, ll, oo, cc = h[t + 1:j], l[t + 1:j], o[t + 1:j], c[t + 1:j]
            res["maxg"][t] = hh.max() / e - 1
            res["maxdd"][t] = ll.min() / e - 1
            for tp in TPS:
                if tp is None:
                    r = cc[-1] / e - 1
                else:
                    hit = np.nonzero(hh >= e * (1 + tp))[0]
                    if len(hit):
                        k = hit[0]
                        r = max(oo[k], e * (1 + tp)) / e - 1 if oo[k] >= e * (1 + tp) else tp
                    else:
                        r = cc[-1] / e - 1
                res[tp_key(tp)][t] = r
        out.append(pd.DataFrame({"sid": sid, "date": g["date"].values, **{k: v.astype("float32") for k, v in res.items()}}))
    lab = pd.concat(out, ignore_index=True)
    lab.to_pickle(LAB)
    print("labels", len(lab))


def train():
    import p02c_full as F
    u = F.universe()
    feats = F.VERS["full"]
    lab = pd.read_pickle(LAB)[["date", "sid", "maxg"]]
    u = u[["date", "sid", "fwd", "lend", "excl", "kind"] + feats].merge(lab, on=["date", "sid"], how="left")
    u["fwd"] = u["maxg"]                     # 換預測目標：20 天內最大漲幅（walk_forward 會換成當天排名）
    u = u.drop(columns="maxg")
    u[feats] = u[feats].astype("float32")
    oos = M.walk_forward(u, feats=feats, verbose=False)
    oos[["date", "sid", "pred"]].to_pickle(OOS)
    print("oos", len(oos))


def port(by, dates, col, cost, step=H, top=10):
    out = []
    for k in range(step):
        p, curve = 1.0, []
        for d in dates[k::step]:
            g = by[d]
            if len(g) < 30:
                continue
            r = g.nlargest(top, "s")[col].mean() - cost
            p *= 1 + r
            curve.append(p)
        yrs = len(curve) * step / 245
        cc = np.array(curve)
        out.append((cc[-1] ** (1 / yrs) - 1, float((cc / np.maximum.accumulate(cc) - 1).min())))
    a = np.array(out)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def evaluate():
    lab = pd.read_pickle(LAB)
    new = pd.read_pickle(OOS).rename(columns={"pred": "s"})
    base = M.smooth(pd.read_pickle("/tmp/p02c_oos_full.pkl")[["date", "sid", "pred"]]).rename(columns={"pred": "s"})
    res = {}
    for name, sc in (("surge", new), ("score", base)):
        x = sc.merge(lab, on=["date", "sid"], how="inner").dropna(subset=["maxg", "tp20"])
        x["rk"] = x.groupby("date")["s"].rank(ascending=False, method="first")
        top = x[x["rk"] <= 10]
        hit = top.groupby(top["date"].str[:4])["maxg"].apply(lambda v: (v >= TP_MAIN).mean())
        allr = x.groupby(x["date"].str[:4])["maxg"].apply(lambda v: (v >= TP_MAIN).mean())
        by = {d: g for d, g in x.groupby("date")}
        dates = sorted(by)
        r = {"hit_top10": float((top["maxg"] >= TP_MAIN).mean()), "hit_all": float((x["maxg"] >= TP_MAIN).mean()),
             "hit_ratio_by_year": (hit / allr).round(2).to_dict(), "years_2x": int(((hit / allr) >= 2).sum()), "years": int(len(hit)),
             "hit15_top10": float((top["maxg"] >= 0.15).mean()), "hit30_top10": float((top["maxg"] >= 0.30).mean()),
             "dd15_top10": float((top["maxdd"] <= -0.15).mean()), "dd15_all": float((x["maxdd"] <= -0.15).mean()),
             "avg_trade": {tp_key(t): float(top[tp_key(t)].mean()) for t in TPS},
             "port": {tp_key(t): port(by, dates, tp_key(t), M.COST_ROUND) for t in TPS}}
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "port"}, ensure_ascii=False))
        for k, v in r["port"].items():
            print("   ", k, {a: round(b, 3) for a, b in v.items()})
    R, _ = pd.read_pickle("/tmp/p3_wide.pkl")
    b = R["0050"].fillna(0)
    b = b[(b.index >= new["date"].min()) & (b.index <= new["date"].max())]
    eq = np.cumprod(1 + b.values)
    res["etf0050"] = {"cagr": float(eq[-1] ** (245 / len(b)) - 1), "mdd": float((eq / np.maximum.accumulate(eq) - 1).min())}
    s = res["surge"]
    c1 = s["hit_top10"] >= 2 * s["hit_all"] and s["years_2x"] >= 7
    c2 = s["port"]["tp20"]["cagr_med"] > res["score"]["port"]["tp20"]["cagr_med"] and s["port"]["tp20"]["cagr_med"] > res["etf0050"]["cagr"]
    res["pass"] = {"hit": bool(c1), "money": bool(c2), "all": bool(c1 and c2),
                   "mdd_vs_0050": s["port"]["tp20"]["mdd_med"] - res["etf0050"]["mdd"]}
    print("0050", res["etf0050"], "PASS", res["pass"])
    json.dump(res, open(os.path.join(HERE, "reports", "p6_surge.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"labels": labels, "train": train, "eval": evaluate}[sys.argv[1]]()

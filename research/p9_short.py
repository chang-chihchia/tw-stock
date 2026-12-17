"""P9：現有噴出名單拿來做 1～2 週短線行不行？（2026-12-17）

  python3 research/p9_short.py     → research/reports/p9_short.json
  需要 $TW_TMP/p7_oos.pkl（research/p7_gap.py oos：網站流程的噴出模型樣本外預測 + 成交金額）

背景：使用者想吃的是 1～2 週的短線漲幅，但噴出模型學的是「20 個交易日內最大漲幅」，規則也是最多抱 20 天。
這裡不改模型，只看現有名單換成持有 5 天、10 天的表現。

對象：網站預設清單（成交金額 5,000 萬以上、噴出排名前 10）；不限成交金額的前 10 只供參考。
期間：2017 起 walk-forward 樣本外。價格含息還原。
進場：隔天開盤買；隔天開盤漲幅 ≥ 9.5%（開盤漲停）視為買不到，那一格放現金。
出場（H = 5、10，對照 20）：
  持有到期：第 H 天收盤賣。
  停利：H 天內盤中碰到 +10%（H=20 用 +20%，同網站）就賣，開盤就跳過用開盤價；沒碰到第 H 天收盤賣。
成本：手續費＋證交稅（M.COST_ROUND）＋買賣各一次滑價，依前 20 日平均成交金額：
  一般情境 1 億以上 0.1%、5,000 萬～1 億 0.2%、2,000～5,000 萬 0.4%、未滿 2,000 萬 0.6%（每邊）；
  保守情境全部加倍。
比較基準：同一天全部有排名的股票、同樣規則、同樣成本。

事先定好的及格標準（看結果前寫下），H = 5、10 分別判定：
  1. 命中：名單「H 天內最高碰到 +10%」的比例 ≥ 全部股票的 2 倍，10 年中至少 7 年做到。
  2. 每筆賺錢：停利規則、扣成本與一般滑價後，名單每筆平均報酬 > 0，而且比全部股票高，10 年中至少 7 年做到。
  1、2 都過 → 現有名單可以拿來做 H 天短線（網站可以加註怎麼做）。
  沒過 → 現有名單不適合 H 天短線，要另外訓練 H 天的模型（另做研究）。
  3.（比較，不影響 1、2 的判定）每 H 天換一次的組合，保守滑價下，年化中位數跟現在的 20 天規則比。
     比較低 → 寫明「短線可以做，但賺得比抱 20 天少」。
只報告：每筆的勝率、虧超過 10% 的比例、H 天內最多跌多少、每年數字、0050 比較（引用 P0-2c）。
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
OOS = os.path.join(TMP, "p7_oos.pkl")
DEV = os.environ.get("TW_MARKET_DEVCACHE", os.path.join(TMP, "tw_load_all.pkl"))
HS = (5, 10, 20)
TPH = {5: 0.10, 10: 0.10, 20: 0.20}
LIMIT = 0.095


def slip(liq, k=1.0):
    s = np.where(liq >= 1e8, 0.001, np.where(liq >= 5e7, 0.002, np.where(liq >= 2e7, 0.004, 0.006)))
    return s * k


def labels(df):
    out = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date")
        n = len(g)
        if n < 30:
            continue
        tr = np.cumprod(1 + g["R"].fillna(0).values)
        f = tr / g["c"].values
        c = tr
        o = g["o"].values * f
        h = g["h"].values * f
        lo = g["l"].values * f
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        h = np.where(np.isfinite(h) & (h > 0), h, c)
        lo = np.where(np.isfinite(lo) & (lo > 0), lo, c)
        h = np.maximum(h, np.maximum(o, c))
        lo = np.minimum(lo, np.minimum(o, c))
        res = {"gap": np.full(n, np.nan)}
        for H in HS:
            for k in ("hold", "tp", "mg", "dd"):
                res[f"{k}{H}"] = np.full(n, np.nan)
        for t in range(n - 1):
            e = o[t + 1]
            res["gap"][t] = e / c[t] - 1
            for H in HS:
                j = t + 1 + H
                if j > n:
                    continue
                hh, ll, oo, cc = h[t + 1:j], lo[t + 1:j], o[t + 1:j], c[t + 1:j]
                tp = TPH[H]
                res[f"hold{H}"][t] = cc[-1] / e - 1
                res[f"mg{H}"][t] = hh.max() / e - 1
                res[f"dd{H}"][t] = ll.min() / e - 1
                hit = np.nonzero(hh >= e * (1 + tp))[0]
                if len(hit):
                    q = hit[0]
                    res[f"tp{H}"][t] = oo[q] / e - 1 if oo[q] >= e * (1 + tp) else tp
                else:
                    res[f"tp{H}"][t] = cc[-1] / e - 1
        out.append(pd.DataFrame({"sid": sid, "date": g["date"].values, **{k: v.astype("float32") for k, v in res.items()}}))
    return pd.concat(out, ignore_index=True)


def port(lists, dates, step):
    out = []
    for k in range(step):
        p, curve = 1.0, []
        for d in dates[k::step]:
            if d in lists:
                p *= 1 + lists[d]
                curve.append(p)
        cc = np.array(curve)
        yrs = len(cc) * step / 245
        out.append((cc[-1] ** (1 / yrs) - 1, float((cc / np.maximum.accumulate(cc) - 1).min())))
    a = np.array(out)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def main():
    with open(DEV, "rb") as fh:
        df = pickle.load(fh)[0]
    df = df[df["c"].notna()][["sid", "date", "o", "h", "l", "c", "R"]]
    lab = labels(df)
    del df
    o = pd.read_pickle(OOS)
    x = o.merge(lab, on=["date", "sid"], how="inner").dropna(subset=["gap", "tp20", "liq"])
    x = x.sort_values(["date", "pred"], ascending=[True, False]).reset_index(drop=True)
    x["yr"] = x["date"].str[:4]
    x["buy"] = x["gap"] < LIMIT
    res = {"period": [x["date"].min(), x["date"].max()], "cost_round": M.COST_ROUND}
    for name, pool in (("web_5000", x[x["liq"] >= M.SURGE_LIQ]), ("all", x)):
        days = {d: g for d, g in pool.groupby("date", sort=True) if len(g) >= 30}
        dates = sorted(days)
        top = pd.concat([days[d].head(10) for d in dates])
        allx = x[x["date"].isin(set(dates))]
        R = {}
        for H in HS:
            tp = TPH[H]
            r = {"tp": tp}
            for lab_, z in (("top", top), ("all", allx)):
                z = z[z["buy"]].dropna(subset=[f"tp{H}"])
                c1 = M.COST_ROUND + 2 * slip(z["liq"].values)
                net_tp = z[f"tp{H}"].values - c1
                net_hold = z[f"hold{H}"].values - c1
                r[lab_] = {"n": int(len(z)),
                           "hit10": float((z[f"mg{H}"] >= 0.10).mean()), "hit20": float((z[f"mg{H}"] >= 0.20).mean()),
                           "net_tp_mean": float(net_tp.mean()), "net_tp_median": float(np.median(net_tp)),
                           "net_hold_mean": float(net_hold.mean()),
                           "win_tp": float((net_tp > 0).mean()), "loss10_tp": float((net_tp <= -0.10).mean()),
                           "dd10": float((z[f"dd{H}"] <= -0.10).mean()), "dd_median": float(z[f"dd{H}"].median()),
                           "_yr_hit10": z.assign(v=z[f"mg{H}"] >= 0.10).groupby("yr")["v"].mean(),
                           "_yr_net": pd.Series(net_tp, index=z.index).groupby(z["yr"]).mean()}
            t_, a_ = r["top"], r["all"]
            ratio = t_["_yr_hit10"] / a_["_yr_hit10"]
            diff = t_["_yr_net"] - a_["_yr_net"]
            r["hit10_ratio"] = t_["hit10"] / a_["hit10"]
            r["years_hit2x"] = int((ratio >= 2).sum())
            r["years_net_better"] = int(((diff > 0) & (t_["_yr_net"] > 0)).sum())
            r["years"] = int(len(ratio))
            r["by_year"] = {y: {"hit_ratio": round(float(ratio[y]), 2), "top_net": round(float(t_["_yr_net"][y]), 4),
                                "all_net": round(float(a_["_yr_net"][y]), 4)} for y in ratio.index}
            for lab_ in ("top", "all"):
                r[lab_] = {k: v for k, v in r[lab_].items() if not k.startswith("_")}
            for scen, k in (("normal", 1.0), ("cons", 2.0)):
                lists = {}
                for d in dates:
                    g = days[d].head(10)
                    rets = np.where(g["buy"].values, g[f"tp{H}"].values - M.COST_ROUND - 2 * slip(g["liq"].values, k), 0.0)
                    if np.isnan(rets).any():
                        continue
                    lists[d] = float(rets.mean())
                r[f"port_{scen}"] = port(lists, dates, H)
            r["pass"] = {"hit": bool(r["hit10_ratio"] >= 2 and r["years_hit2x"] >= 7),
                         "money": bool(r["top"]["net_tp_mean"] > 0 and r["top"]["net_tp_mean"] > r["all"]["net_tp_mean"] and r["years_net_better"] >= 7)}
            r["pass"]["all"] = r["pass"]["hit"] and r["pass"]["money"]
            R[str(H)] = r
            print(name, H, json.dumps({k: v for k, v in r.items() if k != "by_year"}, ensure_ascii=False))
        for H in (5, 10):
            R[str(H)]["vs20_cons_pp"] = (R[str(H)]["port_cons"]["cagr_med"] - R["20"]["port_cons"]["cagr_med"]) * 100
        res[name] = R
    json.dump(res, open(os.path.join(HERE, "reports", "p9_short.json"), "w"), ensure_ascii=False, indent=1)
    print("PASS 5:", res["web_5000"]["5"]["pass"], "10:", res["web_5000"]["10"]["pass"],
          "vs20(cons) 5:", round(res["web_5000"]["5"]["vs20_cons_pp"], 1), "10:", round(res["web_5000"]["10"]["vs20_cons_pp"], 1))


if __name__ == "__main__":
    main()

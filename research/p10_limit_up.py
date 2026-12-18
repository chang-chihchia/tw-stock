"""P10：漲停股研究（2026-12-18）

  python research/p10_limit_up.py a      → research/reports/p10_a.json（漲停後隔天開盤買）
  python research/p10_limit_up.py feat   → $TW_TMP/p10_lu.pkl（每檔每天的漲停特徵）
  python research/p10_limit_up.py b      → research/reports/p10_b.json（漲停特徵加進噴出模型，walk-forward）
  需要 $TW_MARKET_DEVCACHE（tw_load_all.pkl）；b 另外需要 $TW_TMP/p7_oos.pkl（現在網站噴出模型的樣本外預測，當對照組）

背景：使用者問「把每天的漲停股記下來、找出漲停的原因，能不能預測？」
  事後找新聞原因無法回測（沒有歷史新聞，而且原因多半當天收盤後才知道），所以這份研究只回答兩件可以回測的事。

漲停的定義：當天含息報酬 R ≥ 9.5%（收盤漲停或非常接近）。2015-06-01 以前台股漲跌幅限制是 7%，那段期間用 ≥ 6.5%。
  （正確性修正，2026-12-18：第一次跑 A 時只用 9.5%，2014 年只抓到 1 筆，才發現 2015-06-01 以前漏掉了。
    及格標準沒有改；「開盤漲停買不到」也同樣依日期用 6.5%／9.5%。第一次的結果在報告裡一起列出。）
  排除：上市前 5 個交易日（沒有漲跌幅限制）、官方沒給參考價的日子（ref_unknown）。
價格：含息還原。成本：手續費＋證交稅（M.COST_ROUND）＋買賣各一次滑價，跟 P9 相同：
  前 20 日平均成交金額 1 億以上 0.1%、5,000 萬～1 億 0.2%、2,000～5,000 萬 0.4%、未滿 2,000 萬 0.6%（每邊）。

== A. 今天漲停，隔天開盤買，抱 H 天（H = 5、10、20）==
對象：主要看前 20 日平均成交金額 ≥ 5,000 萬的股票（跟網站預設清單同一個門檻）；不限成交金額的只供參考。
期間：2014–2026 全部（固定規則，沒有要訓練的參數，不需要 walk-forward）。
進場：第 t+1 天開盤買。隔天開盤漲幅 ≥ 9.5%（開盤漲停）視為買不到，不算這一筆（另外報告比例）。
出場：第 t+H 天收盤賣（t+1 是第 1 天）。
對照組：同一天、同一個成交金額門檻內的全部股票，同樣規則、同樣成本（隔天開盤漲停的一樣排除）。
每筆超額報酬 = 這筆淨報酬 − 同一天對照組的平均淨報酬。

事先定好的及格標準（看結果前寫下），H = 5、10、20 分別判定：
  1. 每筆平均淨報酬 > 0，而且平均超額報酬 > 0；
  2. 每年的平均超額報酬 > 0 的年份 ≥ 全部年份的 70%（2014–2026 共 13 年 → 至少 10 年）。
  1、2 都過 → 這個 H 通過，「漲停後隔天買」值得放上網站（怎麼放另外跟使用者討論）。
  三個 H 都沒過 → 漲停後追進沒有優勢，網站不加。
只報告、不判定：隔天開盤漲停（買不到）的比例、隔天開盤跳空的分布、勝率、虧超過 10% 的比例、
  每年筆數；拆成「前 20 天沒漲停過（第一根）」和「前 20 天已經漲停過」兩組；+10% 停利版本。

== B. 把漲停特徵加進噴出模型 ==
新特徵（都只用第 t 天收盤以前的資料）：
  lu1 今天是否漲停、lu5／lu20／lu60 近 5／20／60 天漲停次數、dsl 距離上次漲停幾天（120 天內沒有就記 120）。
做法：跟網站噴出模型完全相同（market.build 的資料與 universe、M.walk_forward、目標 maxg、2017 起逐年樣本外），
  只差特徵多了上面 5 個。對照組是現在的噴出模型（p7_oos.pkl，同一套程式）。
評估：網站預設清單（成交金額 ≥ 5,000 萬、每天排名前 10）。

事先定好的及格標準（看結果前寫下）：
  1. 前 10 名「20 天內碰到 +20%」的比例，新版比現在 ≥ 3 個百分點；
  2. 逐年比較，新版命中率較高的年份 ≥ 7 年（2017–2026 共 10 年）；
  3. 前 10 名組合（每 20 天換、+20% 停利、扣成本，20 種起始日）最大回撤中位數惡化不超過 3 個百分點（PROTOCOL 第 3 節）。
  三條都過 → 值得改噴出模型（上線前還要照 PROTOCOL 用 compare.py 做完整比較、跟使用者確認）。
  沒過 → 漲停資訊沒有讓噴出名單更準，模型不改。
只報告：組合年化中位數、新特徵的重要度。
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
OOS = os.path.join(TMP, "p7_oos.pkl")
LUF = os.path.join(TMP, "p10_lu.pkl")
LIMIT = 0.095
HS = (5, 10, 20)
LIQ = 5e7
LU_FEATS = ["lu1", "lu5", "lu20", "lu60", "dsl"]


def slip(liq, k=1.0):
    s = np.where(liq >= 1e8, 0.001, np.where(liq >= 5e7, 0.002, np.where(liq >= 2e7, 0.004, 0.006)))
    return s * k


def load():
    with open(DEV, "rb") as fh:
        df = pickle.load(fh)[0]
    df = df[df["c"].notna() & df["sid"].str.match(r"^[1-9]\d{3}$")][["sid", "date", "o", "h", "l", "c", "val", "R", "ref_unknown"]]
    return df


def per_stock(df):
    """每檔每天：是否漲停、漲停特徵、隔天跳空、抱 H 天報酬、20 日平均成交金額"""
    out = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date")
        n = len(g)
        if n < 30:
            continue
        R = g["R"].fillna(0).values
        tr = np.cumprod(1 + R)
        f = tr / g["c"].values
        c = tr
        o = g["o"].values * f
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        h = g["h"].values * f
        h = np.where(np.isfinite(h) & (h > 0), h, c)
        h = np.maximum(h, np.maximum(o, c))
        idx = np.arange(n)
        dt = g["date"].values
        lim = np.where(dt < "2015-06-01", 0.065, LIMIT)
        lu = (g["R"].values >= lim) & (idx >= 5) & (~g["ref_unknown"].values.astype(bool))
        lui = lu.astype(np.int16)
        cs = np.concatenate([[0], np.cumsum(lui)])
        cnt = lambda k: cs[idx + 1] - cs[np.maximum(idx + 1 - k, 0)]
        last = np.where(lu, idx, -10**6)
        last = np.maximum.accumulate(last)
        dsl = np.minimum(idx - last, 120).astype(np.float32)
        liq = pd.Series(g["val"].values).rolling(20, min_periods=5).mean().values
        res = {"lu1": lui, "lu5": cnt(5), "lu20": cnt(20), "lu60": cnt(60), "dsl": dsl, "liq": liq,
               "gap": np.full(n, np.nan), "glim": np.full(n, LIMIT, dtype=np.float32)}
        res["glim"][:-1] = lim[1:]            # 隔天的漲停門檻（判斷開盤漲停買不到）
        for H in HS:
            res[f"r{H}"] = np.full(n, np.nan)
        res["tp10_10"] = np.full(n, np.nan)
        e = np.full(n, np.nan)
        e[:-1] = o[1:]
        res["gap"][:-1] = o[1:] / c[:-1] - 1
        for H in HS:
            j = idx + H
            ok = j < n
            res[f"r{H}"][ok] = c[j[ok]] / e[ok] - 1
        # +10% 停利、最多 10 天（只供參考）
        for t in range(n - 10):
            ee = e[t]
            hh = h[t + 1:t + 11]
            hit = np.nonzero(hh >= ee * 1.10)[0]
            if len(hit):
                q = t + 1 + hit[0]
                res["tp10_10"][t] = o[q] / ee - 1 if o[q] >= ee * 1.10 else 0.10
            else:
                res["tp10_10"][t] = c[t + 10] / ee - 1
        out.append(pd.DataFrame({"sid": sid, "date": g["date"].values,
                                 **{k: (v.astype("float32") if v.dtype.kind == "f" else v) for k, v in res.items()}}))
    return pd.concat(out, ignore_index=True)


def part_a():
    x = per_stock(load())
    x.to_pickle(os.path.join(TMP, "p10_x.pkl"))
    x["yr"] = x["date"].str[:4]
    res = {"period": [x["date"].min(), x["date"].max()], "cost_round": M.COST_ROUND}
    for name, pool in (("liq5000", x[x["liq"] >= LIQ]), ("all", x)):
        ev = pool[pool["lu1"] == 1]
        r = {"events": int(len(ev)), "events_by_year": ev.groupby("yr").size().to_dict(),
             "gap_limit_share": float((ev["gap"] >= ev["glim"]).mean()),
             "gap_quant": {q: float(ev["gap"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
             "gap_mean": float(ev["gap"].mean()), "gap_ge5": float((ev["gap"] >= 0.05).mean()),
             "base_gap_mean": float(pool["gap"].mean())}
        buy = pool[pool["gap"] < pool["glim"]]
        for H in HS:
            b = buy.dropna(subset=[f"r{H}"]).copy()
            b["net"] = b[f"r{H}"] - M.COST_ROUND - 2 * slip(b["liq"].values)
            base = b.groupby("date")["net"].mean().rename("base")
            e = b[b["lu1"] == 1].join(base, on="date")
            e["ex"] = e["net"] - e["base"]
            yr = e.groupby("yr")["ex"].mean()
            first = e[e["lu20"] == 1]          # 前 20 天內只有今天這一根
            rep = e[e["lu20"] >= 2]
            rr = {"n": int(len(e)), "net_mean": float(e["net"].mean()), "net_median": float(e["net"].median()),
                  "ex_mean": float(e["ex"].mean()), "base_mean": float(e["base"].mean()),
                  "win": float((e["net"] > 0).mean()), "base_win": float((b["net"] > 0).mean()),
                  "loss10": float((e["net"] <= -0.10).mean()),
                  "years": int(len(yr)), "years_ex_pos": int((yr > 0).sum()),
                  "by_year": {y: {"n": int((e["yr"] == y).sum()), "net": round(float(e.loc[e["yr"] == y, "net"].mean()), 4),
                                  "ex": round(float(v), 4)} for y, v in yr.items()},
                  "first": {"n": int(len(first)), "net_mean": float(first["net"].mean()), "ex_mean": float(first["ex"].mean())},
                  "repeat": {"n": int(len(rep)), "net_mean": float(rep["net"].mean()), "ex_mean": float(rep["ex"].mean())}}
            need = int(np.ceil(0.7 * rr["years"]))
            rr["pass"] = {"c1": bool(rr["net_mean"] > 0 and rr["ex_mean"] > 0), "c2": bool(rr["years_ex_pos"] >= need), "need_years": need}
            rr["pass"]["all"] = rr["pass"]["c1"] and rr["pass"]["c2"]
            r[str(H)] = rr
            print(name, H, json.dumps({k: v for k, v in rr.items() if k != "by_year"}, ensure_ascii=False))
        # +10% 停利、最多 10 天（參考）
        b = buy.dropna(subset=["tp10_10"]).copy()
        b["net"] = b["tp10_10"] - M.COST_ROUND - 2 * slip(b["liq"].values)
        base = b.groupby("date")["net"].mean().rename("base")
        e = b[b["lu1"] == 1].join(base, on="date")
        r["tp10_10"] = {"n": int(len(e)), "net_mean": float(e["net"].mean()), "ex_mean": float((e["net"] - e["base"]).mean())}
        res[name] = r
    json.dump(res, open(os.path.join(HERE, "reports", "p10_a.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("A PASS", {H: res["liq5000"][str(H)]["pass"]["all"] for H in HS})


def feat():
    x = pd.read_pickle(os.path.join(TMP, "p10_x.pkl"))
    x[["date", "sid"] + LU_FEATS].to_pickle(LUF)
    print("feat", len(x))


def _port(lists, dates, step=20):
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
    return {"cagr_med": float(np.median(a[:, 0])), "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def part_b():
    import market
    if os.name == "nt":
        class SerialPool:
            def __init__(self, *a, **k): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def imap_unordered(self, f, it, chunksize=1): return map(f, it)
        market.Pool = SerialPool
    fdf, _, _, _ = market.build()
    u = market.universe(fdf)[["date", "sid", "fwd", "lend", "excl", "kind", "liq", "maxg", "tp20"] + M.FCOLS]
    del fdf
    lu = pd.read_pickle(LUF)
    u = u.merge(lu, on=["date", "sid"], how="left")
    for k in LU_FEATS:
        u[k] = u[k].astype("float32")
    u = u.sort_values(["date", "sid"]).reset_index(drop=True)
    u["fwd"] = u["maxg"]
    imp = {}
    o = M.walk_forward(u, feats=M.FCOLS + LU_FEATS, verbose=False, imp=imp)
    new = o[["date", "sid", "pred"]].rename(columns={"pred": "pred_new"})
    new.to_pickle(os.path.join(TMP, "p10_oos_new.pkl"))
    base = pd.read_pickle(OOS)
    lab = u[["date", "sid", "maxg", "tp20"]]
    x = base.merge(new, on=["date", "sid"]).merge(lab, on=["date", "sid"]).dropna(subset=["maxg", "tp20", "liq"])
    x = x[x["liq"] >= M.SURGE_LIQ]
    x["yr"] = x["date"].str[:4]
    res = {"period": [x["date"].min(), x["date"].max()], "rows": int(len(x)), "n_base": int(len(base)), "n_new": int(len(new))}
    days = {d: g for d, g in x.groupby("date", sort=True) if len(g) >= 30}
    dates = sorted(days)
    for key, col in (("base", "pred"), ("new", "pred_new")):
        top = pd.concat([days[d].nlargest(10, col) for d in dates])
        lists = {d: float((days[d].nlargest(10, col)["tp20"] - M.COST_ROUND).mean()) for d in dates}
        res[key] = {"hit": float((top["maxg"] >= M.SURGE_TP).mean()),
                    "by_year": top.assign(v=top["maxg"] >= M.SURGE_TP).groupby("yr")["v"].mean().round(4).to_dict(),
                    "lu1_share": float((top.merge(lu, on=["date", "sid"])["lu1"] == 1).mean()),
                    **_port(lists, dates)}
    res["all_hit"] = float((x["maxg"] >= M.SURGE_TP).mean())
    yb, yn = pd.Series(res["base"]["by_year"]), pd.Series(res["new"]["by_year"])
    res["diff_pp"] = (res["new"]["hit"] - res["base"]["hit"]) * 100
    res["years_better"] = int((yn > yb).sum())
    res["years"] = int(len(yb))
    res["mdd_worse_pp"] = (res["base"]["mdd_med"] - res["new"]["mdd_med"]) * 100
    res["pass"] = {"c1": bool(res["diff_pp"] >= 3), "c2": bool(res["years_better"] >= 7), "c3": bool(res["mdd_worse_pp"] <= 3)}
    res["pass"]["all"] = all(res["pass"].values())
    res["importance"] = M.oos_importance(imp)
    json.dump(res, open(os.path.join(HERE, "reports", "p10_b.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("importance",)}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    {"a": part_a, "feat": feat, "b": part_b}[sys.argv[1]]()

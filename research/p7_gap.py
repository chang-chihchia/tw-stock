"""P7：噴出名單「收盤前買」值不值得做？（2026-12-17，上線後補做的檢查，報告標「事後」）

  python3 research/p7_gap.py oos    → $TW_TMP/p7_oos.pkl（網站流程的噴出模型 walk-forward 樣本外預測 + 成交金額）
  python3 research/p7_gap.py eval   → research/reports/p7_gap.json

背景：網站每天 18:00 後才算出噴出名單，只能隔天開盤買。使用者擔心：隔天開盤先跳 5% 甚至鎖漲停，買不到或買貴。
想法（做法 2）：約 13:00 用盤中價格先算名單，當天 13:25～13:30 收盤競價就買。
這份研究只回答第一關：就算 13:00 的名單跟收盤後的完全一樣，「當天收盤價買」最多比「隔天開盤價買」多賺多少。
（13:00 名單會不會跟正式名單差很多，沒有盤中歷史資料，回測不了，要上線後記錄才知道。）

對象：網站預設清單——每天成交金額（前 20 日平均）5,000 萬以上、噴出模型排名最前面的 10 檔。
     另外也報告研究原本的「不限成交金額前 10 檔」，只供參考。
期間：2017 起 walk-forward 樣本外（跟 P6、網站同一套模型與特徵）。價格含息還原。

兩種買法（賣出規則完全相同：第 t+1～t+20 天內盤中碰到 +20% 就賣，開盤就跳過 +20% 用開盤價；沒碰到第 t+20 天收盤賣）：
  A. 隔天開盤買（現在的做法）：買價 = 第 t+1 天開盤。隔天開盤漲幅 ≥ 9.5%（視為開盤漲停）→ 買不到，那一格放現金。
  B. 當天收盤買（做法 2 的上限）：買價 = 第 t 天收盤。當天收盤漲幅 ≥ 9.5%（收盤漲停）→ 買不到，那一格放現金。
  組合：每 20 個交易日換一次，20 種起始日取中位數，扣來回成本（M.COST_ROUND），同 PROTOCOL 第 1 節。

事先定好的判斷標準（看結果前寫下）：
  主要：B 的年化中位數 − A 的年化中位數 ≥ 3 個百分點 → 值得往第二關（盤中名單記錄）做；
        不到 3 個百分點 → 不做做法 2，維持隔天開盤買。
  限價規則（次要）：隔天開盤漲超過 3% 或 5% 就不買（放現金，或改買下一個沒跳空的名次）。
        某個規則要同時做到「年化中位數比 A 多 1 個百分點以上」而且「命中率倍數仍 ≥ 2」才建議；都沒做到就建議不設限價。
  只報告、不判定：隔天開盤跳空的分布、開盤漲停的比例、研究原本「假設漲停也買得到」高估了多少、最大回撤。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M  # noqa: E402

TMP = os.environ.get("TW_TMP", "/tmp")
OOS = os.path.join(TMP, "p7_oos.pkl")
DEV = os.environ.get("TW_MARKET_DEVCACHE", os.path.join(TMP, "tw_load_all.pkl"))
H, TP, LIMIT = 20, 0.20, 0.095


def oos():
    import market
    if os.name == "nt":                       # Windows 是 spawn，改單程序
        class SerialPool:
            def __init__(self, *a, **k): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def imap_unordered(self, f, it, chunksize=1): return map(f, it)
        market.Pool = SerialPool
    fdf, _, _, _ = market.build()
    u = market.universe(fdf)[["date", "sid", "fwd", "lend", "excl", "kind", "liq", "maxg"] + M.FCOLS]
    del fdf
    u = u.sort_values(["date", "sid"]).reset_index(drop=True)
    u["fwd"] = u["maxg"]
    o = M.walk_forward(u, feats=M.FCOLS, verbose=False)
    o = o[["date", "sid", "pred"]].merge(u[["date", "sid", "liq"]], on=["date", "sid"], how="left")
    o.to_pickle(OOS)
    print("oos", len(o))


def _labels():
    """每檔每天：隔天開盤跳空、當天收盤漲幅、兩種買法照 +20% 停利規則的報酬與 20 天內最大漲幅"""
    import pickle
    with open(DEV, "rb") as fh:
        df = pickle.load(fh)[0]
    df = df[df["c"].notna()][["sid", "date", "o", "h", "c", "R"]]
    out = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date")
        n = len(g)
        if n < H + 2:
            continue
        tr = np.cumprod(1 + g["R"].fillna(0).values)
        f = tr / g["c"].values
        c = tr
        o = g["o"].values * f
        h = g["h"].values * f
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        h = np.where(np.isfinite(h) & (h > 0), h, c)
        h = np.maximum(h, np.maximum(o, c))
        res = {k: np.full(n, np.nan) for k in ("gap", "dchg", "tpA", "tpB", "mgA", "mgB")}
        for t in range(1, n - 1):
            j = min(n, t + 1 + H)
            hh, oo, cc = h[t + 1:j], o[t + 1:j], c[t + 1:j]
            res["gap"][t] = o[t + 1] / c[t] - 1
            res["dchg"][t] = c[t] / c[t - 1] - 1
            for key, e in (("A", o[t + 1]), ("B", c[t])):
                res["mg" + key][t] = hh.max() / e - 1
                hit = np.nonzero(hh >= e * (1 + TP))[0]
                if len(hit):
                    k = hit[0]
                    r = oo[k] / e - 1 if oo[k] >= e * (1 + TP) else TP
                else:
                    r = cc[-1] / e - 1
                res["tp" + key][t] = r
        # 還沒滿 20 天的（最後 20 天）不算
        valid = np.arange(n) + H < n
        for k in res:
            res[k][~valid] = np.nan
        out.append(pd.DataFrame({"sid": sid, "date": g["date"].values, **{k: v.astype("float32") for k, v in res.items()}}))
    return pd.concat(out, ignore_index=True)


def port(lists, dates, step=H):
    """lists[d] = 這一天 10 格的報酬（買不到的格子是 0，表示放現金；成本只算有買的格子）"""
    out = []
    for k in range(step):
        p, curve = 1.0, []
        for d in dates[k::step]:
            r = lists.get(d)
            if r is None:
                continue
            p *= 1 + r
            curve.append(p)
        cc = np.array(curve)
        yrs = len(cc) * step / 245
        out.append((cc[-1] ** (1 / yrs) - 1, float((cc / np.maximum.accumulate(cc) - 1).min())))
    a = np.array(out)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def evaluate():
    lab = _labels()
    o = pd.read_pickle(OOS)
    x = o.merge(lab, on=["date", "sid"], how="inner").dropna(subset=["tpA", "tpB", "gap", "dchg"])
    x = x.sort_values(["date", "pred"], ascending=[True, False])
    cost = M.COST_ROUND
    res = {"period": [x["date"].min(), x["date"].max()], "cost_round": cost}
    hit_all = x.groupby("date")["mgA"].apply(lambda v: (v >= TP).mean())

    for name, pool in (("web_5000", x[x["liq"] >= M.SURGE_LIQ]), ("all", x)):
        days = {d: g for d, g in pool.groupby("date", sort=True) if len(g) >= 30}
        dates = sorted(days)
        top = pd.concat([days[d].head(10) for d in dates])
        r = {"days": len(dates), "picks": len(top)}
        gp = top["gap"]
        r["gap"] = {"mean": float(gp.mean()), "median": float(gp.median()),
                    "p_up3": float((gp > 0.03).mean()), "p_up5": float((gp > 0.05).mean()),
                    "p_limit": float((gp >= LIMIT).mean()), "p_down": float((gp < 0).mean()),
                    "p_dn3": float((gp < -0.03).mean())}
        r["close_limit"] = float((top["dchg"] >= LIMIT).mean())

        def book(rule):
            lists, hits, n = {}, [], 0
            for d in dates:
                g = days[d]
                rets = []
                for row in rule(g):
                    if row is None:
                        rets.append(0.0)
                    else:
                        ret, mg = row
                        rets.append(ret - cost)
                        hits.append(mg >= TP)
                lists[d] = float(np.mean(rets)) if rets else 0.0
                n += sum(v is None for v in rule(g))
            hr = float(np.mean(hits)) if hits else np.nan
            return {"port": port(lists, dates), "hit": hr, "hit_ratio": hr / float(hit_all.loc[dates].mean()),
                    "skipped": n / (10 * len(dates))}

        def A_fill(g):     # 研究原本：假設漲停也買得到
            return [(t.tpA, t.mgA) for t in g.head(10).itertuples()]

        def A_real(g):
            return [None if t.gap >= LIMIT else (t.tpA, t.mgA) for t in g.head(10).itertuples()]

        def B_real(g):
            return [None if t.dchg >= LIMIT else (t.tpB, t.mgB) for t in g.head(10).itertuples()]

        def cap_cash(lim):
            return lambda g: [None if t.gap > lim else (t.tpA, t.mgA) for t in g.head(10).itertuples()]

        def cap_next(lim):
            def f(g):
                ok = [(t.tpA, t.mgA) for t in g.itertuples() if t.gap <= lim][:10]
                return ok + [None] * (10 - len(ok))
            return f

        rules = {"A_fill": A_fill, "A_real": A_real, "B_real": B_real,
                 "cap3_cash": cap_cash(0.03), "cap5_cash": cap_cash(0.05),
                 "cap3_next": cap_next(0.03), "cap5_next": cap_next(0.05)}
        r["rules"] = {k: book(f) for k, f in rules.items()}
        a = r["rules"]["A_real"]["port"]["cagr_med"]
        r["B_minus_A"] = r["rules"]["B_real"]["port"]["cagr_med"] - a
        r["by_year_gap_mean"] = top.groupby(top["date"].str[:4])["gap"].mean().round(4).to_dict()
        r["by_year_B_minus_A_trade"] = (top.assign(d=top["tpB"] - top["tpA"]).groupby(top["date"].str[:4])["d"].mean().round(4).to_dict())
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "rules"}, ensure_ascii=False))
        for k, v in r["rules"].items():
            print("   ", k, {a_: (round(b, 3) if isinstance(b, float) else b) for a_, b in v.items() if a_ != "port"},
                  {a_: round(b, 3) for a_, b in v["port"].items()})

    w = res["web_5000"]
    a = w["rules"]["A_real"]
    best = None
    for k in ("cap3_cash", "cap5_cash", "cap3_next", "cap5_next"):
        v = w["rules"][k]
        if v["port"]["cagr_med"] - a["port"]["cagr_med"] >= 0.01 and v["hit_ratio"] >= 2:
            if best is None or v["port"]["cagr_med"] > w["rules"][best]["port"]["cagr_med"]:
                best = k
    res["verdict"] = {"B_minus_A_pp": w["B_minus_A"] * 100, "go_stage2": bool(w["B_minus_A"] >= 0.03),
                      "limit_rule": best}
    print("VERDICT", res["verdict"])
    json.dump(res, open(os.path.join(HERE, "reports", "p7_gap.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"oos": oos, "eval": evaluate}[sys.argv[1]]()

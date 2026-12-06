"""P0-3：相對強弱持續性（對大盤）與產業相對強弱，全市場（P0-2b 的 B 股票池）上的配對比較。

  python3 research/p03_run.py wf base|rs|ind|ind_stable     → /tmp/p03_oos_<名稱>.pkl
  python3 research/p03_run.py report                        → research/reports/p03_results.json

版本（模型、標籤、股票池、驗證方式完全相同，只差特徵）：
  base       P0-2b 的 18 個價格特徵
  rs         base ＋ 相對大盤強弱的持續性：rs120、rs_cons（20/60/120 日有幾個比大盤強）、rs_acc（20 日相對強弱比 20 天前改善多少）
  ind        base ＋ 產業：產業 20/60 日平均報酬減全市場平均、產業 60 日強弱名次、個股 20/60 日報酬減同產業平均（不含自己）
  ind_stable 敏感度：2020 年後才新增的產業類別（綠能環保、數位雲端、運動休閒、居家生活）跟「其他」視為沒有產業，
             減少「用現在的分類回填過去」的影響
產業分類：FinMind 公司基本資料（目前的分類；下市公司保留最後的分類）。沒有分類的股票，產業特徵為缺值。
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
import engine as E  # noqa: E402
import model as M  # noqa: E402
import p02b_run as P  # noqa: E402
from p02b_build import PRICE_FEATS, LIQ  # noqa: E402

RS = ["rs120", "rs_cons", "rs_acc"]
IND = ["ind_r20", "ind_r60", "ind_rank60", "in_ind20", "in_ind60"]
NEW_CATS = {"綠能環保", "綠能環保類", "數位雲端", "數位雲端類", "運動休閒", "運動休閒類", "居家生活", "居家生活類", "其他", "電子工業", ""}
VERS = {"base": PRICE_FEATS, "rs": PRICE_FEATS + RS, "ind": PRICE_FEATS + IND, "ind_stable": PRICE_FEATS + IND}
CACHE = "/tmp/p03_fdf.pkl"


def build():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    f = pd.read_pickle("/tmp/p02b_fdf.pkl")
    f = f.sort_values(["sid", "date"]).reset_index(drop=True)
    # ---- 對大盤的相對強弱持續性
    mkp = pd.DataFrame(E.load("price_TAIEX.json"))
    ms = pd.Series(mkp["close"].values, index=mkp["date"].values)
    m120 = (ms / ms.shift(120) - 1)
    f["rs120"] = f["r120"] - f["date"].map(m120)
    f["rs_cons"] = (f[["rs20", "rs60", "rs120"]] > 0).sum(axis=1).where(f[["rs20", "rs60", "rs120"]].notna().all(axis=1))
    f["rs_acc"] = f["rs20"] - f.groupby("sid")["rs20"].shift(20)
    # ---- 產業
    info = E.load_info()
    f["ind"] = f["sid"].map(lambda s: info.get(s, {}).get("industry_category", ""))
    f.to_pickle(CACHE)
    return f


def add_industry(u, stable=False):
    """產業特徵只用「同一天、同一個股票池」的資料（當天收盤後就知道）"""
    u = u.copy()
    ind = u["ind"].where(~u["ind"].isin(NEW_CATS)) if stable else u["ind"].where(~u["ind"].isin({"", "電子工業"}))
    u["_ind"] = ind
    g = u.groupby(["date", "_ind"])
    for k in ("r20", "r60"):
        s, n = g[k].transform("sum"), g[k].transform("count")
        loo = (s - u[k]) / (n - 1)                                   # 同產業平均（不含自己）
        loo = loo.where(n >= 4)                                      # 同一天少於 4 檔的產業不算
        mkt = u.groupby("date")[k].transform("mean")
        u[f"ind_{k}"] = loo - mkt
        u[f"in_ind{k[1:]}"] = u[k] - loo
    im = u.dropna(subset=["_ind"]).groupby(["date", "_ind"]).agg(r60=("r60", "mean"), n=("r60", "count")).reset_index()
    im = im[im["n"] >= 4]
    im["ind_rank60"] = im.groupby("date")["r60"].rank(pct=True)
    u = u.merge(im[["date", "_ind", "ind_rank60"]], on=["date", "_ind"], how="left")
    return u


def universe(ver):
    f = build()
    u = f[(f["liq"] >= LIQ) & f["r120"].notna()].copy()      # 跟 P0-2b 的 B 完全相同
    if ver in ("ind", "ind_stable"):
        u = add_industry(u, stable=(ver == "ind_stable"))
    return u.reset_index(drop=True)


def run_wf(ver):
    u = universe(ver)
    oos = M.walk_forward(u, feats=VERS[ver])
    keep = ["date", "sid", "pred", "fwd", "kind", "excl"]
    oos[keep].to_pickle(f"/tmp/p03_oos_{ver}.pkl")
    if ver in ("ind", "ind_stable"):
        cov = float(u["ind_r20"].notna().mean())
        print(ver, "industry feature coverage", round(cov, 3), "industries", u["_ind"].nunique(), flush=True)
    print(ver, "rows", len(u), "oos", len(oos), flush=True)


def report():
    o = {v: pd.read_pickle(f"/tmp/p03_oos_{v}.pkl") for v in VERS if os.path.exists(f"/tmp/p03_oos_{v}.pkl")}
    out = {"single": {}, "paired": {}}
    for v, x in o.items():
        out["single"][v] = P.evaluate(x)
        print(v, "eval", flush=True)
    for v in ("rs", "ind", "ind_stable"):
        if v in o:
            r = C.paired(o["base"], o[v], "base", v)
            ok, why = C.verdict(r, "improve")
            out["paired"][v] = {"ic": r["ic"], "qs": r["qs"], "verdict": ok, "why": why,
                                "A": {k: r["A"][k] for k in ("cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst")},
                                "B": {k: r["B"][k] for k in ("cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst")}}
            print(v, ok, why, flush=True)
    with open(os.path.join(HERE, "reports", "p03_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "wf":
        run_wf(sys.argv[2])
    else:
        report()

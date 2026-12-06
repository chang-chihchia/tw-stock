"""P1b：分數高的股票抱 60 天 vs 抱 20 天（策略比較，不是模型比較）。

  python3 research/p1b_hold.py        → research/reports/p1b_results.json

事先定好的判定（看結果前寫下，見報告第 1 節）：
  「抱 60 天」要採用，必須同時成立：
    1. 逐年超額報酬（扣成本、比同一個股票池等權重），抱 60 天較好的年數 ≥ 7/10；
    2. 最大回撤（各起始日中位數）沒有比抱 20 天差超過 3 個百分點。
  主要依據：網站模型（119 檔、全部特徵）。全市場價格模型只當穩健性檢查。

策略：每 H 個交易日，買當天分數前 20%（80 分以上）的全部股票、等權重，抱 H 天；換股扣來回成本（依換掉的比例）。
比較對象：同一天同一個股票池全部股票等權重（不扣成本）。起始日有 H 種，全部都算。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import engine as E  # noqa: E402
import model as M  # noqa: E402


def site_oos():
    cache = "/tmp/p1b_site_oos.pkl"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    fdf = pd.read_pickle("/tmp/fdf.pkl")
    oos = M.walk_forward(fdf, verbose=False)
    # 60 日標籤：跟網站 20 日標籤同一套（這檔股票自己的第 60 個交易日、還原價），標籤區間碰到異常（減資等）就排除
    rows = []
    for sid in fdf["sid"].unique():
        p, _ = E.clean_and_check(sid)
        c = pd.Series(p["close"].values)
        ex = pd.Series(p["exclude"].values.astype(int))
        bad60 = ex[::-1].rolling(61, min_periods=1).max()[::-1].astype(bool)   # 第 i～i+60 列有沒有異常
        rows.append(pd.DataFrame({"sid": sid, "date": p["date"].values, "fwd60": (c.shift(-60) / c - 1).values,
                                  "bad60": bad60.values}))
    f60 = pd.concat(rows)
    o = oos[["date", "sid", "pred", "fwd"]].merge(f60, on=["date", "sid"], how="left")
    o.loc[o["bad60"].fillna(True), "fwd60"] = np.nan
    o.to_pickle(cache)
    return o


def strategy(o, fwd, H, top=0.2):
    o = o.dropna(subset=[fwd])
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    by = {d: g for d, g in o.groupby("date")}
    dates = sorted(by)
    runs = []
    for k in range(H):
        port = ew = 1.0
        prev, rows = None, []
        for d in dates[k::H]:
            g = by[d]
            rk = g["pred"].rank(pct=True)
            pick = set(g.loc[rk > 1 - top, "sid"])
            r = g[g["sid"].isin(pick)][fwd].mean()
            turn = 1.0 if prev is None else len(pick - prev) / max(len(pick), 1)
            prev = pick
            r -= turn * M.COST_ROUND
            ra = g[fwd].mean()
            port *= 1 + r
            ew *= 1 + ra
            rows.append((d, port, ew, r, ra, turn))
        cv = pd.DataFrame(rows, columns=["date", "port", "ew", "r", "ra", "turn"])
        yrs = len(cv) * H / 245
        mdd = lambda x: float((x / np.maximum.accumulate(x) - 1).min())
        yr = cv.assign(y=cv["date"].str[:4]).groupby("y").apply(
            lambda g: (np.prod(1 + g["r"]) - 1) - (np.prod(1 + g["ra"]) - 1), include_groups=False)
        runs.append({"cagr": cv["port"].iloc[-1] ** (1 / yrs) - 1, "ew": cv["ew"].iloc[-1] ** (1 / yrs) - 1,
                     "mdd": mdd(cv["port"].values), "turn": float(cv["turn"].iloc[1:].mean()),
                     "cost_year": float(cv["turn"].iloc[1:].mean() * M.COST_ROUND * 245 / H), "yex": yr})
    cg = np.array([x["cagr"] for x in runs])
    ex = np.array([x["cagr"] - x["ew"] for x in runs])
    years = sorted(set().union(*[x["yex"].index for x in runs]))
    yex = {y: float(np.median([x["yex"][y] for x in runs if y in x["yex"].index])) for y in years}
    return {"H": H, "cagr_med": float(np.median(cg)), "cagr_lo": float(cg.min()), "cagr_hi": float(cg.max()),
            "ew_med": float(np.median([x["ew"] for x in runs])),
            "excess_med": float(np.median(ex)), "excess_lo": float(ex.min()), "excess_hi": float(ex.max()),
            "mdd_med": float(np.median([x["mdd"] for x in runs])), "mdd_worst": float(min(x["mdd"] for x in runs)),
            "turn": float(np.median([x["turn"] for x in runs])), "cost_year": float(np.median([x["cost_year"] for x in runs])),
            "excess_year": yex}


def compare(a, b):
    ys = sorted(set(a["excess_year"]) & set(b["excess_year"]))
    d = {y: b["excess_year"][y] - a["excess_year"][y] for y in ys}
    better = sum(v > 0 for v in d.values())
    mdd_d = b["mdd_med"] - a["mdd_med"]
    ok = better >= 0.7 * len(ys) and mdd_d >= -0.03
    return {"diff_year": d, "better": better, "years": len(ys), "mdd_diff": mdd_d, "adopt": ok}


def main():
    out = {}
    o = site_oos()
    # 兩種持有天數用同一批樣本（20 日、60 日標籤都有）
    s = o.dropna(subset=["fwd", "fwd60"])
    out["site"] = {"h20": strategy(s, "fwd", 20), "h60": strategy(s, "fwd60", 60), "rows": int(len(s)),
                   "stocks": int(s["sid"].nunique())}
    out["site"]["cmp"] = compare(out["site"]["h20"], out["site"]["h60"])
    print("site", out["site"]["cmp"], flush=True)
    f = pd.read_pickle("/tmp/p1_oos_20.pkl")
    f = f[~f["excl60"]].dropna(subset=["fwd", "fwd60"])
    out["full"] = {"h20": strategy(f, "fwd", 20), "h60": strategy(f, "fwd60", 60), "rows": int(len(f))}
    out["full"]["cmp"] = compare(out["full"]["h20"], out["full"]["h60"])
    print("full", out["full"]["cmp"], flush=True)
    with open(os.path.join(HERE, "reports", "p1b_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()

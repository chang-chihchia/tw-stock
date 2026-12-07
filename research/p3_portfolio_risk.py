"""P3：持股整體風險的數字，事先驗證準不準（設計：research/design/2026-12-07_portfolio_risk.md）。

  python3 research/p3_portfolio_risk.py   → research/reports/p3_portfolio_risk.json

資料：官方日資料（含息報酬 R），2014 起；股票池＝當天前 20 日平均成交 ≥ 1,000 萬、至少 250 個交易日（跟網站分數同樣的流動性門檻），
      而且有產業別（產業別來自目前的月營收資料，所以已下市、查不到產業的股票不在抽樣裡 → 有倖存者偏差，報告裡寫明）。
停牌／下市期間：當天沒有報酬 → 當作 0（拿著現金），不會被丟掉。

事先定好的及格標準（寫在設計文件，看結果前）：
  T1 急跌估計：0050 在 20 個交易日內跌超過 8% 的每一波，在起點隨機組 5 檔等權重組合，
      估計跌幅＝Σ 權重 × beta（前 250 天對 0050）× 0050 跌幅；實際跌幅＝組合同期含息報酬。
      及格：估計和實際的相關 ≥ 0.5，且平均誤差（實際 − 估計）在 ±5 個百分點內。
  T2 相關性的持續：隨機兩檔、隨機日期，前 250 天的日報酬相關 vs 之後 60 天的相關；兩者跨配對的相關 ≥ 0.5。
  T3 產業集中：T1 的組合依「最大產業比例」分組，平均實際跌幅隨集中度單調變差，且最集中組比最分散組多跌 ≥ 3 個百分點。
  另外報告：最大產業比例 > 50% vs ≤ 50% 的差別（網站提醒的門檻）。
"""
import gzip
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reports", "p3_portfolio_risk.json")
DROP, WIN, BETA_N, N_PORT = -0.08, 20, 250, 2000


def load():
    cache = "/tmp/p3_wide.pkl"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    df, _ = pd.read_pickle("/tmp/hist_off.pkl")
    df = df[df["c"].notna()][["date", "sid", "R", "val"]]
    keep = df["sid"].str.match(r"^[1-9]\d{3}$") | (df["sid"] == "0050")
    df = df[keep]
    R = df.pivot(index="date", columns="sid", values="R").astype("float32")
    V = df.pivot(index="date", columns="sid", values="val").astype("float32")
    out = (R, V)
    pd.to_pickle(out, cache)
    return out


def industry():
    with gzip.open("/tmp/hist/info/all.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh).get("ind", {})


def episodes(b):
    """0050 在 20 個交易日內跌超過 8%：每一群取最深的那一段，群跟群之間至少隔 20 天"""
    cum = np.log1p(b.fillna(0)).cumsum()
    f20 = np.expm1(cum.shift(-WIN) - cum)
    hits = f20[f20 <= DROP]
    eps, last = [], None
    for d, v in hits.items():
        i = b.index.get_loc(d)
        if last is not None and i - last[1] <= WIN:
            if v < last[2]:
                eps[-1] = (d, i, v)
                last = eps[-1]
            continue
        eps.append((d, i, v))
        last = eps[-1]
    return eps


def main():
    R, V = load()
    ind = industry()
    dates = R.index
    b = R["0050"]
    liq = V.rolling(20, min_periods=20).mean().shift(1)
    nd = R.notna().cumsum()
    rng = np.random.default_rng(0)
    res = {"episodes": [], "t1": {}, "t2": {}, "t3": {}}
    rows = []
    for d, i, v in episodes(b):
        if i < BETA_N + 1 or dates[i] < "2015-01-01":
            continue
        pool = [s for s in R.columns if s != "0050" and s in ind and liq.iloc[i].get(s, 0) >= 1e7 and nd.iloc[i - 1].get(s, 0) >= BETA_N]
        if len(pool) < 50:
            continue
        hist = R.iloc[i - BETA_N:i]
        bh = hist["0050"].fillna(0).values
        beta = {}
        for s in pool:
            x = hist[s].fillna(0).values
            beta[s] = float(np.cov(x, bh)[0, 1] / np.var(bh, ddof=1))
        fut = R.iloc[i + 1:i + 1 + WIN]
        real = {s: float(np.prod(1 + fut[s].fillna(0).values) - 1) for s in pool}
        bret = float(np.prod(1 + fut["0050"].fillna(0).values) - 1)
        by_ind = {}
        for s in pool:
            by_ind.setdefault(ind[s], []).append(s)
        big = [k for k, a in by_ind.items() if len(a) >= 5]
        for n in range(N_PORT):
            k = n % 5                       # 0~4 檔來自同一個產業以外，其他隨機 → 集中度從 20% 到 100% 都有
            if k == 0:
                pick = list(rng.choice(pool, 5, replace=False))
            else:
                g = by_ind[big[rng.integers(len(big))]]
                same = list(rng.choice(g, k + 1, replace=False))
                rest = [s for s in pool if s not in same]
                pick = same + list(rng.choice(rest, 4 - k, replace=False))
            share = max(pd.Series([ind[s] for s in pick]).value_counts()) / 5
            est = float(np.mean([beta[s] for s in pick]) * bret)
            act = float(np.mean([real[s] for s in pick]))
            rows.append((dates[i], est, act, share, bret))
        res["episodes"].append({"start": dates[i], "end": dates[min(i + WIN, len(dates) - 1)], "etf": bret, "pool": len(pool)})
        print(dates[i], round(bret, 3), len(pool))
    t = pd.DataFrame(rows, columns=["start", "est", "act", "share", "etf"])
    err = t["act"] - t["est"]
    per = t.groupby("start").apply(lambda g: g["est"].corr(g["act"]))
    res["t1"] = {"n": int(len(t)), "episodes": int(t["start"].nunique()), "corr": float(t["est"].corr(t["act"])),
                 "corr_within_episode_median": float(per.median()), "mean_err": float(err.mean()), "mae": float(err.abs().mean()),
                 "err_p10_p90": [float(err.quantile(.1)), float(err.quantile(.9))],
                 "pass": bool(t["est"].corr(t["act"]) >= 0.5 and abs(err.mean()) <= 0.05)}
    # 估計會不會偏樂觀：依 0050 跌幅分組
    t["etf_bin"] = pd.cut(t["etf"], [-1, -0.15, -0.10, 0])
    res["t1"]["by_etf_drop"] = {str(k): {"mean_est": float(g["est"].mean()), "mean_act": float(g["act"].mean()), "n": int(len(g))}
                                for k, g in t.groupby("etf_bin", observed=True)}
    # T3
    g = t.groupby("share")["act"].agg(["mean", "count"])
    vals = g["mean"].values
    t.to_pickle("/tmp/p3_t1.pkl")
    # 事後加做（不列入判定）：集中度影響的是「最壞的情況」嗎 → 每組的第 10 百分位、標準差
    tail = t.groupby("share")["act"].agg(p10=lambda x: x.quantile(.1), sd="std")
    res["t3_posthoc_tail"] = {f"{k:.1f}": {"p10": float(r["p10"]), "sd": float(r["sd"])} for k, r in tail.iterrows()}
    res["t3"] = {"by_share": {f"{k:.1f}": {"mean_act": float(r["mean"]), "n": int(r["count"])} for k, r in g.iterrows()},
                 "monotonic_worse": bool(all(np.diff(vals) <= 0.002)), "top_minus_bottom": float(vals[-1] - vals[0]),
                 "gt50_vs_le50": float(t[t["share"] > 0.5]["act"].mean() - t[t["share"] <= 0.5]["act"].mean()),
                 "pass": bool(all(np.diff(vals) <= 0.002) and vals[-1] - vals[0] <= -0.03)}
    # T2
    cand = [s for s in R.columns if s != "0050" and s in ind]
    pairs = []
    idx = np.arange(BETA_N, len(dates) - 61)
    idx = idx[dates[idx] >= "2015-01-01"]
    while len(pairs) < 20000:
        i = int(rng.choice(idx))
        a, c = rng.choice(cand, 2, replace=False)
        x0, y0 = R[a].iloc[i - BETA_N:i], R[c].iloc[i - BETA_N:i]
        x1, y1 = R[a].iloc[i:i + 60], R[c].iloc[i:i + 60]
        if x0.notna().sum() < 200 or y0.notna().sum() < 200 or x1.notna().sum() < 50 or y1.notna().sum() < 50:
            continue
        if liq.iloc[i].get(a, 0) < 1e7 or liq.iloc[i].get(c, 0) < 1e7:
            continue
        pairs.append((x0.corr(y0), x1.corr(y1), ind[a] == ind[c]))
    p = pd.DataFrame(pairs, columns=["before", "after", "same_ind"]).dropna()
    res["t2"] = {"n": int(len(p)), "corr": float(p["before"].corr(p["after"])),
                 "same_ind_after": float(p[p["same_ind"]]["after"].mean()), "diff_ind_after": float(p[~p["same_ind"]]["after"].mean()),
                 "top_decile_before": float(p["before"].quantile(.9)),
                 "top_decile_after_mean": float(p[p["before"] >= p["before"].quantile(.9)]["after"].mean()),
                 "pass": bool(p["before"].corr(p["after"]) >= 0.5)}
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("t1", "t2", "t3", "t3_posthoc_tail")}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()

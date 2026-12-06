"""P0-2 第二步：119 檔（A）vs 全市場（B），同一套價格特徵、官方含息 20 日標籤、walk-forward、PROTOCOL 比較方式。

  python3 research/p02b_run.py wf A|B|B_delist30     → /tmp/p02b_oos_<名稱>.pkl
  python3 research/p02b_run.py report               → research/reports/p02b_results.json
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M  # noqa: E402
from p02b_build import PRICE_FEATS, LIQ  # noqa: E402

BOOT = 2000


def universe(name):
    f = pd.read_pickle("/tmp/p02b_fdf.pkl")
    mine = set(os.path.basename(x)[6:-5] for x in glob.glob(os.path.join(HERE, "..", "raw", "price_*.json")))
    base = f[(f["liq"] >= LIQ) & f["r120"].notna()].copy()          # 同一套條件：前 20 日平均成交額 ≥ 1,000 萬、至少 120 個交易日
    if name == "A":
        base = base[base["sid"].isin(mine)]
    if name == "B_delist30":
        m = base["kind"] == "delisted"
        base.loc[m, "fwd"] = (1 + base.loc[m, "fwd"]) * 0.7 - 1       # 敏感度：期間內下市的樣本再扣 30%
    return base.reset_index(drop=True)


def run_wf(name):
    df = universe(name)
    t = time.time()
    oos = M.walk_forward(df, feats=PRICE_FEATS)
    print(name, "rows", len(df), "oos", len(oos), f"{(time.time()-t)/60:.1f} min", flush=True)
    oos[["date", "sid", "pred", "fwd", "kind", "excl"]].to_pickle(f"/tmp/p02b_oos_{name}.pkl")


# ---------------------------------------------------------------- 評估
def daily(o):
    o = o.dropna(subset=["fwd"])
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    g = o.groupby("date")
    ic = g.apply(lambda x: x["pred"].rank().corr(x["fwd"].rank()), include_groups=False)
    q = g["pred"].rank(pct=True)
    top = o[q > 0.8].groupby("date")["fwd"].mean()
    bot = o[q <= 0.2].groupby("date")["fwd"].mean()
    return pd.DataFrame({"ic": ic, "qs": top - bot}).dropna()


def boot_mean(x, rng, block="M"):
    import compare as _C
    m = x.groupby(_C.blocks(x.index, block))
    sums, cnts = m.sum().values, m.size().values
    idx = rng.integers(0, len(sums), size=(BOOT, len(sums)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def top10(o, top=10, step=20):
    """每 20 個交易日換股、買前 10 名（扣來回成本）；同時算同一個股票池的等權重（不扣成本）。20 種起始日都算。"""
    o = o.dropna(subset=["fwd"])
    by = {d: g for d, g in o.groupby("date")}
    dates = sorted(by)
    runs = []
    for k in range(step):
        port = ew = 1.0
        prev, rows = set(), []
        for d in dates[k::step]:
            g = by[d]
            if len(g) < 30:
                continue
            pick = set(g.nlargest(top, "pred")["sid"])
            r = g[g["sid"].isin(pick)]["fwd"].mean() - (len(pick - prev) / top if prev else 1.0) * M.COST_ROUND
            prev = pick
            ra = g["fwd"].mean()
            port *= 1 + r
            ew *= 1 + ra
            rows.append((d, port, ew, r, ra))
        cv = pd.DataFrame(rows, columns=["date", "port", "ew", "r", "ra"])
        yrs = (pd.Timestamp(cv["date"].iloc[-1]) - pd.Timestamp(cv["date"].iloc[0])).days / 365.25
        mdd = lambda x: float((x / np.maximum.accumulate(x) - 1).min())
        yr = cv.assign(y=cv["date"].str[:4]).groupby("y").apply(
            lambda g: pd.Series({"port": np.prod(1 + g["r"]) - 1, "ew": np.prod(1 + g["ra"]) - 1}), include_groups=False)
        runs.append({"cagr": cv["port"].iloc[-1] ** (1 / yrs) - 1, "ew": cv["ew"].iloc[-1] ** (1 / yrs) - 1,
                     "mdd": mdd(cv["port"].values), "ew_mdd": mdd(cv["ew"].values), "year": yr})
    cg = np.array([x["cagr"] for x in runs])
    ex = np.array([x["cagr"] - x["ew"] for x in runs])
    mid = runs[int(np.argmin(np.abs(cg - np.median(cg))))]
    years = sorted(set().union(*[x["year"].index for x in runs]))
    ex_year = {y: float(np.median([x["year"].loc[y, "port"] - x["year"].loc[y, "ew"] for x in runs if y in x["year"].index])) for y in years}
    return {"cagr_med": float(np.median(cg)), "cagr_lo": float(cg.min()), "cagr_hi": float(cg.max()),
            "ew_med": float(np.median([x["ew"] for x in runs])),
            "excess_med": float(np.median(ex)), "excess_lo": float(ex.min()), "excess_hi": float(ex.max()),
            "mdd_med": float(np.median([x["mdd"] for x in runs])), "mdd_worst": float(min(x["mdd"] for x in runs)),
            "ew_mdd_med": float(np.median([x["ew_mdd"] for x in runs])),
            "excess_year_med": ex_year, "excess_years_pos": int(sum(v > 0 for v in ex_year.values())), "n_years": len(ex_year)}


def evaluate(o, seed=0, step=20, block="M"):
    d = daily(o)
    rng = np.random.default_rng(seed)
    y = d.groupby(d.index.str[:4]).mean()
    res = {"ic": float(d["ic"].mean()), "ic_ci": boot_mean(d["ic"], rng, block), "ic_pos_days": float((d["ic"] > 0).mean()),
           "qs": float(d["qs"].mean()), "qs_ci": boot_mean(d["qs"], rng, block),
           "ic_year": y["ic"].to_dict(), "qs_year": y["qs"].to_dict(), "ic_years_pos": int((y["ic"] > 0).sum()),
           "stocks_per_day": float(o.groupby("date").size().median()), "rows": int(len(o)), "stocks": int(o["sid"].nunique())}
    res.update(top10(o, step=step))
    return res


def report():
    out = {}
    mine = set(os.path.basename(x)[6:-5] for x in glob.glob(os.path.join(HERE, "..", "raw", "price_*.json")))
    for name in ("A", "B", "B_delist30"):
        p = f"/tmp/p02b_oos_{name}.pkl"
        if not os.path.exists(p):
            continue
        o = pd.read_pickle(p)
        out[name] = evaluate(o)
        out[name]["kinds"] = o["kind"].value_counts().to_dict()
        print(name, "done", flush=True)
        if name == "B":
            c = o.copy()
            c["fwd"] = c["fwd"].clip(-0.5, 1.0)
            out["B_clip"] = evaluate(c)
            out["B_on119"] = evaluate(o[o["sid"].isin(mine)])
            print("extras done", flush=True)
    with open(os.path.join(HERE, "reports", "p02b_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "wf":
        run_wf(sys.argv[2])
    else:
        report()

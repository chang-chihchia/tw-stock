"""P1e：進場價格假設。分數是收盤後才算出來的，實際最早只能「隔天開盤」買。

  python3 research/p1e_exec.py site|full|report

三種假設（判斷都在第 t 天收盤後）：
  close      第 t 天收盤買、第 t+H 天收盤賣（原本的回測）
  open       第 t+1 天開盤買、第 t+1+H 天開盤賣（實際做得到）
  open_slip  同 open，每次買賣再多付 0.1%（來回 0.2%）的價差成本
比較：IC、分數最高 20% 比同日平均多賺、校準最高組、P1b 的「每 20 天換 vs 抱 60 天」策略。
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
import compare as C  # noqa: E402

SLIP = 0.001
OUT = os.path.join(HERE, "reports", "p1e_exec.json")


def site_labels():
    """網站模型：開盤進出的 20／60 日報酬（網站本來的還原價；區間內有異常就排除）"""
    o = pd.read_pickle("/tmp/p1b_site_oos.pkl")
    rows = []
    for sid in o["sid"].unique():
        p, _ = E.clean_and_check(sid)
        op = pd.Series(p["open"].values, dtype=float)
        ex = pd.Series(p["exclude"].values.astype(int))
        d = {"sid": sid, "date": p["date"].values}
        for H in (20, 60):
            ent, xit = op.shift(-1), op.shift(-(1 + H))
            bad = ex[::-1].rolling(H + 2, min_periods=1).max()[::-1].astype(bool)
            d[f"o{H}"] = (xit / ent - 1).where(~bad).values
        rows.append(pd.DataFrame(d))
    return o.merge(pd.concat(rows), on=["date", "sid"], how="left")


def full_labels():
    """全市場：官方含息報酬；開盤價用同一天的還原比例。出場日沒成交用最後一次成交收盤（下市＝最後成交）"""
    f = pd.read_pickle("/tmp/p1_oos_20.pkl")
    df, _ = pd.read_pickle("/tmp/hist_off.pkl")
    df = df[df["sid"].isin(set(f["sid"]))]
    cal = sorted(df["date"].unique())
    out = []
    for sid, g in df.groupby("sid"):
        g = g.set_index("date").reindex(cal)
        tr = (1 + g["R"].where(g["c"].notna()).fillna(0)).cumprod()
        adj = tr / g["c"]
        oadj = (g["o"] * adj).where(g["c"].notna())
        trc = tr.where(g["c"].notna()).ffill()
        first = g["c"].first_valid_index()
        d = {"sid": sid, "date": np.array(cal)}
        for H in (20, 60):
            ent = oadj.shift(-1)
            xo = oadj.shift(-(1 + H))
            xc = trc.shift(-(1 + H))
            xit = xo.where(xo.notna(), xc)
            d[f"o{H}"] = (xit / ent - 1).values
        x = pd.DataFrame(d)
        out.append(x[x["date"] >= first])
    lab = pd.concat(out)
    f = f.merge(lab, on=["date", "sid"], how="left")
    f.loc[f["excl"], "o20"] = np.nan
    f.loc[f["excl60"], "o60"] = np.nan
    return f


def strategy(o, fwd, H, cost, top=0.2):
    """P1b 的策略：每 H 天買分數前 20% 全部、等權重，換股依換掉的比例扣成本；H 種起始日都算"""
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
            r -= turn * cost
            ra = g[fwd].mean()
            port *= 1 + r
            ew *= 1 + ra
            rows.append((d, r, ra))
        cv = pd.DataFrame(rows, columns=["date", "r", "ra"])
        yrs = len(cv) * H / 245
        pc = np.cumprod(1 + cv["r"].values)
        yr = cv.assign(y=cv["date"].str[:4]).groupby("y").apply(
            lambda g: (np.prod(1 + g["r"]) - 1) - (np.prod(1 + g["ra"]) - 1), include_groups=False)
        runs.append({"ex": pc[-1] ** (1 / yrs) - np.prod(1 + cv["ra"].values) ** (1 / yrs),
                     "mdd": float((pc / np.maximum.accumulate(pc) - 1).min()), "yex": yr})
    ex = np.array([x["ex"] for x in runs])
    years = sorted(set().union(*[x["yex"].index for x in runs]))
    return {"excess_med": float(np.median(ex)), "excess_lo": float(ex.min()), "excess_hi": float(ex.max()),
            "mdd_med": float(np.median([x["mdd"] for x in runs])),
            "excess_year": {y: float(np.median([x["yex"][y] for x in runs if y in x["yex"].index])) for y in years}}


def q5(o, fwd, block="M"):
    o = o.dropna(subset=[fwd]).copy()
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    g = o.groupby("date")
    o["rk"] = g["pred"].rank(pct=True)
    o["ex"] = o[fwd] - g[fwd].transform("mean")
    ic = g.apply(lambda x: x["pred"].rank().corr(x[fwd].rank()), include_groups=False)
    top = o[o["rk"] > 0.8].groupby("date")["ex"].mean()
    rng = np.random.default_rng(0)
    y = top.groupby(top.index.str[:4]).mean()
    return {"ic": float(ic.mean()), "q5_ex": float(top.mean()), "q5_ci": C.boot_ci(top, rng, block),
            "q5_years_pos": int((y > 0).sum()), "years": int(len(y)), "n": int(len(o))}


def evaluate(o):
    # 三種假設用同一批樣本（三種標籤都有）
    s20 = o.dropna(subset=["fwd", "o20"])
    s60 = o.dropna(subset=["fwd60", "o60"])
    res = {"rows20": int(len(s20)), "rows60": int(len(s60))}
    res["q5_20"] = {"close": q5(s20, "fwd"), "open": q5(s20, "o20")}
    res["q5_60"] = {"close": q5(s60, "fwd60", "Q"), "open": q5(s60, "o60", "Q")}
    s = o.dropna(subset=["fwd", "o20", "fwd60", "o60"])
    res["strategy"] = {}
    for nm, f20, f60, cost in (("close", "fwd", "fwd60", M.COST_ROUND), ("open", "o20", "o60", M.COST_ROUND),
                               ("open_slip", "o20", "o60", M.COST_ROUND + 2 * SLIP)):
        res["strategy"][nm] = {"h20": strategy(s, f20, 20, cost), "h60": strategy(s, f60, 60, cost)}
        print(nm, {h: round(v["excess_med"] * 100, 2) for h, v in res["strategy"][nm].items()}, flush=True)
    return res


def main(which):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if which == "site":
        out["site"] = evaluate(site_labels())
    elif which == "full":
        out["full"] = evaluate(full_labels())
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in out.get(which, {}).items() if k != "strategy"}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])

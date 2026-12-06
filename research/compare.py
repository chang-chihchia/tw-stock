"""研究用：兩個版本的樣本外比較（規則見 research/PROTOCOL.md）

用法（在 repo 根目錄）：
  python3 research/compare.py dump            # 跑一次 engine，把特徵表存到 /tmp/fdf.pkl
  其他實驗在自己的腳本裡 import 這個檔案：
      A = wf(fdf, make=...);  B = wf(fdf, make=...)
      rep = paired(A, B, "舊", "新");  print(fmt(rep))
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import model as M  # noqa: E402

FDF = "/tmp/fdf.pkl"
BOOT = 2000
NONINF = -0.010   # 正確性修正：IC 可接受的最大退步（PROTOCOL v2）
WORST_FLAG = -0.05   # 最差起始日回撤惡化超過 5pp 要在報告說明


def dump():
    import engine

    def grab(fdf, *a, **k):
        fdf.to_pickle(FDF)
        raise SystemExit("saved " + FDF)
    M.walk_forward = grab
    try:
        engine.main()
    except SystemExit as e:
        print(e)


def wf(fdf, **kw):
    return M.walk_forward(fdf, verbose=False, **kw)


def daily(oos):
    """每天的 IC（分數排名 vs 20 日後報酬排名）、Q5−Q1（最高 20% 減最低 20% 的 20 日報酬）"""
    o = oos.dropna(subset=["fwd"])
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    g = o.groupby("date")
    ic = g.apply(lambda x: x["pred"].rank().corr(x["fwd"].rank()), include_groups=False)
    q = g["pred"].rank(pct=True)
    top = o[q > 0.8].groupby("date")["fwd"].mean()
    bot = o[q <= 0.2].groupby("date")["fwd"].mean()
    return pd.DataFrame({"ic": ic, "qs": top - bot}).dropna()


def top10(oos, top=10, step=20):
    """每 20 個交易日換股、買前 10 名（扣來回成本）。起始日有 20 種選法，每種都算，回傳年化與最大回撤的分布。"""
    o = oos.dropna(subset=["fwd"])
    by = {d: g for d, g in o.groupby("date")}
    dates = sorted(by)
    out = []
    for k in range(step):
        port, prev, curve = 1.0, set(), []
        for d in dates[k::step]:
            g = by[d]
            if len(g) < 30:
                continue
            pick = set(g.nlargest(top, "pred")["sid"])
            r = g[g["sid"].isin(pick)]["fwd"].mean() - (len(pick - prev) / top if prev else 1.0) * M.COST_ROUND
            prev = pick
            port *= 1 + r
            curve.append(port)
        yrs = len(curve) * step / 245
        c = np.array(curve)
        out.append((c[-1] ** (1 / yrs) - 1, float((c / np.maximum.accumulate(c) - 1).min())))
    a = np.array(out)
    return {"cagr_med": float(np.median(a[:, 0])), "cagr_lo": float(a[:, 0].min()), "cagr_hi": float(a[:, 0].max()),
            "mdd_med": float(np.median(a[:, 1])), "mdd_worst": float(a[:, 1].min())}


def blocks(idx, block="M"):
    """區塊鍵：M＝月（20 日標籤）；Q＝季（60 日標籤重疊更久，用季）"""
    if block == "Q":
        return idx.str[:4] + "Q" + ((idx.str[5:7].astype(int) - 1) // 3).astype(str)
    return idx.str[:7]


def boot_ci(diff, rng, block="M"):
    """以「月」（或季）為區塊重抽（20 日報酬彼此重疊，逐日抽會低估不確定性）"""
    m = diff.groupby(blocks(diff.index, block))
    sums, cnts = m.sum().values, m.size().values
    idx = rng.integers(0, len(sums), size=(BOOT, len(sums)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarize(oos, step=20):
    d = daily(oos)
    y = d.groupby(d.index.str[:4]).mean()
    return {"ic": float(d["ic"].mean()), "qs": float(d["qs"].mean()),
            "ic_year": y["ic"].to_dict(), "qs_year": y["qs"].to_dict(), **top10(oos, step=step), "_d": d}


def paired(A, B, na="A", nb="B", seed=0, step=20, block="M"):
    """step：換股間隔（要等於標籤天數，否則報酬會重疊計算）；block：bootstrap 區塊"""
    sa, sb = summarize(A, step), summarize(B, step)
    da, db = sa.pop("_d"), sb.pop("_d")
    j = da.join(db, lsuffix="_a", rsuffix="_b", how="inner")
    rng = np.random.default_rng(seed)
    res = {"names": (na, nb), "A": sa, "B": sb}
    for k in ("ic", "qs"):
        diff = j[f"{k}_b"] - j[f"{k}_a"]
        yd = diff.groupby(diff.index.str[:4]).mean()
        res[k] = {"diff": float(diff.mean()), "ci": boot_ci(diff, rng, block),
                  "years_better": int((yd > 0).sum()), "years": int(len(yd)), "by_year": yd.to_dict()}
    return res


def verdict(r, kind="improve"):
    """PROTOCOL.md 的採用規則。kind="improve"：要證明變好；kind="fix"：正確性修正，只要沒有明顯變差"""
    ic, mdd_d = r["ic"], r["B"]["mdd_med"] - r["A"]["mdd_med"]
    mdd_ok = mdd_d >= -0.03
    if kind == "fix":
        ni = ic["ci"][0] >= NONINF
        ok = ni and mdd_ok
        why = (f"IC 差值信賴區間下限 {ic['ci'][0]:+.4f} ≥ {NONINF}（非劣性成立）" if ni
               else f"IC 差值信賴區間下限 {ic['ci'][0]:+.4f} < {NONINF}（無法排除明顯退步）")
    else:
        sig = ic["ci"][0] > 0 or ic["years_better"] >= 0.7 * ic["years"]
        ok = sig and mdd_ok
        why = "IC 信賴區間不含 0 或 ≥7/10 年較好" if sig else "IC 提升不夠確定"
    if not mdd_ok:
        why += f"；但最大回撤中位數惡化 {mdd_d*100:.1f}pp（> 3pp）"
    wd = r["B"]["mdd_worst"] - r["A"]["mdd_worst"]
    if wd < WORST_FLAG:
        why += f"。⚠ 最差起始日回撤惡化 {wd*100:.1f}pp（> 5pp），報告須說明原因"
    return ok, why


def fmt(r, kind="improve"):
    na, nb = r["names"]
    A, B = r["A"], r["B"]
    p = lambda x: f"{x*100:.2f}"
    L = [f"| 指標 | {na} | {nb} | 差（{nb}−{na}） | 95% 信賴區間 | 較好的年數 |", "|---|---|---|---|---|---|"]
    for k, lab, f in (("ic", "IC", lambda x: f"{x:.4f}"), ("qs", "Q5−Q1（20 日，%）", p)):
        c = r[k]
        L.append(f"| {lab} | {f(A[k])} | {f(B[k])} | {f(c['diff'])} | {f(c['ci'][0])} ～ {f(c['ci'][1])} | {c['years_better']}/{c['years']} |")
    L.append(f"| 前 10 名年化（20 種起始日中位數，最低～最高） | {p(A['cagr_med'])}%（{p(A['cagr_lo'])}～{p(A['cagr_hi'])}） | "
             f"{p(B['cagr_med'])}%（{p(B['cagr_lo'])}～{p(B['cagr_hi'])}） | {p(B['cagr_med']-A['cagr_med'])}pp | — | — |")
    L.append(f"| 前 10 名最大回撤（中位數／最差） | {p(A['mdd_med'])}% / {p(A['mdd_worst'])}% | {p(B['mdd_med'])}% / {p(B['mdd_worst'])}% | "
             f"{p(B['mdd_med']-A['mdd_med'])}pp | — | — |")
    L.append("")
    L.append("逐年 IC：")
    L.append("| 年 | " + " | ".join(sorted(A["ic_year"])) + " |")
    L.append("|---|" + "---|" * len(A["ic_year"]))
    for nm, s in ((na, A), (nb, B)):
        L.append(f"| {nm} | " + " | ".join(f"{s['ic_year'][y]:.3f}" for y in sorted(s["ic_year"])) + " |")
    ok, why = verdict(r, kind)
    L.append("")
    L.append(f"判定（{'正確性修正' if kind == 'fix' else '效果改進'}規則）：{'採用' if ok else '不採用'} — {why}")
    return "\n".join(L)


if __name__ == "__main__":
    if sys.argv[1:] == ["dump"]:
        dump()

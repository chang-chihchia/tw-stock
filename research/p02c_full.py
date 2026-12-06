"""P0-2 第三步：全市場「價格＋法人＋營收＋估值」（跟網站同一組 29 個特徵）vs 只有價格（18 個）。

  python3 research/p02c_full.py build        → /tmp/p02c_extra.pkl（每檔每天的法人／營收／估值特徵）
  python3 research/p02c_full.py wf <版本>     → /tmp/p02c_oos_<版本>.pkl   版本：base full inst rev val
  python3 research/p02c_full.py report       → research/reports/p02c_results.json

特徵用 model.features 原本的程式算（同一套轉換，例如營收要等隔月 11 日才算公布）。
資料來源：證交所 T86／BWIBBU、櫃買中心法人／本益比（官方每日表），月營收（FinMind）。
法人「涵蓋期間」用市場層級：上市從 2014-01-02、上櫃從 2014-12-01（櫃買的 API 沒有更早的資料）；期間內官方表沒列＝那天沒買賣（0）。
"""
import glob
import gzip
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
import p03_run as P3  # noqa: E402
from p02b_build import PRICE_FEATS  # noqa: E402

HIST = "/tmp/hist"
INST = ["f5", "f20", "t5", "t20"]
REV = ["rev_yoy", "rev_yoy3", "rev_acc"]
VAL = ["pe_pct", "ey", "pbr", "dy"]
EXTRA = INST + REV + VAL
VERS = {"base": PRICE_FEATS, "full": PRICE_FEATS + EXTRA, "inst": PRICE_FEATS + INST,
        "rev": PRICE_FEATS + REV, "val": PRICE_FEATS + VAL}
COVER = {"tw": "2014-01-02", "tp": "2014-12-01"}


def _days(name):
    for f in sorted(glob.glob(os.path.join(HIST, name, "*.json.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            yield from json.load(fh)["days"].items()


def build():
    df, _ = pd.read_pickle("/tmp/hist_off.pkl")
    df = df[df["sid"].str.match(r"^[1-9]\d{3}$") & df["c"].notna() & (df["vol"] > 0)]
    first_mkt = df.sort_values("date").groupby("sid")["mkt"].first().to_dict()
    inst, per = {}, {}
    for mk in ("tw", "tp"):
        for d, rows in _days(f"{mk}_inst"):
            for s, v in rows.items():
                inst.setdefault(s, {})[d] = v
        for d, rows in _days(f"{mk}_pe"):
            for s, v in rows.items():
                per.setdefault(s, {})[d] = [v[0], v[2], v[1]]     # 存的是 [本益比, 殖利率, 淨值比] → 網站順序 [本益比, 淨值比, 殖利率]
    last_inst = max(d for d, _ in _days("tw_inst"))
    rev = {}
    for k in range(3):
        with gzip.open(os.path.join(HIST, f"rev{k}", "all.json.gz"), "rt", encoding="utf-8") as fh:
            for s, v in json.load(fh)["rev"].items():
                rev[s] = [{"revenue_year": y, "revenue_month": m, "revenue": r} for y, m, r in v]
    mkp = pd.DataFrame(E.load("price_TAIEX.json"))
    mk = pd.DataFrame({"date": mkp["date"], "mc": mkp["close"]})
    out = []
    for sid, g in df.groupby("sid"):
        g = g.sort_values("date")
        n = len(g)
        c = g["c"].values.astype(float)
        p = pd.DataFrame({"date": g["date"].values, "close": c, "ma20": c, "ma60": c, "atr": c * 0.0 + 1, "volume": g["vol"].values,
                          "rsi": 50.0, "k": 50.0, "pos60": 0.5, "exclude": False})
        ins = dict(inst.get(sid, {}))
        lo = COVER[first_mkt.get(sid, "tw")]
        dates = p["date"].values
        lo_d = next((d for d in dates if d >= lo), None)
        if lo_d and dates[-1] >= lo_d:
            ins.setdefault(lo_d, [0, 0, 0])                    # 讓涵蓋期間從市場資料開始，而不是這檔第一次有法人交易
            hi_d = max(d for d in dates if d <= last_inst)
            ins.setdefault(hi_d, [0, 0, 0])
        ins = {d: [np.nan if x is None else x for x in v] for d, v in ins.items()}
        f = M.features(p, mk, per.get(sid, {}), ins, rev.get(sid, []), np.zeros(n))
        f = f[["date"] + EXTRA].copy()
        f["sid"] = sid
        out.append(f)
    x = pd.concat(out, ignore_index=True)
    x.to_pickle("/tmp/p02c_extra.pkl")
    print("rows", len(x), "coverage", {k: round(float(x[k].notna().mean()), 3) for k in EXTRA}, flush=True)


def universe():
    u = P3.universe("base")
    x = pd.read_pickle("/tmp/p02c_extra.pkl")
    u = u.merge(x, on=["sid", "date"], how="left")
    return u.sort_values(["date", "sid"]).reset_index(drop=True)


def run_wf(v):
    u = universe()
    # 記憶體：只留需要的欄位、特徵轉 float32（29 個特徵 × 260 萬筆，float64 會被系統砍掉）
    u = u[["date", "sid", "fwd", "lend", "excl", "kind"] + VERS[v]].copy()
    u[VERS[v]] = u[VERS[v]].astype("float32")
    oos = M.walk_forward(u, feats=VERS[v], verbose=False)
    oos[["date", "sid", "pred", "fwd", "kind", "excl"]].to_pickle(f"/tmp/p02c_oos_{v}.pkl")
    print(v, "rows", len(u), "oos", len(oos), "coverage", {k: round(float(u[k].notna().mean()), 3) for k in EXTRA if k in VERS[v]}, flush=True)


def report():
    o = {v: pd.read_pickle(f"/tmp/p02c_oos_{v}.pkl") for v in VERS if os.path.exists(f"/tmp/p02c_oos_{v}.pkl")}
    out = {"single": {}, "paired": {}}
    for v, x in o.items():
        out["single"][v] = P.evaluate(x)
        print(v, "eval", flush=True)
    for v in ("full", "inst", "rev", "val"):
        if v in o:
            r = C.paired(o["base"], o[v], "base", v)
            ok, why = C.verdict(r, "improve")
            out["paired"][v] = {"ic": r["ic"], "qs": r["qs"], "verdict": ok, "why": why,
                                "A": {k: r["A"][k] for k in ("cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst")},
                                "B": {k: r["B"][k] for k in ("cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst")}}
            print(v, ok, why, flush=True)
    # 分數最高 20% 贏同日平均（每 20 日）
    for v, x in o.items():
        x = x.dropna(subset=["fwd"])
        x = x[x.groupby("date")["sid"].transform("size") >= 20].copy()
        g = x.groupby("date")
        x["rk"] = g["pred"].rank(pct=True)
        x["ex"] = x["fwd"] - g["fwd"].transform("mean")
        q = x[x["rk"] > 0.8].groupby("date")["ex"].mean()
        y = q.groupby(q.index.str[:4]).mean()
        out["single"][v]["q5_ex"] = float(q.mean())
        out["single"][v]["q5_ci"] = C.boot_ci(q, np.random.default_rng(0))
        out["single"][v]["q5_year"] = y.to_dict()
    with open(os.path.join(HERE, "reports", "p02c_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "wf":
        run_wf(sys.argv[2])
    else:
        report()

"""離線研究：建立全母體特徵、做 walk-forward 回測，印出成績（不輸出網站）"""
import sys, time, json, os
import numpy as np, pandas as pd
import engine as E, model as M, plan as PL
from fetch import WATCH, EXTRA, ETF, INDEX


def build():
    sids = [s for s in dict.fromkeys(WATCH + EXTRA) if s not in ETF and s not in INDEX and os.path.exists(os.path.join(E.RAW, f"price_{s}.json"))]
    cal = sorted({r["date"] for r in E.load("price_2330.json") if r["close"] > 0})
    mk = pd.DataFrame(E.load("price_TAIEX.json"))[["date", "close"]].rename(columns={"close": "mc"})
    frames = []
    for s in sids:
        p, rep = E.clean_and_check(s, cal)
        if len(p) < 250:
            continue
        p, rep, piv, events, forming, candles = E.analyze(s, cal)
        comp = PL.short_components(p, events)
        f = M.features(p, mk, E.load_per(s), E.load_inst(s), E.load_opt(f"rev_{s}.json", []), comp["sig"])
        f["sid"] = s
        f["rule"] = comp["score"]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    t = time.time()
    df = build()
    print("rows", len(df), "stocks", df["sid"].nunique(), "build", round(time.time() - t), "s")
    print("missing ratio", df[M.FCOLS].isna().mean().round(2).to_dict())
    df.to_pickle("/tmp/feat.pkl")

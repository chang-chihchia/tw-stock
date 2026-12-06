"""P0-2 第二步：用官方資料建「價格類特徵＋20 日官方含息報酬標籤」，全市場與 119 檔共用同一套程式。

  python3 research/p02b_build.py <hist 資料夾>      → /tmp/p02b_fdf.pkl、research/reports/p02b_labels.json

標籤（20 日，依「市場交易日曆」）：
  起點 t＝預測日（收盤進場）；終點 e＝t 之後第 20 個市場交易日。
  標籤＝含息報酬指數（官方參考價連乘）在 e 當天或之前最後一次成交 ÷ t 的值 − 1。
  - 期間內下市／合併／終止上市（e 之前就從官方行情消失）：以最後一次成交價出場，之後當現金（報酬 0）。
    不刪除樣本。另做敏感度：這類樣本再扣 30%。
  - 期間內停止交易但沒有下市（e 當天沒成交）：用 e 之前最後一次成交價（會偏舊，統計數量）。
  - 原始標籤不截斷。
特殊事件（官方沒給參考價、只能用開盤價近似的 18 天）：
  標籤區間 (t, e] 或特徵回看區間（t 之前 120 個市場交易日內）含事件日 → 這一筆排除，用實際日期判斷。
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import engine as E  # noqa: E402
import model as M  # noqa: E402
import plan as PL  # noqa: E402
import p02_verify as V  # noqa: E402

H = 20
LOOK = 120
LIQ = 1e7
PRICE_FEATS = ["r5", "r20", "r60", "r120", "d_ma20", "d_ma60", "d_ma200", "slope60", "atrp", "vr", "rsi", "kd", "pos60",
               "rs20", "rs60", "mkt_ma200", "mkt_r20", "sig"]
OUT = "/tmp/p02b_fdf.pkl"
G = {}


def analyze_p(p):
    """engine.analyze 的同一套流程，但輸入是已經做好的 p（官方含息還原價）"""
    p = E.indicators(p)
    piv = E.zigzag(p)
    events = []
    for fn in (lambda: E.find_double(p, piv, True), lambda: E.find_double(p, piv, False),
               lambda: E.find_hs(p, piv, True), lambda: E.find_hs(p, piv, False)):
        e, _ = fn()
        events += e
    events += E.find_divergence(p, piv) + E.find_kd(p)
    events = [e for e in events if e["i"] >= 60]
    return p, events


def one(sid):
    g = G["by"][sid]
    cal, pos, mk, unk = G["cal"], G["pos"], G["mk"], G["unk"].get(sid, [])
    listed_last = g["date"].max()
    val = g["val"].fillna(0).values
    liq = pd.Series(val).rolling(20, min_periods=20).mean().shift(1).values   # 只用前一天為止
    liq_by_date = dict(zip(g["date"], liq))
    t = g[g["c"].notna()].copy()
    if len(t) < 130:
        return None
    r = t["R"].fillna(0).values
    tr = np.cumprod(1 + r)                     # 含息報酬指數（第一天 = 1）
    adj = tr / t["c"].values
    p = pd.DataFrame({"date": t["date"].values, "open": t["o"].values * adj, "high": t["h"].values * adj,
                      "low": t["l"].values * adj, "close": tr, "volume": t["vol"].fillna(0).values})
    p["open"] = p["open"].fillna(p["close"])
    p["high"] = p[["high", "close", "open"]].max(axis=1)
    p["low"] = p[["low", "close", "open"]].min(axis=1)
    p = p[p["volume"] > 0].reset_index(drop=True)
    if len(p) < 130:
        return None
    p["exclude"] = False
    p, events = analyze_p(p)
    comp = PL.short_components(p, events)
    f = M.features(p, mk, {}, {}, [], comp["sig"])
    f = f[["date"] + PRICE_FEATS].copy()
    f["sid"] = sid
    # ---- 標籤：市場日曆的第 h 個交易日（20 日＝主要；60 日＝P1 研究用，欄位加 60 後綴）
    trs = pd.Series(p["close"].values, index=p["date"].values)
    di = np.array([pos[d] for d in f["date"]])
    tr_all = trs.reindex(cal[pos[p["date"].iloc[0]]:]).ffill()   # 每個市場日：最後一次成交的含息指數
    last_trade = pd.Series(p["date"].values, index=p["date"].values).reindex(tr_all.index).ffill()
    for h, sfx in ((H, ""), (60, "60")):
        ei = di + h
        valid = ei < len(cal)
        end = np.where(valid, np.array(cal)[np.minimum(ei, len(cal) - 1)], None)
        fwd = np.full(len(f), np.nan)
        kind = np.array([""] * len(f), dtype=object)
        for k in range(len(f)):
            if not valid[k]:
                continue
            e = end[k]
            if e > listed_last:
                kind[k] = "delisted"        # 期間內從官方行情消失：最後一次成交出場，之後當現金
            elif last_trade.get(e) != e:
                kind[k] = "stale"           # 終點那天沒成交（停止交易／沒人買賣）：用之前最後一次成交
            fwd[k] = tr_all.get(e) / trs.iloc[k] - 1
        f["fwd" + sfx] = fwd
        f["lend" + sfx] = end
        f["kind" + sfx] = kind
        # 特殊事件：(t−LOOK, e] 內有官方沒給參考價的日子 → 排除
        ex = np.zeros(len(f), dtype=bool)
        for u in unk:
            ui = pos[u]
            ex |= (di - LOOK < ui) & (ui <= np.where(valid, ei, len(cal) - 1))
        f["excl" + sfx] = ex
    f["liq"] = [liq_by_date.get(d, np.nan) for d in f["date"]]
    f["ndays"] = np.arange(len(f)) + 1
    return f


def main(root):
    cache = "/tmp/hist_off.pkl"
    if os.path.exists(cache):
        df, ev = pd.read_pickle(cache)
    else:
        df, _, ev = V.load_hist(root)
        df = V.official_returns(df, ev)
        pd.to_pickle((df, ev), cache)
    df = df[df["sid"].str.match(r"^[1-9]\d{3}$")]          # 普通股
    cal = sorted(df["date"].unique())
    pos = {d: i for i, d in enumerate(cal)}
    mkp = pd.DataFrame(E.load("price_TAIEX.json"))
    mk = pd.DataFrame({"date": mkp["date"], "mc": mkp["close"]})
    unk = df[df["ref_unknown"]].groupby("sid")["date"].apply(list).to_dict()
    by = {s: g for s, g in df[["sid", "date", "o", "h", "l", "c", "vol", "val", "R", "prevc"]].groupby("sid")}
    G.update(by=by, cal=cal, pos=pos, mk=mk, unk=unk)
    sids = sorted(df["sid"].unique())
    print("stocks", len(sids), flush=True)
    with Pool(2) as pool:
        parts = []
        for k, f in enumerate(pool.imap_unordered(one, sids, chunksize=8)):
            if f is not None:
                parts.append(f)
            if k % 200 == 0:
                print(k, flush=True)
    fdf = pd.concat(parts, ignore_index=True)
    fdf.to_pickle(OUT)
    print("rows", len(fdf), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

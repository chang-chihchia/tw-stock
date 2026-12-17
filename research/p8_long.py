"""P8：「長期」模式在全市場驗證（2026-12-17）

  python3 research/p8_long.py score   → $TW_TMP/p8_score.pkl（網站分數的 walk-forward 樣本外預測，P4 的 5 日平均後換成 0–100）
  python3 research/p8_long.py eval    → research/reports/p8_long.json

背景：網站對每檔股票顯示「長期」判斷（pipeline/plan.py long_components）：
  趨勢：收盤 > 200 日均線且均線比 60 天前高 → +1；收盤 < 均線且均線比 60 天前低 → −1；其他 0。
  估值：本益比在自己近 5 年（1,250 天、至少 500 天）的百分位；景氣循環股、金融股、本益比 ≤ 0 改用股價淨值比。
        ≤ 30% → +1，≥ 80% → −1。
  相加 ≥ 1「分批買進」、≤ −1「暫緩加碼」、其他「定期定額／續抱」。前 250 天一律「定期定額／續抱」。
這個標籤在追蹤清單、持股頁都會顯示，但只用自選股回測過（倖存者偏差），從沒在全市場驗證。使用者虧錢的 3 筆低分股就是照它買的。

資料：全市場普通股，網站分數同一個股票池（前 20 日平均成交 ≥ 1,000 萬、有 120 日報酬）；官方日資料，含息還原。
     本益比、股價淨值比：官方每日資料（hist 分支）。產業：官方產業分類；金融保險業、金融業視為金融股。
期間：訊號日 2017-01 ～ 2025（之後 250 個交易日要有答案）。
報酬：訊號日收盤 → 250 個交易日後收盤（含息）；中途下市用最後一個收盤價。
超額報酬：減掉同一天股票池裡全部股票的平均。

事先定好的及格標準（看結果前寫下）：
  1. 「分批買進」1 年後超額報酬平均 > 0，而且 2017–2025 這 9 年中至少 6 年 > 0。
  2. 「分批買進」1 年後虧錢的比例 ≤ 全部股票 1 年後虧錢的比例。
  3. 「分數 < 50 而且分批買進」（使用者踩到的情況）1 年後超額報酬平均 ≥ 0。
  4. 方向檢查：「暫緩加碼」的平均超額報酬 < 「分批買進」的。
  1、2 都通過 → 標籤保留；3 沒過 → 低分股拿掉「分批買進」或加警告；1 或 2 沒過 → 個股不再顯示這個標籤，只留 ETF。
只報告、不判定：60 日（約 3 個月）的同樣數字；網站「4 批、每跌一段買一批」跟一次買進的比較；每年的數字。
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import model as M  # noqa: E402

TMP = os.environ.get("TW_TMP", "/tmp")
SCORE = os.path.join(TMP, "p8_score.pkl")
DEV = os.environ.get("TW_MARKET_DEVCACHE", os.path.join(TMP, "tw_load_all.pkl"))
CYCLICAL = {"航運業", "鋼鐵工業", "塑膠工業", "光電業", "玻璃陶瓷"}          # 同 engine.py
PB_GROUP = {"金融保險", "金融保險業", "金融業"}
CYCLICAL_IDS = {"2344", "2408", "2337", "8299", "4967", "3260"}


def score():
    import market
    if os.name == "nt":
        class SerialPool:
            def __init__(self, *a, **k): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def imap_unordered(self, f, it, chunksize=1): return map(f, it)
        market.Pool = SerialPool
    fdf, _, _, _ = market.build()
    u = market.universe(fdf)[["date", "sid", "fwd", "lend", "excl", "kind"] + M.FCOLS]
    del fdf
    u = u.sort_values(["date", "sid"]).reset_index(drop=True)
    o = M.walk_forward(u, feats=M.FCOLS, verbose=False)[["date", "sid", "pred"]]
    o = M.smooth(o)
    o["score"] = o.groupby("date")["pred"].rank(pct=True) * 100
    o[["date", "sid", "score"]].to_pickle(SCORE)
    print("score", len(o))


def rolling_pct(s, win=1250, minp=500):
    """同 plan.rolling_pct：過去 win+1 天（含今天）非空值中，比今天小的比例"""
    r = s.rolling(win + 1, min_periods=minp).rank(method="min")
    n = s.rolling(win + 1, min_periods=minp).count()
    out = (r - 1) / n
    return out.where(s.notna())


def long_status(c, hi, per, pbr, use_pb_fixed):
    """c 含息收盤、hi 含息最高價、per/pbr 本益比與淨值比（0 視為空值後往後補）→ 每天的狀態"""
    n = len(c)
    cs = pd.Series(c)
    ma200 = cs.rolling(200).mean().values
    prev = np.r_[np.full(60, np.nan), ma200[:-60]]
    trend = np.where((c > ma200) & (ma200 > prev), 1, np.where((c < ma200) & (ma200 < prev), -1, 0))
    per_s = pd.Series(per).replace(0, np.nan).ffill()
    pbr_s = pd.Series(pbr).replace(0, np.nan).ffill()
    p_pe, p_pb = rolling_pct(per_s).values, rolling_pct(pbr_s).values
    raw_pe = pd.Series(per).ffill().values
    use_pb = np.full(n, True) if use_pb_fixed else ~(raw_pe > 0)          # 網站：當天本益比 ≤ 0（虧損）就改用淨值比
    pct = np.where(use_pb, p_pb, p_pe)
    vs = np.where(np.isnan(pct), 0, np.where(pct <= 0.30, 1, np.where(pct >= 0.80, -1, 0)))
    sc = trend + vs
    st = np.where(sc >= 1, 1, np.where(sc <= -1, -1, 0))
    st[:250] = 0
    return st, trend, vs


def batch_ret(c, lo, i, step, h=250):
    """網站的分批：第 i 天收盤買 1 批，之後最低價碰到 c*(1-step*k) 就在那個價位買第 k 批（k=1..3），h 天後收盤結算。
       沒用到的錢放現金（報酬 0）。回傳整筆資金（4 批）的報酬"""
    e = c[i]
    end = min(i + h, len(c) - 1)
    val = c[end] / e
    for k in (1, 2, 3):
        lv = e * (1 - step * k)
        hit = np.nonzero(lo[i + 1:end + 1] <= lv)[0]
        val += c[end] / lv if len(hit) else 1.0
    return val / 4 - 1


def evaluate():
    with open(DEV, "rb") as fh:
        df, names, inst, per, rev, last_inst = pickle.load(fh)
    del inst, rev
    import market
    ind = market._industry()
    sc = pd.read_pickle(SCORE)
    pool = set(zip(sc["date"], sc["sid"]))
    cal = sorted(df["date"].unique())
    last_day = cal[-1]
    df = df[df["c"].notna()][["sid", "date", "h", "l", "c", "R"]]
    rows = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        if n < 300:
            continue
        tr = np.cumprod(1 + g["R"].fillna(0).values)
        f = tr / g["c"].values
        c = tr
        hi = np.fmax(g["h"].values * f, c)
        lo = np.fmin(g["l"].values * f, c)
        lo = np.where(np.isfinite(lo), lo, c)
        if sid in per:
            pd_, pv = per[sid]
            m = pd.DataFrame({"date": pd_, "pe": pv[:, 0], "pb": pv[:, 1]})
            m = g[["date"]].merge(m, on="date", how="left")
            pe, pb = m["pe"].values.astype(float), m["pb"].values.astype(float)
        else:
            pe = pb = np.full(n, np.nan)
        fixed = ind.get(sid) in CYCLICAL or ind.get(sid) in PB_GROUP or sid in CYCLICAL_IDS
        st, trend, vs = long_status(c, hi, pe, pb, fixed)
        delisted = g["date"].iloc[-1] < last_day
        # ATR（14 日，含息）算分批間距，同 plan.long_plan
        prevc = np.r_[c[0], c[:-1]]
        trr = np.maximum(hi - lo, np.maximum(abs(hi - prevc), abs(lo - prevc)))
        atr = pd.Series(trr).rolling(14).mean().values
        dates = g["date"].values
        for i in range(250, n):
            d = dates[i]
            if d < "2017-01-01" or (d, sid) not in pool:
                continue
            r = {}
            for h in (60, 250):
                if i + h < n:
                    r[h] = c[i + h] / c[i] - 1
                elif delisted:
                    r[h] = c[-1] / c[i] - 1
                else:
                    r[h] = np.nan
            if np.isnan(r[250]) and np.isnan(r[60]):
                continue
            atrp = atr[i] / c[i] if np.isfinite(atr[i]) else 0.0
            step = min(0.12, max(0.05, round(3 * atrp * 100) / 100))
            b = batch_ret(c, lo, i, step) if (i + 250 < n or delisted) and st[i] == 1 else np.nan
            rows.append((d, sid, int(st[i]), int(trend[i]), int(vs[i]), r[60], r[250], b))
    x = pd.DataFrame(rows, columns=["date", "sid", "st", "trend", "vs", "r60", "r250", "batch"])
    x = x.merge(sc, on=["date", "sid"], how="left")
    x.to_pickle(os.path.join(TMP, "p8_rows.pkl"))
    res = {"rows": len(x), "period": [x["date"].min(), x["date"].max()]}
    for h in ("r250", "r60"):
        y = x.dropna(subset=[h]).copy()
        if h == "r250":
            y = y[y["date"] < "2026-01-01"]
        y["ex"] = y[h] - y.groupby("date")[h].transform("mean")
        y["yr"] = y["date"].str[:4]
        out = {"all": {"n": len(y), "mean": float(y[h].mean()), "median": float(y[h].median()), "loss": float((y[h] < 0).mean())}}
        groups = {"buy": y["st"] == 1, "hold": y["st"] == 0, "wait": y["st"] == -1,
                  "buy_lowscore": (y["st"] == 1) & (y["score"] < 50), "buy_highscore": (y["st"] == 1) & (y["score"] >= 50),
                  "buy_val_only": (y["st"] == 1) & (y["trend"] == 0) & (y["vs"] == 1),
                  "buy_trend_only": (y["st"] == 1) & (y["trend"] == 1) & (y["vs"] == 0),
                  "buy_both": (y["st"] == 1) & (y["trend"] == 1) & (y["vs"] == 1),
                  "buy_below_ma": (y["st"] == 1) & (y["trend"] <= 0),
                  "score80": y["score"] >= 80}
        for k, msk in groups.items():
            z = y[msk]
            if z.empty:
                continue
            by = z.groupby("yr")["ex"].mean()
            out[k] = {"n": len(z), "share": float(len(z) / len(y)), "ex_mean": float(z["ex"].mean()), "ex_median": float(z["ex"].median()),
                      "ret_median": float(z[h].median()), "loss": float((z[h] < 0).mean()),
                      "years_pos": int((by > 0).sum()), "years": int(len(by)), "ex_by_year": by.round(4).to_dict()}
        if h == "r250":
            z = y[(y["st"] == 1) & y["batch"].notna()]
            out["batch_vs_lump"] = {"n": len(z), "batch_mean": float(z["batch"].mean()), "lump_mean": float(z["r250"].mean()),
                                    "batch_median": float(z["batch"].median()), "lump_median": float(z["r250"].median()),
                                    "batch_loss": float((z["batch"] < 0).mean()), "lump_loss": float((z["r250"] < 0).mean())}
        res[h] = out
        print(h, json.dumps(out, ensure_ascii=False, indent=1))
    a = res["r250"]
    c1 = a["buy"]["ex_mean"] > 0 and a["buy"]["years_pos"] >= 6
    c2 = a["buy"]["loss"] <= a["all"]["loss"]
    c3 = a["buy_lowscore"]["ex_mean"] >= 0
    c4 = a["wait"]["ex_mean"] < a["buy"]["ex_mean"]
    res["pass"] = {"c1": bool(c1), "c2": bool(c2), "c3_lowscore": bool(c3), "c4_direction": bool(c4), "keep_label": bool(c1 and c2)}
    print("PASS", res["pass"])
    json.dump(res, open(os.path.join(HERE, "reports", "p8_long.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"score": score, "eval": evaluate}[sys.argv[1]]()

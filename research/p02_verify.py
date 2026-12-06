"""P0-2 第一步：用官方每日行情驗證還原價，並檢查全市場股票池的時點正確性。

  python3 research/p02_verify.py <hist 資料夾>      # 例如 /tmp/hist（hist 分支解開的位置）

輸出：research/reports/p02_verify.json（數字）＋ 螢幕上的摘要；報告由這份數字撰寫。
"""
import glob
import gzip
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import engine  # noqa: E402

H = 20
LIQ = 1e7          # 流動性門檻：前 20 個交易日平均成交金額 ≥ 1,000 萬（只用到前一天為止的資料）
TOL = 0.001        # 每日報酬差 > 0.1% 才算「不一致」


from officialdata import roc, load_hist, official_returns  # noqa: E402,F401  （搬到 pipeline/officialdata.py）


def compare_119(df, ev):
    syms = [os.path.basename(f)[6:-5] for f in glob.glob(os.path.join(engine.RAW, "price_*.json"))]
    evk = {(r.sid, r.date): r.type for r in ev.itertuples()} if len(ev) else {}
    per, worst, fwdd = [], [], []
    for sid in sorted(syms):
        o = df[df["sid"] == sid].set_index("date")
        if o.empty:
            continue
        p, rep = engine.clean_and_check(sid)
        p = p.set_index("date")
        j = p[["close", "raw_close", "exclude"]].join(o[["c", "R", "ref", "prevc", "event", "matched"]], how="inner")
        j["r_adj"] = p["close"].pct_change().reindex(j.index)
        j["r_off"] = j["R"]
        # 兩邊「上一次成交」要是同一天，才是同一段報酬
        prevd = pd.Series(p.index, index=p.index).shift(1).reindex(j.index)
        oc = o[o["c"].notna()]
        prevo = pd.Series(oc.index, index=oc.index).shift(1).reindex(j.index)
        ok = j["r_adj"].notna() & j["r_off"].notna() & (prevd == prevo)
        j = j[ok]
        if j.empty:
            continue
        d = j["r_off"] - j["r_adj"]
        cum_off, cum_adj = float(np.prod(1 + j["r_off"])), float(np.prod(1 + j["r_adj"]))
        yrs = (pd.Timestamp(j.index[-1]) - pd.Timestamp(j.index[0])).days / 365.25
        per.append({"sid": sid, "name": engine.load_info().get(sid, {}).get("stock_name", "") if hasattr(engine, "load_info") else "",
                    "days": int(len(j)), "bad": int((d.abs() > TOL).sum()), "max_abs": float(d.abs().max()),
                    "cagr_off": cum_off ** (1 / yrs) - 1, "cagr_adj": cum_adj ** (1 / yrs) - 1,
                    "events_off": int(j["event"].sum())})
        for dt in d[d.abs() > TOL].index:
            row = j.loc[dt]
            typ = evk.get((sid, dt)) or ("我們的還原：疑似減資/恢復交易（已排除前後 60 天）" if row["exclude"] else
                                         ("參考價≠前收（官方表沒有對應事件）" if row["event"] else "價格本身不同"))
            worst.append({"sid": sid, "date": dt, "r_off": float(row["r_off"]), "r_adj": float(row["r_adj"]),
                          "diff": float(d[dt]), "type": typ, "prevc": row["prevc"], "ref": row["ref"], "c": row["c"]})
        # 20 日報酬（模型的標籤）差多少
        fo = (1 + j["r_off"]).cumprod()
        fa = (1 + j["r_adj"]).cumprod()
        x = ((fo.shift(-H) / fo) - (fa.shift(-H) / fa)).dropna()
        x = x[~j["exclude"].reindex(x.index).fillna(False).astype(bool)]
        fwdd.append(x.values)
    fw = np.concatenate(fwdd) if fwdd else np.array([])
    return pd.DataFrame(per), pd.DataFrame(worst), fw


def universe(df, names):
    """時點正確的股票池：當天官方行情有列出＝當時存在；前 20 天平均成交金額（不含當天）≥ 1,000 萬＝夠流動"""
    st = df[df["sid"].str.match(r"^[1-9]\d{3}$")].copy()   # 普通股（排除 ETF 00xx）
    st["val"] = st["val"].fillna(0)
    st["liq"] = st.groupby("sid")["val"].transform(lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    st["y"] = st["date"].str[:4]
    last_day = st["date"].max()
    lastseen = st.groupby("sid")["date"].max()
    firstseen = st.groupby("sid")["date"].min()
    gone = lastseen[lastseen < (pd.Timestamp(last_day) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]
    new = firstseen[firstseen > st["date"].min()]
    out = {}
    for y, g in st.groupby("y"):
        daily = g.groupby("date").agg(n=("sid", "size"), liq=("liq", lambda s: int((s >= LIQ).sum())))
        out[y] = {"listed_avg": round(float(daily["n"].mean())), "liquid_avg": round(float(daily["liq"].mean())),
                  "new": int((new.str[:4] == y).sum()), "gone": int((gone.str[:4] == y).sum())}
    return out, len(lastseen), len(gone)


def main(root):
    df, names, ev = load_hist(root)
    print("rows", len(df), "stocks", df["sid"].nunique(), "days", df["date"].nunique(), df["date"].min(), df["date"].max())
    df = official_returns(df, ev)
    per, worst, fw = compare_119(df, ev)
    uni, n_all, n_gone = universe(df, names)
    evc = ev.assign(y=ev["date"].str[:4]).groupby(["y", "type"]).size().unstack(fill_value=0) if len(ev) else pd.DataFrame()
    # 公司行為：參考價 ≠ 前收 的天數，依有沒有對應官方事件分類
    stk = df[df["sid"].str.match(r"^[1-9]\d{3}$")]
    e = stk[stk["event"]]
    matched = e["matched"]
    res = {
        "data": {"rows": int(len(df)), "stocks": int(df["sid"].nunique()), "days": int(df["date"].nunique()),
                 "first": df["date"].min(), "last": df["date"].max()},
        "per_stock": per.to_dict("records"),
        "summary": {"stocks": int(len(per)), "days": int(per["days"].sum()), "bad_days": int(per["bad"].sum()),
                    "bad_share": float(per["bad"].sum() / per["days"].sum()),
                    "cagr_diff_med": float((per["cagr_off"] - per["cagr_adj"]).median()),
                    "cagr_diff_absmax": float((per["cagr_off"] - per["cagr_adj"]).abs().max()),
                    "fwd20_n": int(len(fw)), "fwd20_absdiff_p50": float(np.percentile(np.abs(fw), 50)) if len(fw) else None,
                    "fwd20_absdiff_p99": float(np.percentile(np.abs(fw), 99)) if len(fw) else None,
                    "fwd20_over_1pct": float((np.abs(fw) > 0.01).mean()) if len(fw) else None},
        "worst_types": worst["type"].value_counts().to_dict() if len(worst) else {},
        "worst": worst.reindex(worst["diff"].abs().sort_values(ascending=False).index).head(40).to_dict("records") if len(worst) else [],
        "universe": uni, "universe_total": n_all, "universe_gone": n_gone,
        "events_by_year": evc.to_dict("index") if len(evc) else {},
        "ref_unknown": {"days": int(stk["ref_unknown"].sum()), "rows": stk[stk["ref_unknown"]][["date", "sid", "mkt", "prevc", "o", "c"]].to_dict("records")},
        "ref_jumps": {"days": int(len(e)), "matched_official_event": int(matched.sum()),
                      "unmatched_by_mkt": e[~matched].groupby("mkt").size().to_dict(),
                      "unmatched_sample": e[~matched].sample(min(30, int((~matched).sum())), random_state=0)[["date", "sid", "mkt", "pc_raw", "ref", "c", "chg"]].to_dict("records")},
    }
    out = os.path.join(os.path.dirname(__file__), "reports", "p02_verify.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
    print("worst types", res["worst_types"])
    print("universe", json.dumps(uni, ensure_ascii=False))
    print("ref jumps", res["ref_jumps"], "total stocks", n_all, "gone", n_gone)
    return df, ev, per, worst


if __name__ == "__main__":
    main(sys.argv[1])

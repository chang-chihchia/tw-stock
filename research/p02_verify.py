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


def roc(s):
    """'103年01月16日' / '103/01/16' → '2014-01-16'"""
    m = re.match(r"(\d{2,3})\D(\d{1,2})\D(\d{1,2})", s)
    return f"{int(m.group(1)) + 1911:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else None


def load_hist(root):
    rows, names, ev = [], {}, []
    for mkt in ("tw", "tp"):
        for f in sorted(glob.glob(os.path.join(root, mkt, "*.json.gz"))):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                o = json.load(fh)
            names.update(o["names"])
            for d, day in o["days"].items():
                for sid, v in day.items():
                    rows.append((d, sid, mkt, *v[:7], *(v[7:9] if mkt == "tp" else (np.nan, np.nan))))
            flds = o.get("ev_fields") or {}
            for r in o.get("events") or []:
                kind, r = r[0], r[1:]
                fl = flds.get(kind) or []
                rec = dict(zip(fl, r))
                d = roc(r[0])
                sid = r[1].split(",")[0].strip()
                typ = kind
                if kind == "ex":
                    w = rec.get("權/息", "")
                    typ = "除權息" if "權" in w and "息" in w else ("除權" if "權" in w else "除息")
                    if mkt == "tp" and float(str(rec.get("現金增資股數", "0")).replace(",", "") or 0) > 0:
                        typ += "（含現增）"
                elif kind == "cut":
                    typ = "減資"
                ev.append({"date": d, "sid": sid, "mkt": mkt, "type": typ,
                           "before": rec.get("除權息前收盤價") or rec.get("停止買賣前收盤價格"),
                           "ref": rec.get("除權息參考價") or rec.get("恢復買賣參考價")})
    df = pd.DataFrame(rows, columns=["date", "sid", "mkt", "o", "h", "l", "c", "vol", "val", "chg", "shares", "nextref"])
    return df.sort_values(["sid", "date"]).reset_index(drop=True), names, pd.DataFrame(ev)


def official_returns(df, ev):
    """每天的「收盤 ÷ 參考價」。參考價＝收盤 − 漲跌價差（證交所）；櫃買用前一天公布的「次日參考價」。
    證交所不比價（X）的日子，用除權息表／減資表的參考價。"""
    df = df.copy()
    ref = df["c"] - df["chg"]
    tp = df["mkt"] == "tp"
    prev_next = df.groupby("sid")["nextref"].shift(1)
    ref = ref.where(~tp | prev_next.isna(), prev_next)
    if len(ev):
        e = ev.dropna(subset=["date"]).drop_duplicates(["sid", "date"]).set_index(["sid", "date"])["ref"]
        e = pd.to_numeric(e.str.replace(",", ""), errors="coerce")
        k = pd.MultiIndex.from_frame(df[["sid", "date"]])
        evref = pd.Series(e.reindex(k).values, index=df.index)
        ref = ref.where(ref.notna(), evref)
    df["ref"] = ref
    df["g"] = df["c"] / df["ref"]
    prevc = df.groupby("sid")["c"].transform(lambda s: s.ffill().shift(1))
    df["prevc"] = prevc
    df["event"] = (df["ref"] - df["prevc"]).abs() > 0.011   # 參考價 ≠ 前一天收盤 → 有公司行為（或不比價）
    return df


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
        j = p[["close", "raw_close", "exclude"]].join(o[["c", "g", "ref", "prevc", "event"]], how="inner")
        j["r_adj"] = p["close"].pct_change().reindex(j.index)
        j["r_off"] = j["g"] - 1
        # 只比「兩邊前一天都有成交」的日子
        prevd = pd.Series(p.index, index=p.index).shift(1).reindex(j.index)
        ok = j["r_adj"].notna() & j["r_off"].notna() & prevd.isin(o.index[o["c"].notna()])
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
    evk = set(zip(ev["sid"], ev["date"])) if len(ev) else set()
    e = stk[stk["event"]]
    matched = e.apply(lambda r: (r["sid"], r["date"]) in evk, axis=1) if len(e) else pd.Series(dtype=bool)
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
        "ref_jumps": {"days": int(len(e)), "matched_official_event": int(matched.sum()) if len(e) else 0},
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

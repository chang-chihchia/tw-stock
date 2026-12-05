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
    """官方含息報酬（股利再投入）。
    參考價 ref＝收盤 − 官方漲跌（兩個市場都用這個；缺漲跌時用前一天公布的次日參考價，再不行用除權息／減資表）。
    公司行為因子 f：
      - 前一個交易日有成交：f＝ref ÷ 前一天收盤（沒有公司行為時剛好等於 1）
      - 前一個交易日沒成交：參考價可能依最後買賣價移動（那是真的價格變動），只套用官方除權息／減資表在這段期間的事件
    每日含息報酬 R＝(今天收盤 ÷ 上一次成交收盤) ÷ f"""
    df = df.copy()
    tp = df["mkt"] == "tp"
    prev_next = df.groupby("sid")["nextref"].shift(1)
    ref = df["c"] - df["chg"]   # 官方漲跌；缺的時候（證交所 X、櫃買寫「除息」等文字）先用除權息／減資表，再用前一天公布的次日參考價
    evf = {}
    if len(ev):
        e = ev.dropna(subset=["date"]).drop_duplicates(["sid", "date"]).copy()
        for c in ("before", "ref"):
            e[c] = pd.to_numeric(e[c].astype(str).str.replace(",", ""), errors="coerce")
        e = e[(e["before"] > 0) & (e["ref"] > 0)]
        evf = {(r.sid, r.date): r.ref / r.before for r in e.itertuples()}
        evref = pd.Series([e.set_index(["sid", "date"])["ref"].get((s_, d_), np.nan) if (s_, d_) in evf else np.nan
                           for s_, d_ in zip(df["sid"], df["date"])], index=df.index)
        ref = ref.where(ref.notna(), evref)
    ref = ref.where(ref.notna(), prev_next.where(tp))
    df["ref"] = ref
    g = df.groupby("sid")
    df["pc_raw"] = g["c"].shift(1)                                # 前一個交易日的收盤（沒成交就是空的）
    df["prevc"] = g["c"].transform(lambda s: s.ffill().shift(1))  # 上一次有成交的收盤
    df["event"] = df["pc_raw"].notna() & df["ref"].notna() & ((df["ref"] / df["pc_raw"] - 1).abs() > 1e-4)
    f = pd.Series(1.0, index=df.index)
    f[df["event"]] = (df["ref"] / df["pc_raw"])[df["event"]]
    # 前一天沒成交：套用這段期間官方事件
    gap = df["pc_raw"].isna() & df["prevc"].notna()
    if True:
        dates = df["date"].values
        sids = df["sid"].values
        last_trade = g["date"].transform(lambda s: s.where(df.loc[s.index, "c"].notna()).ffill().shift(1)).values
        refs, prevcs = df["ref"].values, df["prevc"].values
        traded = df["c"].notna()
        ngap = df.groupby("sid")["c"].transform(lambda s: s.isna().astype(int).groupby(s.notna().cumsum()).cumsum().shift(1)).fillna(0).values + 1
        bysid = {}
        for (s_, d_), v in evf.items():
            bysid.setdefault(s_, []).append((d_, v))
        for i in np.where(gap.values)[0]:
            k = 1.0
            for d_, v in bysid.get(sids[i], ()):
                if last_trade[i] < d_ <= dates[i]:
                    k *= v
            # 官方表沒有（例如面額變更、櫃買減資）：沒成交期間參考價只能靠最後買賣價每天最多移動一個漲跌停，
            # 超出這個範圍的參考價變動一定是公司行為
            if k == 1.0 and not np.isnan(refs[i]) and prevcs[i] > 0:
                L = (0.07 if dates[i] < "2015-06-01" else 0.10) * 1.05
                x = np.log(refs[i] / prevcs[i]) / max(ngap[i], 1)
                if x > np.log(1 + L) or x < np.log(1 - L):
                    k = refs[i] / prevcs[i]
            f.iat[i] = k
    # 參考價不知道（證交所「X 不比價」，例如面額變更、恢復交易），而且漲跌超過漲跌停可能的範圍：
    # 官方沒有給參考價，只能跟現在的程式一樣用開盤價近似，並標記起來（之後的模型標籤要排除這段）
    L = np.where(df["date"] < "2015-06-01", 0.07, 0.10) * 1.05
    x = np.log(df["c"] / df["prevc"]) / np.maximum(ngap, 1)
    unk = df["ref"].isna() & df["c"].notna() & (df["prevc"] > 0) & ((x > np.log(1 + L)) | (x < np.log(1 - L)))
    f[unk] = (df["o"] / df["prevc"])[unk]
    df["ref_unknown"] = unk
    df["f"] = f
    df["R"] = (df["c"] / df["prevc"]) / df["f"] - 1
    df["matched"] = [(s_, d_) in evf for s_, d_ in zip(df["sid"], df["date"])]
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

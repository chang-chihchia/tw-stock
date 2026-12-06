"""官方全市場資料（hist 分支：證交所／櫃買中心每日行情＋公司行為表）→ 每檔每天的含息報酬。

從 research/p02_verify.py 搬來（P0-2a 驗證過：跟原本還原價 99.98% 的日子完全一致）。
- load_hist(root)：讀 hist/tw、hist/tp → 長表＋公司行為事件
- official_returns(df, ev)：參考價、公司行為因子、每日含息報酬 R、官方沒給參考價的日子（ref_unknown）
"""
import glob
import gzip
import json
import os
import re

import numpy as np
import pandas as pd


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

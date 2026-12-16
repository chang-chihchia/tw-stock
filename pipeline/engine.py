"""台股分析 v1 引擎：資料檢核 → 還原 → 型態辨識 → 回測統計 → 估值 → 輸出 JSON"""
import json, os, math
import numpy as np
import pandas as pd
from fetch import WATCH, EXTRA, ETF, INDEX, LEVERAGED
import plan as PL
import model as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "site")
os.makedirs(OUT, exist_ok=True)

COST_ROUND = 0.001425 * 2 + 0.003   # 買賣手續費(無折扣) + 證交稅
HORIZONS = [5, 10, 20, 60]
MIN_N = 30
SPLIT_DATE = "2021-01-01"


def load(name):
    with open(os.path.join(RAW, name), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 1. 資料檢核與還原
def to_num(s):
    s = s.replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def roc_to_date(s):
    y, m, d = s.split("/")
    return f"{int(y) + 1911:04d}-{int(m):02d}-{int(d):02d}"


def load_opt(name, default=None):
    try:
        return load(name)
    except FileNotFoundError:
        return default


OFFICIAL = {}


def official():
    """每日官方快照：{日期: {代號: [開,高,低,收,成交股數]}}"""
    if not OFFICIAL:
        d = os.path.join(RAW, "official")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                OFFICIAL[f[:-5]] = json.load(fh)
    return OFFICIAL


def _official_dir(sub):
    d = os.path.join(RAW, "official" + sub)
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        with open(os.path.join(d, f), encoding="utf-8") as fh:
            out[f[:-5]] = json.load(fh)
    return out


_OFFX = {}


def load_per(sid):
    """{日期: [本益比, 股價淨值比, 殖利率]}：歷史用 FinMind，最近用官方每日快照（官方優先）"""
    out = {r["date"]: [r["PER"], r["PBR"], r["dividend_yield"]] for r in load_opt(f"per_{sid}.json", []) or []}
    if "_per" not in _OFFX:
        _OFFX["_per"] = _official_dir("_per")
    for d, snap in _OFFX["_per"].items():
        if sid in snap:
            out[d] = snap[sid]
    return out


def load_inst(sid):
    """{日期: [外資, 投信, 自營商] 買賣超股數}"""
    out = {r[0]: r[1:] for r in load_opt(f"inst_{sid}.json", []) or []}
    if "_inst" not in _OFFX:
        _OFFX["_inst"] = _official_dir("_inst")
    for d, snap in _OFFX["_inst"].items():
        if sid in snap:
            out[d] = snap[sid]
    return out


def clean_and_check(sid, calendar=None):
    p = pd.DataFrame(load(f"price_{sid}.json"))
    p = p.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume"})
    p = p[["date", "open", "high", "low", "close", "volume"]].copy()
    rep = {"rows_raw": len(p), "issues": []}

    # 停牌 / 無成交（OHLC=0）
    zero = (p["close"] <= 0) | (p["volume"] <= 0)
    rep["zero_rows"] = int(zero.sum())
    p = p[~zero].reset_index(drop=True)

    # OHLC 邏輯檢查
    bad = (p["high"] < p[["open", "close"]].max(axis=1) - 1e-9) | (p["low"] > p[["open", "close"]].min(axis=1) + 1e-9)
    rep["ohlc_errors"] = int(bad.sum())
    for d in p.loc[bad, "date"].head(5):
        rep["issues"].append({"date": d, "type": "OHLC 不合理", "action": "已排除"})
    p = p[~bad].reset_index(drop=True)

    # 除權息還原（向前還原：讓最新價格與實際成交價一致）
    div = load_opt(f"div_{sid}.json", [])
    factor = pd.Series(1.0, index=p.index)
    exdates = {}
    for e in div:
        if e["before_price"] and e["after_price"] and e["before_price"] > 0:
            f = e["after_price"] / e["before_price"]
            if 0.2 < f <= 1.0:
                exdates[e["date"]] = f
    for d, f in exdates.items():
        factor[p["date"] < d] *= f
    rep["ex_events"] = len(exdates)

    # 異常跳空檢查（台股漲跌幅限制 10%；2015/6 前為 7%）：除權息日以外超過限制 → 可能是減資、恢復交易
    prev = p["close"].shift(1)
    chg = p["close"] / prev - 1
    limit = np.where(p["date"] < "2015-06-01", 0.075, 0.105)
    anomal = (chg.abs() > limit) & (~p["date"].isin(exdates.keys()))
    exclude = np.zeros(len(p), dtype=bool)
    for i in np.where(anomal)[0]:
        # 若跳空為減資/分割類事件，同樣以比例還原，並把前後 60 天排除在統計外
        f = p["open"].iloc[i] / p["close"].iloc[i - 1]
        factor[p.index < i] *= f
        exclude[max(0, i - 60): i + 60] = True
        rep["issues"].append({"date": p["date"].iloc[i], "type": f"超過漲跌幅限制的跳空 {chg.iloc[i]*100:.1f}%（非除權息日，疑似減資/恢復交易）",
                              "action": "已依開盤價比例還原，前後 60 天不納入統計"})
    rep["anomalies"] = int(anomal.sum())

    for c in ["open", "high", "low", "close"]:
        p["raw_" + c] = p[c]
        p[c] = p[c] * factor
    p["exclude"] = exclude

    # 缺漏交易日（以全體股票聯集為交易日曆）
    if calendar is not None:
        first, last = p["date"].iloc[0], p["date"].iloc[-1]
        cal = [d for d in calendar if first <= d <= last]
        missing = sorted(set(cal) - set(p["date"]))
        rep["missing_days"] = len(missing)
        if missing:
            rep["issues"].append({"date": missing[0], "type": f"缺 {len(missing)} 個交易日（可能停牌）", "action": "保留，指標以實際交易日計算"})
    rep["rows"] = len(p)
    rep["first"], rep["last"] = p["date"].iloc[0], p["date"].iloc[-1]
    return p, rep


def cross_check(sid, p, market):
    """與官方每日收盤行情逐日比對（未還原價）：上市比證交所、上櫃比櫃買中心"""
    src = {"twse": "臺灣證券交易所 每日收盤行情（官方）", "tpex": "證券櫃檯買賣中心 上櫃股票行情（官方）"}.get(market, "")
    if sid in INDEX:
        return {"ok": False, "compared": 0, "mismatch": 0, "mismatch_dates": [], "note": "指數不做逐日比對", "source_b": src}
    mine = p.set_index("date")
    n = mism = 0
    details, vol_diff = [], []
    for d, snap in official().items():
        if sid not in snap or d not in mine.index:
            continue
        o, h, l, c, v = snap[sid]
        n += 1
        r = mine.loc[d]
        price_ok = all(abs(a - b) < 1e-6 for a, b in [(o, r.raw_open), (h, r.raw_high), (l, r.raw_low), (c, r.raw_close)])
        vol_ok = abs(v - r.volume) <= max(1, 0.001 * v)
        if not price_ok:
            mism += 1
            details.append(d)
        elif not vol_ok:
            vol_diff.append(d)
    return {"ok": n > 0, "source_a": "FinMind（第三方彙整）", "source_b": src, "compared": n, "mismatch": mism, "mismatch_dates": details[:10],
            "vol_diff": vol_diff[:10]}


# ---------------------------------------------------------------- 2. 指標
def indicators(p):
    c, h, l = p["close"], p["high"], p["low"]
    for n in (5, 10, 20, 60):
        p[f"ma{n}"] = c.rolling(n).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    p["atr"] = tr.rolling(14).mean()
    d = c.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    rs = up.ewm(alpha=1 / 14, adjust=False).mean() / dn.ewm(alpha=1 / 14, adjust=False).mean()
    p["rsi"] = 100 - 100 / (1 + rs)
    # 台灣常用 KD(9,3,3)
    ll, hh = l.rolling(9).min(), h.rolling(9).max()
    rsv = ((c - ll) / (hh - ll).replace(0, np.nan) * 100).fillna(50)
    k = np.zeros(len(p)); dd = np.zeros(len(p)); k[0] = dd[0] = 50
    for i in range(1, len(p)):
        k[i] = k[i - 1] * 2 / 3 + rsv.iloc[i] / 3
        dd[i] = dd[i - 1] * 2 / 3 + k[i] / 3
    p["k"], p["d"] = k, dd
    p["vma20"] = p["volume"].rolling(20).mean()
    lo60, hi60 = l.rolling(60).min(), h.rolling(60).max()
    p["pos60"] = (c - lo60) / (hi60 - lo60).replace(0, np.nan)
    return p


# ---------------------------------------------------------------- 3. 轉折點（因果：確認日之後才知道）
def zigzag(p):
    """門檻 = max(4%, 3×ATR%)；轉折點在價格反向走超過門檻那天(conf)才確認"""
    h, l, c = p["high"].values, p["low"].values, p["close"].values
    atrp = (p["atr"] / p["close"]).bfill().values
    piv = []
    direction, ext, ext_i = 0, c[0], 0
    hi, hi_i, lo, lo_i = h[0], 0, l[0], 0
    for i in range(1, len(p)):
        thr = max(0.04, 3 * atrp[i])
        if direction == 0:
            if h[i] > hi: hi, hi_i = h[i], i
            if l[i] < lo: lo, lo_i = l[i], i
            if l[i] <= hi * (1 - thr):
                piv.append({"i": hi_i, "p": hi, "t": "H", "conf": i}); direction, ext, ext_i = -1, l[i], i
            elif h[i] >= lo * (1 + thr):
                piv.append({"i": lo_i, "p": lo, "t": "L", "conf": i}); direction, ext, ext_i = 1, h[i], i
        elif direction == 1:
            if h[i] > ext:
                ext, ext_i = h[i], i
            elif l[i] <= ext * (1 - thr):
                piv.append({"i": ext_i, "p": ext, "t": "H", "conf": i}); direction, ext, ext_i = -1, l[i], i
        else:
            if l[i] < ext:
                ext, ext_i = l[i], i
            elif h[i] >= ext * (1 + thr):
                piv.append({"i": ext_i, "p": ext, "t": "L", "conf": i}); direction, ext, ext_i = 1, h[i], i
    return piv


# ---------------------------------------------------------------- 4. 型態
def vol_around(p, i, w=2):
    return p["volume"].iloc[max(0, i - w): i + w + 1].mean()


def find_double(p, piv, top=True):
    """M 頭（top=True）/ W 底：轉折 A-B-C，收盤跌破/突破頸線 B 超過 1% 才確認"""
    ev, forming = [], []
    c, h, l = p["close"].values, p["high"].values, p["low"].values
    want = ("H", "L", "H") if top else ("L", "H", "L")
    for k in range(len(piv) - 2):
        a, b, cc = piv[k], piv[k + 1], piv[k + 2]
        if (a["t"], b["t"], cc["t"]) != want:
            continue
        if not (10 <= cc["i"] - a["i"] <= 150):
            continue
        if abs(cc["p"] / a["p"] - 1) > 0.05:
            continue
        neck = b["p"]
        ext = max(a["p"], cc["p"]) if top else min(a["p"], cc["p"])
        nxt_conf = piv[k + 3]["conf"] if k + 3 < len(piv) else None
        hit = None
        for j in range(cc["conf"], min(len(p), cc["i"] + 61)):
            if (top and h[j] > ext) or (not top and l[j] < ext):
                break
            if (top and c[j] < neck * 0.99) or (not top and c[j] > neck * 1.01):
                hit = j
                break
        conds = [
            {"name": "左峰高於右峰" if top else "右底高於左底", "ok": bool(cc["p"] <= a["p"]) if top else bool(cc["p"] >= a["p"])},
            {"name": f"收盤{'跌破' if top else '突破'}頸線 {neck:.2f} 超過 1%", "ok": hit is not None},
            {"name": "右峰量小於左峰（量縮）" if top else "右底量大於左底（承接）",
             "ok": bool(vol_around(p, cc["i"]) < vol_around(p, a["i"])) if top else bool(vol_around(p, cc["i"]) > vol_around(p, a["i"]))},
        ]
        pts = [(a["i"], a["p"]), (b["i"], b["p"]), (cc["i"], cc["p"])]
        if hit is not None:
            ev.append({"type": "M頭" if top else "W底", "bull": not top, "i": hit, "pts": pts,
                       "neck": [(b["i"], neck), (hit, neck)], "conds": conds})
        elif nxt_conf is None and len(p) - 1 <= cc["i"] + 60:
            forming.append({"type": ("M頭" if top else "W底") + "（成形中）", "bull": not top, "i": len(p) - 1, "pts": pts,
                            "neck": [(b["i"], neck), (len(p) - 1, neck)], "conds": conds,
                            "note": f"收盤{'跌破' if top else '站上'} {neck * (0.99 if top else 1.01):.2f} 才算確認"})
    return ev, forming


def find_hs(p, piv, top=True):
    ev, forming = [], []
    c, h, l = p["close"].values, p["high"].values, p["low"].values
    want = ("H", "L", "H", "L", "H") if top else ("L", "H", "L", "H", "L")
    for k in range(len(piv) - 4):
        s = piv[k:k + 5]
        if tuple(x["t"] for x in s) != want:
            continue
        ls, n1, hd, n2, rs = s
        if not (20 <= rs["i"] - ls["i"] <= 200):
            continue
        if top and not (hd["p"] > ls["p"] * 1.03 and hd["p"] > rs["p"] * 1.03):
            continue
        if not top and not (hd["p"] < ls["p"] * 0.97 and hd["p"] < rs["p"] * 0.97):
            continue
        if abs(rs["p"] / ls["p"] - 1) > 0.10:
            continue
        slope = (n2["p"] - n1["p"]) / (n2["i"] - n1["i"])
        neck = lambda j: n1["p"] + slope * (j - n1["i"])
        hit = None
        for j in range(rs["conf"], min(len(p), rs["i"] + 61)):
            if (top and h[j] > hd["p"]) or (not top and l[j] < hd["p"]):
                break
            if (top and c[j] < neck(j) * 0.99) or (not top and c[j] > neck(j) * 1.01):
                hit = j
                break
        name = "頭肩頂" if top else "頭肩底"
        conds = [
            {"name": "頭部明顯高於兩肩（>3%）" if top else "頭部明顯低於兩肩（>3%）", "ok": True},
            {"name": "兩肩高度相近（差距 <10%）", "ok": True},
            {"name": f"收盤{'跌破' if top else '突破'}頸線超過 1%", "ok": hit is not None},
            {"name": "右肩量小於頭部量" if top else "突破時量大於 20 日均量",
             "ok": bool(vol_around(p, rs["i"]) < vol_around(p, hd["i"])) if top else bool(hit is not None and p["volume"].iloc[hit] > p["vma20"].iloc[hit])},
        ]
        pts = [(x["i"], x["p"]) for x in s]
        nxt = piv[k + 5]["conf"] if k + 5 < len(piv) else None
        if hit is not None:
            ev.append({"type": name, "bull": not top, "i": hit, "pts": pts, "neck": [(n1["i"], n1["p"]), (hit, neck(hit))], "conds": conds})
        elif nxt is None and len(p) - 1 <= rs["i"] + 60:
            j = len(p) - 1
            forming.append({"type": name + "（成形中）", "bull": not top, "i": j, "pts": pts, "neck": [(n1["i"], n1["p"]), (j, neck(j))],
                            "conds": conds, "note": f"收盤{'跌破' if top else '站上'}頸線 {neck(j) * (0.99 if top else 1.01):.2f} 才算確認"})
    return ev, forming


def find_divergence(p, piv):
    ev = []
    rsi = p["rsi"].values
    lows = [x for x in piv if x["t"] == "L"]
    highs = [x for x in piv if x["t"] == "H"]
    for a, b in zip(lows, lows[1:]):
        if b["i"] - a["i"] <= 120 and b["p"] < a["p"] and rsi[b["i"]] > rsi[a["i"]] + 3 and rsi[a["i"]] < 40:
            ev.append({"type": "RSI 底背離", "bull": True, "i": b["conf"], "pts": [(a["i"], a["p"]), (b["i"], b["p"])],
                       "conds": [{"name": "股價創新低", "ok": True}, {"name": f"RSI 沒有創新低（{rsi[a['i']]:.0f}→{rsi[b['i']]:.0f}）", "ok": True},
                                 {"name": "從低點反彈達轉折門檻（確認日）", "ok": True}]})
    for a, b in zip(highs, highs[1:]):
        if b["i"] - a["i"] <= 120 and b["p"] > a["p"] and rsi[b["i"]] < rsi[a["i"]] - 3 and rsi[a["i"]] > 60:
            ev.append({"type": "RSI 頂背離", "bull": False, "i": b["conf"], "pts": [(a["i"], a["p"]), (b["i"], b["p"])],
                       "conds": [{"name": "股價創新高", "ok": True}, {"name": f"RSI 沒有創新高（{rsi[a['i']]:.0f}→{rsi[b['i']]:.0f}）", "ok": True},
                                 {"name": "從高點回落達轉折門檻（確認日）", "ok": True}]})
    return ev


def find_kd(p):
    ev = []
    k, d = p["k"].values, p["d"].values
    for i in range(1, len(p)):
        if k[i - 1] <= d[i - 1] and k[i] > d[i] and k[i] < 20 and d[i] < 20:
            ev.append({"type": "KD 低檔黃金交叉", "bull": True, "i": i, "pts": [],
                       "conds": [{"name": f"K 由下往上穿過 D（K={k[i]:.1f}, D={d[i]:.1f}）", "ok": True}, {"name": "K、D 都在 20 以下", "ok": True}]})
        if k[i - 1] >= d[i - 1] and k[i] < d[i] and k[i] > 80 and d[i] > 80:
            ev.append({"type": "KD 高檔死亡交叉", "bull": False, "i": i, "pts": [],
                       "conds": [{"name": f"K 由上往下穿過 D（K={k[i]:.1f}, D={d[i]:.1f}）", "ok": True}, {"name": "K、D 都在 80 以上", "ok": True}]})
    return ev


# ---------------------------------------------------------------- 5. 單根 K 棒（依使用者提供的 16 種定義）
def candle_type(o, h, l, c, prev_c):
    rng = h - l
    if rng <= 0 or prev_c <= 0:
        return None
    body = abs(c - o)
    up = h - max(o, c)
    lo = min(o, c) - l
    br = body / rng
    color = "陽" if c > o else "陰"
    if br < 0.1:
        return "十字線"
    big = body / prev_c >= 0.025
    if br <= 0.35 and lo >= 2 * body and up <= 0.1 * rng:
        return f"{color}線錘子"
    if br <= 0.35 and up >= 2 * body and lo <= 0.1 * rng:
        return f"{color}線倒錘子"
    if up <= 0.05 * rng and lo >= 0.15 * rng:
        return f"光頭{color}線"
    if lo <= 0.05 * rng and up >= 0.15 * rng:
        return f"光腳{color}線"
    if big and br >= 0.6:
        return f"大{color}線"
    if up > lo and up >= body:
        return f"上影線較長的小{color}線"
    if lo > up and lo >= body:
        return f"下影線較長的小{color}線"
    return f"小{color}線"


def zone(pos):
    if pos is None or (isinstance(pos, float) and math.isnan(pos)):
        return None
    return "高檔" if pos >= 0.8 else ("低檔" if pos <= 0.2 else "中段")


# ---------------------------------------------------------------- 6. 回測統計
def fwd(p, i):
    c = p["close"].values
    r = {}
    for hzn in HORIZONS:
        r[hzn] = float(c[i + hzn] / c[i] - 1) if i + hzn < len(c) else None
    j2 = min(len(c), i + 21)
    r["mae"] = float(p["low"].values[i + 1:j2].min() / c[i] - 1) if i + 1 < j2 else None
    r["mfe"] = float(p["high"].values[i + 1:j2].max() / c[i] - 1) if i + 1 < j2 else None
    return r


def summarize(rows, bull, hs=None):
    """rows: list of (date, fwd dict). 多方訊號：扣成本後賺錢才算成功；空方訊號：之後下跌才算成功"""
    out = {}
    for hzn in (hs or HORIZONS):
        xs = [(d, f[hzn]) for d, f in rows if f[hzn] is not None]
        n = len(xs)
        if n == 0:
            out[hzn] = {"n": 0}
            continue
        r = np.array([x for _, x in xs])
        win = (r > COST_ROUND) if bull else (r < 0)
        a = [x for d, x in xs if d < SPLIT_DATE]
        b = [x for d, x in xs if d >= SPLIT_DATE]
        wa = (np.mean([(x > COST_ROUND) if bull else (x < 0) for x in a]) if a else None)
        wb = (np.mean([(x > COST_ROUND) if bull else (x < 0) for x in b]) if b else None)
        out[hzn] = {"n": n, "win": float(win.mean()), "avg": float(r.mean()), "med": float(np.median(r)),
                    "worst": float(r.min()), "best": float(r.max()),
                    "n_a": len(a), "win_a": None if wa is None else float(wa), "n_b": len(b), "win_b": None if wb is None else float(wb),
                    "stable": bool(len(a) >= 15 and len(b) >= 15 and abs(wa - wb) < 0.10),
                    "enough": n >= MIN_N}
    return out


# ---------------------------------------------------------------- 7. 估值
CYCLICAL = {"航運業", "鋼鐵工業", "塑膠工業", "光電業", "玻璃陶瓷"}
PB_GROUP = {"金融保險"}
CYCLICAL_IDS = {"2344": "記憶體", "2408": "記憶體", "2337": "記憶體", "8299": "記憶體", "4967": "記憶體", "3260": "記憶體"}


def valuation(sid, p, industry):
    per = pd.DataFrame(load(f"per_{sid}.json"))
    rev = pd.DataFrame(load(f"rev_{sid}.json"))
    raw = p[["date", "raw_close"]].merge(per, on="date", how="inner")
    last = raw["date"].iloc[-1]
    raw = raw[raw["date"] >= str(int(last[:4]) - 5) + last[4:]].reset_index(drop=True)
    cur = raw.iloc[-1]
    cyc = industry in CYCLICAL or sid in CYCLICAL_IDS
    use_pb = cyc or industry in PB_GROUP or cur["PER"] <= 0
    reason = ("景氣循環股（" + CYCLICAL_IDS.get(sid, industry) + "）：獲利高峰時本益比反而最低，改用股價淨值比") if cyc else (
        "金融股的獲利跟著投資損益大幅波動，業界慣用股價淨值比評價" if industry in PB_GROUP else (
        "目前虧損或無本益比，改用股價淨值比" if cur["PER"] <= 0 else ""))
    key = "PBR" if use_pb else "PER"
    s = raw[raw[key] > 0].copy()
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    mult = [float(s[key].quantile(q)) for q in qs]
    s["base"] = s["raw_close"] / s[key]          # 隱含 EPS(近四季) 或 每股淨值
    idx = list(range(0, len(s), 3))
    if idx[-1] != len(s) - 1:
        idx.append(len(s) - 1)
    sd, sc_, sb = s["date"].tolist(), s["raw_close"].tolist(), s["base"].tolist()
    band = {"dates": [sd[i] for i in idx], "close": [round(sc_[i], 2) for i in idx],
            "lines": [[round(sb[i] * m, 2) for i in idx] for m in mult], "mult": [round(m, 2) for m in mult]}
    pct = float((s[key] < cur[key]).mean())
    base = float(cur["raw_close"] / cur[key])
    # 營收趨勢：近 3 個月、近 12 個月年增率（官方月營收）
    rev = rev.sort_values(["revenue_year", "revenue_month"]).reset_index(drop=True)
    g3 = g12 = None
    if len(rev) >= 24:
        g12 = float(rev["revenue"].iloc[-12:].sum() / rev["revenue"].iloc[-24:-12].sum() - 1)
        g3 = float(rev["revenue"].iloc[-3:].sum() / rev["revenue"].iloc[-15:-12].sum() - 1)
    rev_last = f"{int(rev['revenue_year'].iloc[-1])}/{int(rev['revenue_month'].iloc[-1]):02d}" if len(rev) else None
    dy = float(cur["dividend_yield"]) / 100
    price = float(cur["raw_close"])
    g = max(-0.3, min(0.5, g3 if g3 is not None else 0.0))
    if use_pb:
        sc = {"保守": base * mult[1], "中性": base * mult[2], "樂觀": base * mult[3]}
        formula = f"每股淨值 {base:.2f} × 歷史股價淨值比（25 / 50 / 75 百分位：{mult[1]:.2f} / {mult[2]:.2f} / {mult[3]:.2f}）+ 現金殖利率"
    else:
        sc = {"保守": base * (1 + min(g, 0)) * mult[1], "中性": base * (1 + g / 2) * mult[2], "樂觀": base * (1 + g) * mult[3]}
        formula = (f"近四季 EPS {base:.2f} × 獲利成長假設 × 歷史本益比（25 / 50 / 75 百分位：{mult[1]:.1f} / {mult[2]:.1f} / {mult[3]:.1f}）+ 現金殖利率。"
                   f"成長假設取近 3 個月營收年增率 {g*100:+.1f}%（上限 +50%、下限 −30%）：保守只計衰退不計成長、中性取一半、樂觀全取")
    scen = {k: {"target": round(v, 2), "ret": round(v / price - 1 + dy, 4)} for k, v in sc.items()}
    warn = None
    if pct <= 0.05 or pct >= 0.95:
        warn = f"目前{'本益比' if not use_pb else '股價淨值比'}在近 5 年的極端位置（{pct*100:.0f} 百分位）。情境假設它會回到歷史區間，但產業結構改變時，這個假設可能不成立。"
    return {"key": "股價淨值比" if use_pb else "本益比", "reason": reason, "cur": float(cur[key]), "pct": pct, "base": base,
            "price": price, "date": cur["date"], "dy": dy, "g3": g3, "g12": g12, "g_used": g, "rev_last": rev_last, "scen": scen,
            "formula": formula, "warn": warn, "band": band, "use_pb": bool(use_pb)}


# ---------------------------------------------------------------- 主流程
def analyze(sid, calendar):
    p, rep = clean_and_check(sid, calendar)
    p = indicators(p)
    piv = zigzag(p)
    events, forming = [], []
    for fn in (lambda: find_double(p, piv, True), lambda: find_double(p, piv, False), lambda: find_hs(p, piv, True), lambda: find_hs(p, piv, False)):
        e, f = fn()
        events += e
        forming += f
    events += find_divergence(p, piv) + find_kd(p)
    excl = p["exclude"].values
    events = [e for e in events if not excl[e["i"]] and e["i"] >= 60]
    for e in events:
        e["date"] = p["date"].iloc[e["i"]]
        e["fwd"] = fwd(p, e["i"])
        e["close"] = float(p["close"].iloc[e["i"]])
    # 單根 K 棒
    o, h, l, c = (p[x].values for x in ("open", "high", "low", "close"))
    candles = []
    for i in range(60, len(p)):
        t = candle_type(o[i], h[i], l[i], c[i], c[i - 1])
        z = zone(p["pos60"].iloc[i])
        candles.append((i, t, z))
    return p, rep, piv, events, forming, candles


HW = [4, 8, 13, 26]     # 週 K：持有 4、8、13、26 週（約 1、2、3、6 個月）
HM = [3, 6, 12]         # 月 K：只標註、不做統計；事後結果看 3、6、12 個月


def resample(p, rule):
    d = pd.to_datetime(p["date"])
    if rule == "W":
        key = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    else:
        key = d.dt.strftime("%Y-%m")
    g = p.assign(_k=key.values).groupby("_k", sort=True)
    return pd.DataFrame({"date": g["date"].first(), "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last(), "volume": g["volume"].sum(), "raw_close": g["raw_close"].last(),
                         "exclude": g["exclude"].any()}).reset_index(drop=True)


def patterns_tf(p, rule):
    """在週 K 或月 K 上跑同一套型態辨識（轉折點、M 頭／W 底、頭肩、背離、KD）"""
    hs = HW if rule == "W" else HM
    w = indicators(resample(p, rule))
    piv = zigzag(w)
    ev, fm = [], []
    for top in (True, False):
        a, b = find_double(w, piv, top); ev += a; fm += b
        a, b = find_hs(w, piv, top); ev += a; fm += b
    ev += find_divergence(w, piv) + find_kd(w)
    minbar = 26 if rule == "W" else 12
    excl = w["exclude"].values
    c = w["close"].values
    ev = [x for x in ev if not excl[x["i"]] and x["i"] >= minbar]
    for x in ev:
        x["date"] = w["date"].iloc[x["i"]]
        x["fwd"] = {h: (float(c[x["i"] + h] / c[x["i"]] - 1) if x["i"] + h < len(c) else None) for h in hs}
    base = [{h: c[i + h] / c[i] - 1 for h in hs if i + h < len(c)} for i in range(minbar, len(c)) if not excl[i]]
    return w, ev, fm, base


def pack_dated(w, x):
    d = w["date"].values
    return {"type": x["type"], "bull": x["bull"], "date": str(d[x["i"]]),
            "pts": [[str(d[a]), round(float(b), 2)] for a, b in x["pts"]],
            "neck": [[str(d[a]), round(float(b), 2)] for a, b in x.get("neck", [])],
            "conds": x["conds"], "fwd": x.get("fwd"), "note": x.get("note")}


LONG_DEFAULT = set(ETF) | set(INDEX) | {"2330", "2412"}
IND_NAME = {"化學生技醫療": "生技醫療業", "其他電子類": "其他電子業"}
MIN_BARS = 70


def dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=lambda o: o.item() if isinstance(o, np.generic) else None)


MSNAP = os.path.join(RAW, "market")
SNAP_KEYS = ("day", "scores", "importance", "summary", "rows", "n_stocks", "n_universe_today", "last_label", "hold_rules", "recovery",
             "oos_importance", "live_m", "surge")


def save_market_snapshot(mres):
    """最近一次成功的全市場結果存進 data 分支（raw/market/），下次抓不到資料時沿用"""
    import pickle, tarfile
    os.makedirs(MSNAP, exist_ok=True)
    with open(os.path.join(MSNAP, "last.pkl"), "wb") as fh:
        pickle.dump({k: mres.get(k) for k in SNAP_KEYS}, fh)
    with tarfile.open(os.path.join(MSNAP, "m.tar.gz"), "w:gz") as tf:
        tf.add(os.path.join(OUT, "m"), arcname="m")
    print("market snapshot saved", mres["day"])


def load_market_snapshot():
    import pickle
    try:
        with open(os.path.join(MSNAP, "last.pkl"), "rb") as fh:
            snap = pickle.load(fh)
        snap["_from_snap"] = True
        snap["summary"] = dict(snap["summary"])
        return snap
    except Exception as ex:
        print("no market snapshot", ex)
        return None


def restore_lite(snap):
    import tarfile, shutil
    d = os.path.join(OUT, "m")
    shutil.rmtree(d, ignore_errors=True)
    try:
        with tarfile.open(os.path.join(MSNAP, "m.tar.gz"), "r:gz") as tf:
            tf.extractall(OUT, filter="data")
        print("lite pages restored from snapshot", snap["day"])
    except Exception as ex:
        print("restore lite failed", ex)


def write_surge(use, mstale):
    """噴出模型（P6）的清單：site/m/surge.json。全市場沿用前幾天的結果時，清單也沿用並標日期"""
    sg = (use or {}).get("surge")
    if not sg:
        return
    out = {k: v for k, v in sg.items() if k != "log"}
    out.update(stale=mstale, buy_hint=str(np.busday_offset(sg["day"], 1, roll="forward")),
               exit_hint=str(np.busday_offset(sg["day"], M.H, roll="forward")), tp=M.SURGE_TP, liq_min=M.SURGE_LIQ / 1e4,
               cost=COST_ROUND)
    os.makedirs(os.path.join(OUT, "m"), exist_ok=True)
    dump(os.path.join(OUT, "m", "surge.json"), out)
    print("surge written", sg["day"], len(out["top"]))


def pick_market(mres, snap, last_day, cal, max_gap=5):
    """回傳 (要用的全市場結果, 沿用的日期或 None)。今天的優先；否則用最近的一份，跟今天差不超過 max_gap 個交易日"""
    cands = [x for x in (mres, snap) if x and x.get("summary") and x.get("day")]
    for x in cands:
        if x["day"] == last_day:
            return x, None
    cands = [x for x in cands if x["day"] < last_day]
    if not cands:
        return None, None
    x = max(cands, key=lambda c: c["day"])
    gap = sum(1 for d in cal if x["day"] < d <= last_day)
    return (x, x["day"]) if gap <= max_gap else (None, None)


def write_research():
    """研究紀錄頁：research/reports、research/design 的報告轉成 HTML（site/research.json），網站上照日期列出"""
    import glob
    import re
    try:
        import markdown
    except ImportError:
        print("markdown not installed, skip research log")
        return
    out = []
    for kind, pat in (("報告", "reports"), ("設計", "design")):
        for fp in glob.glob(os.path.join(ROOT, "research", pat, "*.md")):
            txt = open(fp, encoding="utf-8").read()
            fn = os.path.basename(fp)
            m = re.match(r"(\d{4}-\d{2}-\d{2})_(.+)\.md$", fn)
            if not m:
                continue
            title = next((l[2:].strip() for l in txt.splitlines() if l.startswith("# ")), m.group(2))
            body = re.sub(r"^# .*\n", "", txt, count=1)
            # Python-Markdown 要求清單、表格前面有空行；報告常常直接接在段落後面，補上
            lines, fixed = body.split("\n"), []
            blk = re.compile(r"^\s*([-*] |\d+\. |\|)")
            for i, l in enumerate(lines):
                if blk.match(l) and fixed and fixed[-1].strip() and not blk.match(fixed[-1]) and not fixed[-1].startswith("  "):
                    fixed.append("")
                fixed.append(l)
            body = "\n".join(fixed)
            out.append({"date": m.group(1), "kind": kind, "file": fn, "title": title,
                        "html": markdown.markdown(body, extensions=["tables"])})
    out.sort(key=lambda r: (r["date"], r["file"]), reverse=True)
    dump(os.path.join(OUT, "research.json"), out)
    print("research log", len(out))


def write_lite(mres):
    """自選股以外的簡易個股頁：site/m/{代號}.json、搜尋清單 site/m/list.json、日期 site/m/cal.json"""
    d = os.path.join(OUT, "m")
    if os.path.isdir(d):
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
    os.makedirs(d, exist_ok=True)
    lst = []
    for sid, L in sorted(mres["lite"].items()):
        dump(os.path.join(d, f"{sid}.json"), L)
        lst.append([sid, L["name"], L["mkt"], L.get("score"), L.get("ind"), L.get("px"), L.get("chg")])
    dump(os.path.join(d, "list.json"), {"day": mres["day"], "rows": lst})
    dump(os.path.join(d, "cal.json"), mres["cal"])
    dump(os.path.join(d, "screen.json"), screen_rows(mres))
    print("lite pages", len(lst))


def screen_rows(mres):
    """選股頁：今天有交易的股票，一檔一列
    [代號, 名稱, 上市/上櫃, 產業, 分數, 收盤, 漲跌, 平均成交金額, 近60日比大盤, 近20日漲跌, 離年線, 本益比, 殖利率, 月營收年增, 分數排名, 上一個交易日分數, 上一個交易日離年線, 跨過 80 的事件（up/down，有緩衝區）, 今天單日分數]"""
    r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
    by = {r["sid"]: r for r in mres["rows"]}
    # 上一個交易日的分數：用同一個模型、同一種 5 日平均算（P4），跟今天可以直接比；舊的快照沒有這個欄位時才看 log_m
    prev = {r["sid"]: r.get("score_prev") for r in mres["rows"] if r.get("score_prev") is not None}
    d = os.path.join(RAW, "log_m")
    days = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json") and f[:-5] < mres["day"]) if os.path.isdir(d) else []
    if not prev and days:
        prev = json.load(open(os.path.join(d, days[-1] + ".json")))
    out = []
    for sid, L in sorted(mres["lite"].items()):
        r = by.get(sid, {})
        out.append([sid, L["name"], L["mkt"], L.get("ind"), L.get("score"), L.get("px"), L.get("chg"),
                    None if L.get("liq") is None else round(L["liq"] / 1e4), r4(r.get("rs60")), r4(r.get("r20")),
                    r4(r.get("d_ma200")), L.get("pe"), L.get("dy"), (L.get("rev") or {}).get("yoy"), L.get("rank"),
                    prev.get(sid), r4(r.get("prev_d_ma200")), r.get("ev"), r.get("score1")])
    cal_ = [c for c in (mres.get("cal") or []) if c < mres["day"]]
    prev_day = cal_[-1] if prev and any(r.get("score_prev") is not None for r in mres["rows"]) and cal_ else (days[-1] if days else None)
    return {"day": mres["day"], "prev_day": prev_day, "rows": out}


def load_info():
    info = {}
    for r in load("info.json")["data"]:
        sid = r["stock_id"]
        r = dict(r)
        r["industry_category"] = IND_NAME.get(r["industry_category"], r["industry_category"])
        old = info.get(sid)
        # 同一檔可能有多筆：市場優先上市／上櫃（不是興櫃），產業優先比較具體的（不是「電子工業」）
        if old is None or (old["type"] == "emerging" and r["type"] != "emerging") or \
                (old["type"] == r["type"] and old["industry_category"] in ("電子工業", "") and r["industry_category"] not in ("電子工業", "")):
            info[sid] = r
    return info


# 細分族群：官方產業分類太粗（例如半導體業一次 30 檔），依各公司主要業務再分。沒列到的用官方產業分類
THEMES = {
    "ETF・市值型": ["0050", "006208"], "ETF・主動式": ["00981A", "00403A", "00993A"],
    "ETF・海外": ["00662", "00646"], "ETF・槓桿": ["00631L"],
    "晶圓代工": ["2330", "2303", "5347", "6770"],
    "IC 設計／矽智財": ["2454", "3443", "6415", "6643", "4919"],
    "記憶體": ["2344", "2337", "2408", "8299", "4967", "5289"],
    "封裝測試": ["6239", "6147", "2369", "3264", "3374"],
    "半導體設備／檢測": ["6515", "6640", "5443", "6187", "3583", "7769", "6830"],
    "半導體材料": ["3532", "1560", "1785", "2338"],
    "化合物半導體": ["3105", "4991"],
    "光通訊／CPO": ["3363", "3163", "4979", "3450", "4977", "6442", "3081"],
    "PCB／載板／銅箔基板": ["3037", "8046", "3189", "4958", "2368", "2383", "6213", "8358"],
    "被動元件": ["2327", "2492", "3026"],
    "散熱": ["3017", "8996"],
    "伺服器／電腦代工": ["2382", "3231", "2356", "2324", "3693"],
    "網通／衛星": ["2345", "2485", "3491"],
    "電信": ["2412"],
    "面板": ["2409", "3481", "8064", "4960"],
    "LED／太陽能": ["3714", "6443"],
    "電源／電力": ["2308", "1513"],
    "塑化": ["1303", "1326"],
    "生技": ["6919", "6446"],
}
THEME_OF = {s: g for g, ss in THEMES.items() for s in ss}
GROUP_ORDER = ["大盤"] + list(THEMES)


def group_of(s, info):
    if s in INDEX:
        return "大盤"
    return THEME_OF.get(s) or info.get(s, {}).get("industry_category") or "其他"


def main():
    sids = list(dict.fromkeys(WATCH + EXTRA))
    have = [s for s in sids if os.path.exists(os.path.join(RAW, f"price_{s}.json"))]
    status = load_opt("fetch_status.json", {}) or {}
    cal = sorted(set().union(*[{r["date"] for r in load(f"price_{s}.json") if r["close"] > 0} for s in ["2330", "2412", "2303"] if s in have]))
    info = load_info()
    allev, candle_rows = {}, {}
    base_rows = {h: [] for h in HORIZONS}
    allev_w, base_w = {}, {h: [] for h in HW}
    stocks, uni_short, short_hist = {}, [], {}
    feats, closes = [], {}
    mk = pd.DataFrame(load("price_TAIEX.json"))[["date", "close"]].rename(columns={"close": "mc"})
    for s in have:
        p, rep = clean_and_check(s, cal)
        if len(p) < MIN_BARS:
            if s in WATCH:
                short_hist[s] = (p, rep)
            continue
        p, rep, piv, events, forming, candles = analyze(s, cal)
        excl = p["exclude"].values
        cvals = p["close"].values
        comp = PL.short_components(p, [e for e in events])
        if s not in ETF and s not in INDEX and len(p) >= 250:   # ETF、指數、上市未滿一年的不放進統計母體
            for e in events:
                allev.setdefault(e["type"], []).append((e["date"], e["fwd"], s))
            for i, t, z in candles:
                if t is None or z is None or excl[i]:
                    continue
                candle_rows.setdefault((t, z), []).append((p["date"].iloc[i], fwd_light(cvals, i)))
            for i in range(60, len(p)):
                if excl[i]:
                    continue
                for hzn in HORIZONS:
                    if i + hzn < len(p):
                        base_rows[hzn].append(cvals[i + hzn] / cvals[i] - 1)
            uni_short.append((p["date"].values, p["open"].values, p["high"].values, p["low"].values, cvals, p["atr"].values, comp, excl, s))
            f = M.features(p, mk, load_per(s), load_inst(s), load_opt(f"rev_{s}.json", []), comp["sig"])
            f["sid"] = s
            feats.append(f)
            closes[s] = pd.Series(cvals, index=p["date"].values)
        tfw = None
        if s not in INDEX:
            w, ev_w, fm_w, bw = patterns_tf(p, "W")
            tfw = (w, ev_w, fm_w)
            if s not in ETF and len(p) >= 250:
                for x in ev_w:
                    allev_w.setdefault(x["type"], []).append((x["date"], x["fwd"]))
                for r in bw:
                    for h, v in r.items():
                        base_w[h].append(v)
        if s in WATCH:
            if tfw is None:
                w, ev_w, fm_w, _ = patterns_tf(p, "W")
                tfw = (w, ev_w, fm_w)
            m, ev_m, fm_m, _ = patterns_tf(p, "M")
            stocks[s] = (p, rep, piv, events, forming, candles, comp, tfw, (m, ev_m, fm_m))
        print(s, info.get(s, {}).get("stock_name"), len(p), "events", len(events), "issues", len(rep["issues"]))

    baseline = {h: {"n": len(v), "up": float(np.mean(np.array(v) > COST_ROUND)), "down": float(np.mean(np.array(v) < 0)), "avg": float(np.mean(v))}
                for h, v in base_rows.items()}
    stats = {}
    for t, rows in allev.items():
        bull = not any(k in t for k in ("M頭", "頭肩頂", "頂背離", "死亡交叉"))
        stats[t] = {"bull": bull, "s": summarize([(d, f) for d, f, _ in rows], bull)}
    cstats = {}
    for (t, z), rows in candle_rows.items():
        cstats.setdefault(t, {})[z] = summarize([(d, {**f}) for d, f in rows], True)
    # ---- 綜合分數：walk-forward 回測 + 今天的分數 ----
    print("model…", len(feats))
    fdf = pd.concat(feats, ignore_index=True)
    oos = M.walk_forward(fdf)
    rk = oos.groupby("date")["pred"].rank(pct=True)
    oos["mdir"] = np.where(rk >= 0.8, 1, np.where(rk <= 0.2, -1, 0))
    mdir = {sid: dict(zip(g["date"], g["mdir"])) for sid, g in oos.groupby("sid")}
    b0050, _ = clean_and_check("0050", cal)
    model_sum = M.summary(oos, pd.Series(b0050["close"].values, index=b0050["date"].values))
    model_sum["n_stocks"] = int(oos["sid"].nunique())
    model_sum["version"] = {"v": M.MODEL_VERSION, "changes": M.MODEL_CHANGES, "n_feats": len(M.FCOLS),
                            "last_label": str(fdf.loc[fdf["fwd"].notna(), "date"].max()), "data": str(fdf["date"].max())}
    # 全市場驗證（研究報告 P0-2b 的固定結果；只用價格特徵，跟網站模型不完全相同）
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "reports", "p02b_results.json"), encoding="utf-8") as fh:
            vb = json.load(fh)
        b, a_ = vb["B"], vb["A"]
        model_sum["full_market"] = {
            "report": "2026-12-06_P0-2b_universe.md", "start": min(b["ic_year"]), "end": max(b["ic_year"]),
            "stocks_per_day": b["stocks_per_day"], "stocks": b["stocks"], "ic": b["ic"], "ic_ci": b["ic_ci"],
            "q5_ex": b["quintile_excess"]["q"]["5"][0], "q5_ci": b["quintile_excess"]["q"]["5"][1:],
            "q5_years_pos": b["quintile_excess"]["q5_years_pos"], "years": len(b["ic_year"]),
            "top10_excess": b["excess_med"], "top10_excess_lo": b["excess_lo"], "top10_excess_hi": b["excess_hi"],
            "top10_years_pos": b["excess_years_pos"], "ew_cagr": b["ew_med"], "a119_ew_cagr": a_["ew_med"]}
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "reports", "p1_results.json"), encoding="utf-8") as fh:
            model_sum["full_market"]["calib"] = json.load(fh)["calib5_m20_20"]
    except Exception as ex:
        print("full-market validation not loaded", ex)
    # 持有天數驗證（P1b：分數前 20% 抱 60 天 vs 20 天；P1c：短線計畫加 40/60 天）
    try:
        rd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "reports")
        with open(os.path.join(rd, "p1b_results.json"), encoding="utf-8") as fh:
            hb = json.load(fh)
        pick = lambda x: {k: x[k] for k in ("excess_med", "excess_lo", "excess_hi", "mdd_med", "mdd_worst", "cost_year")}
        hp = {"site": {"h20": pick(hb["site"]["h20"]), "h60": pick(hb["site"]["h60"]), "better": hb["site"]["cmp"]["better"],
                       "years": hb["site"]["cmp"]["years"], "adopt": hb["site"]["cmp"]["adopt"]},
              "full": {"h20": pick(hb["full"]["h20"]), "h60": pick(hb["full"]["h60"]), "better": hb["full"]["cmp"]["better"],
                       "years": hb["full"]["cmp"]["years"]}}
        with open(os.path.join(rd, "p1c_shortplan.json"), encoding="utf-8") as fh:
            sp = json.load(fh)["rule"]
        hp["short_plan"] = {"years_better": sp["years_better"], "years": sp["years"], "adopt": sp["adopt"]}
        try:
            with open(os.path.join(rd, "p1e_exec.json"), encoding="utf-8") as fh:
                ex = json.load(fh)["site"]["strategy"]["open_slip"]
            hp["exec"] = {"h20": ex["h20"]["excess_med"], "h60": ex["h60"]["excess_med"]}
        except Exception as e2:
            print("exec results not loaded", e2)
        model_sum["hold_period"] = hp
    except Exception as ex:
        print("hold-period validation not loaded", ex)
    try:
        lt = fdf[fdf["date"] == fdf["date"].max()][["mkt_ma200", "mkt_r20"]].dropna()
        errors = M.error_analysis(oos, tuple(lt.iloc[0]) if len(lt) else None)
    except Exception as ex:
        print("error analysis failed", ex)
        errors = None
    try:
        hold_rules = M.hold_rules(oos, closes, pd.Series(b0050["close"].values, index=b0050["date"].values))
    except Exception as ex:
        print("hold rules failed", ex)
        hold_rules = None
    try:
        port = M.portfolio_stats(fdf, closes, pd.Series(b0050["close"].values, index=b0050["date"].values))
    except Exception as ex:
        print("portfolio stats failed", ex)
        port = None
    try:
        import overnight
        ovn = overnight.summary(load("price_TAIEX.json"))
    except Exception as ex:
        print("overnight summary failed", ex)
        ovn = None
    try:
        import fetch as _F
        rec = M.recovery_stats(oos, closes, pd.Series(b0050["close"].values, index=b0050["date"].values), set(_F.EXTRA))
    except Exception as ex:
        print("recovery stats failed", ex)
        rec = None
    last_day, scores, importance = M.final_scores(fdf)
    live = prediction_log(last_day, scores, closes, cal)        # 上線紀錄（自選股模型，2026-12-02 起）
    # ---- 全市場（P0-2c 驗證過）：分數改成在全市場成交量夠的股票裡排名；統計頁換成全市場的回測 ----
    mres, noscore = None, {}
    try:
        import market as MK
        mres = MK.run(pd.Series(b0050["close"].values, index=b0050["date"].values))
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print("market failed, keep watchlist model", ex)
    # 全市場這次沒算出今天的分數（官方資料抓不到等）：沿用最近一次成功的全市場分數並標示日期，
    # 不要悄悄換回只在自選股裡排名；超過 5 個交易日才退回自選股模型，網站也會寫明
    oos_imp = live_m = None
    snap = load_market_snapshot()
    use, mstale = pick_market(mres, snap, last_day, cal)
    if use is not None and mres is not use:
        mres = use
    if use is not None:
        ms = mres["summary"]
        ms.update({"n_stocks": mres["n_stocks"], "n_today": mres["n_universe_today"], "universe_kind": "market",
                   "hold_period": model_sum.get("hold_period"),
                   "version": {**model_sum["version"], "last_label": mres["last_label"], "data": mres["day"]},
                   "compare119": {"n": model_sum.get("n_stocks"), "ic": model_sum.get("ic"),
                                  "q5": (model_sum.get("q5_ex") or {}).get("mean")}})
        ms.pop("stale_day", None)
        oos_imp, live_m = mres.get("oos_importance"), mres.get("live_m")
        if mres.get("hold_rules"):           # 持股健檢的統計也換成全市場（P2）
            hold_rules = mres["hold_rules"]
        if mres.get("recovery"):
            rec = mres["recovery"]
        if mstale:
            ms["stale_day"] = mstale
            print("market: use scores of", mstale, "(today", last_day, ")")
        model_sum = ms
        scores, importance = mres["scores"], mres["importance"]
        noscore = {r["sid"]: r["noscore"] for r in mres["rows"] if r["noscore"]}
        if not mstale:                  # 上線紀錄只記當天真的算出來的分數
            os.makedirs(os.path.join(RAW, "log_m"), exist_ok=True)
            with open(os.path.join(RAW, "log_m", f"{mres['day']}.json"), "w", encoding="utf-8") as fh:
                json.dump({r.sid: int(r.score) for r in scores.itertuples()}, fh, separators=(",", ":"))
            if mres.get("surge"):           # 噴出模型（P6）的上線紀錄（PROTOCOL 第 6 節）
                os.makedirs(os.path.join(RAW, "log_s"), exist_ok=True)
                with open(os.path.join(RAW, "log_s", f"{mres['day']}.json"), "w", encoding="utf-8") as fh:
                    json.dump(mres["surge"]["log"], fh, separators=(",", ":"))
        dump(os.path.join(OUT, "market.json"), {"day": mres["day"], "rows": mres["rows"]})
    else:
        model_sum["market_fail"] = True
        print("market unavailable (no result within 5 trading days) → watchlist model, labelled on site")
    write_research()
    if mres and mres.get("lite") and use is mres:
        write_lite(mres)
        if not mstale and not (snap and snap.get("day") == mres["day"] and snap.get("_from_snap")):
            save_market_snapshot(mres)
    elif snap:                          # 沿用、或全市場整個不能用時：至少把上次的簡易頁、選股頁放回去（頁面上有日期）
        restore_lite(snap)
    write_surge(use, mstale)
    score_of = {r.sid: r for r in scores.itertuples()}
    print("backtest short…", len(uni_short))
    bt_short = PL.backtest_short([(d, o, h, l, c, a, {"dir": np.array([mdir.get(s, {}).get(x, 0) for x in d])}, ex)
                                  for d, o, h, l, c, a, comp, ex, s in uni_short])

    os.makedirs(os.path.join(OUT, "stocks"), exist_ok=True)
    overview, long_items = [], []

    def base_item(s, p, rep):
        c = p["close"].values
        return {"sid": s, "name": info.get(s, {}).get("stock_name", "加權指數" if s in INDEX else s), "group": group_of(s, info),
                "industry": group_of(s, info), "market": "指數" if s in INDEX else {"twse": "上市", "tpex": "上櫃"}.get(info.get(s, {}).get("type"), ""),
                "etf": s in ETF, "index": s in INDEX, "lev": s in LEVERAGED,
                "price": float(p["raw_close"].iloc[-1]), "chg": float(c[-1] / c[-2] - 1) if len(c) > 1 else 0.0,
                "mode": "long" if s in LONG_DEFAULT else "short",
                "report": {k: rep.get(k) for k in ("rows", "first", "ex_events", "anomalies", "missing_days", "zero_rows", "issues", "cross")}}

    for s, (p, rep, piv, events, forming, candles, comp, tfw, tfm) in stocks.items():
        etf = s in ETF or s in INDEX
        name = info.get(s, {}).get("stock_name", "加權指數" if s in INDEX else s)
        ind = group_of(s, info)
        rep["cross"] = cross_check(s, p, info.get(s, {}).get("type"))
        val = None
        if not etf and os.path.exists(os.path.join(RAW, f"per_{s}.json")) and os.path.exists(os.path.join(RAW, f"rev_{s}.json")):
            try:
                val = valuation(s, p, ind)
            except Exception as ex:   # 本益比資料不足（例如剛上市）：不做估值
                print("  valuation skip", s, ex)
        vser = None
        if val:
            per = pd.DataFrame(load(f"per_{s}.json"))
            key = "PBR" if val["use_pb"] else "PER"
            m = p[["date"]].merge(per[["date", key]], on="date", how="left")[key].replace(0, np.nan).ffill().values
            vser = m.astype(float)
        lcomp = PL.long_components(p, vser, etf or val is None)
        if s not in INDEX:
            long_items.append((p["close"].values, lcomp["status"]))
        sc = score_of.get(s)
        sp = PL.short_plan(p, comp, bt_short, None if sc is None or p["date"].iloc[-1] != last_day else int(sc.score))
        if sc is not None:
            sp["why"] = [{"k": k, "name": M.FEATS[k], "pct": round(float(getattr(sc, "p_" + k)), 2)}
                         for k, _ in [x for x in importance if not x[0].startswith("mkt_")][:8]   # 大盤指標每檔都一樣，排名沒有意義
                         if not np.isnan(getattr(sc, "p_" + k))]
        lp = PL.long_plan(p, lcomp, val, etf or val is None)
        last_i, last_t, last_z = candles[-1]
        keep = 750   # 圖只放近 3 年；分析用完整歷史
        off = max(0, len(p) - keep)
        ser = {"d": p["date"].tolist()[off:], "o": r2(p["open"])[off:], "h": r2(p["high"])[off:], "l": r2(p["low"])[off:],
               "c": r2(p["close"])[off:], "v": [int(x) for x in p["volume"]][off:], "rc": r2(p["raw_close"])[off:]}

        def shift(e):
            return {"type": e["type"], "bull": e["bull"], "i": int(e["i"]) - off, "date": p["date"].iloc[e["i"]],
                    "pts": [[int(a) - off, round(float(b), 2)] for a, b in e["pts"]],
                    "neck": [[int(a) - off, round(float(b), 2)] for a, b in e.get("neck", [])],
                    "conds": e["conds"], "fwd": e.get("fwd"), "note": e.get("note")}
        n = len(p)
        recent = [e for e in events if kind_of(e["type"]) != "kd" and e["i"] >= n - 10]
        tag = forming[0]["type"] if forming else (recent[-1]["type"] if recent else None)
        tag_bull = forming[0]["bull"] if forming else (recent[-1]["bull"] if recent else None)
        it = base_item(s, p, rep)
        if s in noscore:
            it["noscore"] = noscore[s]
        it.update({"tag": tag, "tag_bull": tag_bull, "sdir": sp["dir"], "sscore": sp["score"], "lstat": lp["status"], "mscore": sp.get("mscore"),
                   "sreason": ((f"綜合分數 {sp['mscore']}，排在全部股票的前 {max(1, 100 - sp['mscore'])}%" if sp.get("mscore") is not None else "")
                               + ("。技術面：" if sp.get("mscore") is not None else "")
                               + ("；".join(x["txt"] for x in sp["comps"] if x["v"] != 0) or "趨勢、動能、訊號都不明確")),
                   "lreason": "；".join(x["txt"] for x in lp["comps"])})
        overview.append(it)
        vis = [e for e in events if min([e["i"]] + [a for a, _ in e["pts"]]) >= off]
        visf = [e for e in forming if min([e["i"]] + [a for a, _ in e["pts"]]) >= off]
        dump(os.path.join(OUT, "stocks", f"{s}.json"),
             {"sid": s, "name": name, "industry": ind, "etf": s in ETF, "index": s in INDEX, "lev": s in LEVERAGED, "series": ser, "report": rep, "val": val,
              "events": [shift(e) for e in vis], "forming": [shift(e) for e in visf],
              "candle": {"type": last_t, "zone": last_z, "date": p["date"].iloc[last_i]},
              "pivots": [[int(x["i"]) - off, round(float(x["p"]), 2), x["t"], int(x["conf"]) - off] for x in piv[-40:] if x["i"] >= off],
              "short": sp, "long": lp,
              "tf": {"W": {"events": [pack_dated(tfw[0], x) for x in tfw[1]], "forming": [pack_dated(tfw[0], x) for x in tfw[2]]},
                     "M": {"events": [pack_dated(tfm[0], x) for x in tfm[1]], "forming": [pack_dated(tfm[0], x) for x in tfm[2]]}}})
    for s, (p, rep) in short_hist.items():
        rep["cross"] = cross_check(s, p, info.get(s, {}).get("type"))
        it = base_item(s, p, rep)
        it.update({"thin": True, "note": f"上市只有 {len(p)} 個交易日，資料還不夠做型態和交易計畫（至少要 {MIN_BARS} 天）"})
        overview.append(it)
        dump(os.path.join(OUT, "stocks", f"{s}.json"),
             {"sid": s, "name": it["name"], "industry": it["group"], "etf": s in ETF, "index": False, "lev": s in LEVERAGED, "thin": True, "note": it["note"],
              "series": {"d": p["date"].tolist(), "o": r2(p["open"]), "h": r2(p["high"]), "l": r2(p["low"]), "c": r2(p["close"]),
                         "v": [int(x) for x in p["volume"]], "rc": r2(p["raw_close"])},
              "report": rep, "val": None, "events": [], "forming": [], "candle": None, "pivots": [], "short": None, "long": None})
    pending = [s for s in WATCH if s not in stocks and s not in short_hist]
    for s in pending:
        overview.append({"sid": s, "name": info.get(s, {}).get("stock_name", s), "group": group_of(s, info), "industry": group_of(s, info),
                         "pending": True, "etf": s in ETF, "index": s in INDEX, "mode": "long" if s in LONG_DEFAULT else "short"})
    # 依產業分組：大盤、ETF 在最前面，其他依檔數多寡排序；組內照使用者原本順序
    pos = {s: i for i, s in enumerate(WATCH)}
    cnt = {}
    for o in overview:
        cnt[o["group"]] = cnt.get(o["group"], 0) + 1
    rank = lambda g: (GROUP_ORDER.index(g), 0, g) if g in GROUP_ORDER else (len(GROUP_ORDER), -cnt[g], g)
    tpos = {s: i for ss in THEMES.values() for i, s in enumerate(ss)}   # 族群內：龍頭排前面
    overview.sort(key=lambda o: (rank(o["group"]), tpos.get(o["sid"], 100 + pos.get(o["sid"], 999))))
    groups = []
    for o in overview:
        if not groups or groups[-1]["name"] != o["group"]:
            groups.append({"name": o["group"], "sids": []})
        groups[-1]["sids"].append(o["sid"])
    bt_long = PL.backtest_long(long_items)
    stats_w = {}
    for t, rows in allev_w.items():
        bull = not any(k in t for k in ("M頭", "頭肩頂", "頂背離", "死亡交叉"))
        stats_w[t] = {"bull": bull, "s": summarize(rows, bull, HW)}
    baseline_w = {h: {"n": len(v), "up": float(np.mean(np.array(v) > COST_ROUND)), "down": float(np.mean(np.array(v) < 0)), "avg": float(np.mean(v))}
                  for h, v in base_w.items()}
    dump(os.path.join(OUT, "index.json"),
         {"generated": cal[-1], "cost_round": COST_ROUND, "cost_short": PL.COST_SHORT, "horizons": HORIZONS, "min_n": MIN_N,
          "split": SPLIT_DATE, "universe": len(uni_short),
          "score_n": model_sum.get("n_today") if model_sum.get("universe_kind") == "market" else len(uni_short), "order": [o["sid"] for o in overview], "groups": groups,
          "pending": pending, "official_days": len(official()), "baseline": baseline,
          "model": model_sum, "importance": [{"k": k, "name": M.FEATS[k], "v": v} for k, v in importance], "live": live,
          "oos_importance": oos_imp, "live_m": live_m,
          "stats": stats, "candle_stats": cstats, "stats_w": stats_w, "baseline_w": baseline_w, "hw": HW, "hm": HM, "bt_short": bt_short, "errors": errors, "hold_rules": hold_rules, "portfolio": port, "overnight": ovn, "recovery": rec, "bt_long": bt_long, "overview": overview})
    old = os.path.join(OUT, "data.json")
    if os.path.exists(old):
        os.remove(old)
    print("written", os.path.getsize(os.path.join(OUT, "index.json")), "pending", len(pending))


def prediction_log(day, scores, closes, cal):
    """判斷紀錄：每天存下全部股票的分數；滿 20 個交易日後自動對答案（上線後的真實成績）"""
    d = os.path.join(RAW, "log")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{day}.json"), "w", encoding="utf-8") as f:
        json.dump({r.sid: int(r.score) for r in scores.itertuples()}, f, separators=(",", ":"))
    pos = {x: i for i, x in enumerate(cal)}
    rows = []
    for fn in sorted(os.listdir(d)):
        t = fn[:-5]
        if t not in pos or pos[t] + M.H >= len(cal):
            continue
        t2 = cal[pos[t] + M.H]
        with open(os.path.join(d, fn), encoding="utf-8") as fh:
            sc = json.load(fh)
        for sid, v in sc.items():
            c = closes.get(sid)
            if c is not None and t in c.index and t2 in c.index:
                rows.append((t, sid, v, float(c[t2] / c[t] - 1)))
    logs = len(os.listdir(d))
    if not rows:
        return {"days": 0, "logs": logs, "since": min(x[:-5] for x in os.listdir(d))}
    r = pd.DataFrame(rows, columns=["date", "sid", "score", "fwd"])
    r["ex"] = r["fwd"] - r.groupby("date")["fwd"].transform("mean")
    top, bot = r[r["score"] >= 80], r[r["score"] <= 20]
    return {"days": int(r["date"].nunique()), "logs": logs, "since": r["date"].min(),
            "top_fwd": float(top["fwd"].mean()) if len(top) else None, "bot_fwd": float(bot["fwd"].mean()) if len(bot) else None,
            "all_fwd": float(r["fwd"].mean()), "top_win": float((top["ex"] > 0).mean()) if len(top) else None,
            "ic": float(r.groupby("date").apply(lambda g: g["score"].corr(g["fwd"], method="spearman"), include_groups=False).mean())}


def kind_of(t):
    return "kd" if "KD" in t else ("div" if "背離" in t else "pat")


def fwd_light(c, i):
    r = {}
    for hzn in HORIZONS:
        r[hzn] = float(c[i + hzn] / c[i] - 1) if i + hzn < len(c) else None
    return r


def r2(s):
    return [round(float(x), 2) for x in s]


if __name__ == "__main__":
    main()

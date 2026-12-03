"""交易計畫：短線（5–20 天）與長期（分批持有）兩種模式，全部用歷史資料回測驗證"""
import datetime
import numpy as np

COST_LONG = 0.001425 * 2 + 0.003          # 買賣手續費（無折扣）+ 證交稅
COST_SHORT = COST_LONG + 0.0008            # 融券另收借券費（約 0.08%）
SPLIT = "2021-01-01"                       # 之前用來選參數（樣本內），之後用來驗證（樣本外）
MAX_STOP = 0.15                            # 停損距離上限 15%：再寬就失去停損的意義
GRID = [(k, r, t) for k in (2, 3, 4, 5) for r in (1.5, 2, 3, None) for t in (10, 20)]   # r=None：不設停利，抱到時間到或停損
FIRST_OOS = 2021                          # 從這年起，每年只用前幾年的資料重挑參數


# ---------------------------------------------------------------- 短線
def short_components(p, events):
    """每天的三個條件（都只用當天以前的資料）"""
    c = p["close"].values
    ma20, ma60 = p["ma20"].values, p["ma60"].values
    n = len(p)
    ma60_prev = np.r_[np.full(20, np.nan), ma60[:-20]]
    c_prev = np.r_[np.full(20, np.nan), c[:-20]]
    trend = np.where((c > ma60) & (ma60 > ma60_prev), 1, np.where((c < ma60) & (ma60 < ma60_prev), -1, 0))
    mom = np.where((c > ma20) & (c > c_prev), 1, np.where((c < ma20) & (c < c_prev), -1, 0))
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    last_sig = [None] * n
    for e in sorted(events, key=lambda x: x["i"]):
        for j in range(e["i"], min(n, e["i"] + 5)):      # 訊號有效 5 個交易日
            (bull if e["bull"] else bear)[j] = True
            last_sig[j] = e
    sig = np.where(bull & ~bear, 1, np.where(bear & ~bull, -1, 0))
    score = trend + mom + sig
    d = np.where(score >= 2, 1, np.where(score <= -2, -1, 0))
    d[:80] = 0
    return {"trend": trend, "mom": mom, "sig": sig, "score": score, "dir": d, "last_sig": last_sig}


def simulate(o, h, l, c, atr, i, direction, k, r, t):
    """進場＝第 i 天收盤；停損＝k×ATR（3%～15%）；停利＝r 倍停損距離；最多持有 t 天。同一天同時碰到停損與停利，保守算停損"""
    n = len(c)
    if i + t >= n:
        return None
    e = c[i]
    dist = min(max(k * atr[i], 0.03 * e), MAX_STOP * e)
    if direction > 0:
        stop, tgt = e - dist, (e + r * dist if r else np.inf)
    else:
        stop, tgt = e + dist, (e - r * dist if r else -np.inf)
    for j in range(i + 1, i + t + 1):
        if direction > 0:
            if o[j] <= stop: x, why = o[j], "stop"
            elif l[j] <= stop: x, why = stop, "stop"
            elif o[j] >= tgt: x, why = o[j], "target"
            elif h[j] >= tgt: x, why = tgt, "target"
            else: continue
        else:
            if o[j] >= stop: x, why = o[j], "stop"
            elif h[j] >= stop: x, why = stop, "stop"
            elif o[j] <= tgt: x, why = o[j], "target"
            elif l[j] <= tgt: x, why = tgt, "target"
            else: continue
        break
    else:
        x, why, j = c[i + t], "time", i + t
    ret = (x / e - 1 - COST_LONG) if direction > 0 else (1 - x / e - COST_SHORT)
    return ret, why, j - i


def _summ(rows):
    if not rows:
        return {"n": 0}
    r = np.array([x[0] for x in rows])
    why = [x[1] for x in rows]
    return {"n": len(r), "win": float((r > 0).mean()), "avg": float(r.mean()), "med": float(np.median(r)),
            "p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)), "worst": float(r.min()),
            "days": float(np.mean([x[2] for x in rows])),
            "stop": why.count("stop") / len(why), "target": why.count("target") / len(why), "time": why.count("time") / len(why)}


def backtest_short(universe):
    """universe: list of (dates, o,h,l,c,atr, comp, exclude)。訊號＝方向剛轉成偏多/偏空的那一天。
    參數每年重挑：第 Y 年用的停損／停利／持有天數，只用 Y 年以前的訊號挑（累積到前一年）；
    樣本外成績 = 2021 年起每一年用「當年事先挑好的參數」的結果接起來。另外算一組「2021 年挑一次就固定」做對照。"""
    entries = {1: [], -1: []}
    rand = []
    for dates, o, h, l, c, atr, comp, excl in universe:
        d = comp["dir"]
        for i in range(81, len(c)):
            if excl[i]:
                continue
            if d[i] != 0 and d[i] != d[i - 1]:
                entries[int(d[i])].append((dates[i], o, h, l, c, atr, i))
            if i % 3 == 0:
                rand.append((dates[i], o, h, l, c, atr, i))

    def table(ents, direction):
        ys, rows = [], []
        for e in ents:
            rs = [simulate(*e[1:6], e[6], direction, *p) for p in GRID]
            if any(x is None for x in rs):
                continue
            ys.append(int(e[0][:4]))
            rows.append(rs)
        return np.array(ys), rows

    def pick(ys, rows, mask):
        idx = np.flatnonzero(mask)
        if len(idx) < 30:
            return None
        avg = [np.mean([rows[i][j][0] for i in idx]) for j in range(len(GRID))]
        return int(np.argmax(avg)), avg

    out = {}
    for direction in (1, -1):
        ys, rows = table(entries[direction], direction)
        rys, rrows = table(rand, direction)
        if not len(ys):
            continue
        last = int(ys.max())
        fixed = pick(ys, rows, ys < FIRST_OOS)
        fj = fixed[0] if fixed else GRID.index((3, 2, 20))
        yearly, sig_out, rnd_out, fix_out, rnd_fix = [], [], [], [], []
        for Y in range(FIRST_OOS, last + 1):
            pk = pick(ys, rows, ys < Y)
            j = pk[0] if pk else fj
            sy = [rows[i][j] for i in np.flatnonzero(ys == Y)]
            ry = [rrows[i][j] for i in np.flatnonzero(rys == Y)]
            sig_out += sy
            rnd_out += ry
            fix_out += [rows[i][fj] for i in np.flatnonzero(ys == Y)]
            rnd_fix += [rrows[i][fj] for i in np.flatnonzero(rys == Y)]
            k, r, t = GRID[j]
            yearly.append({"y": Y, "k": k, "r": r, "t": t, "n": len(sy),
                           "avg": float(np.mean([x[0] for x in sy])) if sy else None,
                           "rand": float(np.mean([x[0] for x in ry])) if ry else None})
        cur = pick(ys, rows, np.ones(len(ys), bool))           # 明天起用的參數：用到今天為止的全部資料挑
        cj, cavg = cur if cur else (fj, None)
        k, r, t = GRID[cj]
        sig_in = [rows[i][fj] for i in np.flatnonzero(ys < FIRST_OOS)]
        rnd_in = [rrows[i][fj] for i in np.flatnonzero(rys < FIRST_OOS)]
        so, ro = _summ(sig_out), _summ(rnd_out)
        edge = so.get("avg", 0) - ro.get("avg", 0)
        good = so.get("n", 0) >= 30 and so.get("avg", -1) > 0 and edge > 0.003 and _summ(sig_in).get("avg", -1) > _summ(rnd_in).get("avg", 0)
        fo, rf = _summ(fix_out), _summ(rnd_fix)
        out["long" if direction > 0 else "short"] = {
            "k": k, "r": r, "t": t, "in": _summ(sig_in), "out": so, "rand_in": _summ(rnd_in), "rand_out": ro,
            "edge": float(edge), "good": bool(good), "yearly": yearly,
            "fixed": {"k": GRID[fj][0], "r": GRID[fj][1], "t": GRID[fj][2], "out": fo, "rand_out": rf},
            "grid": [{"k": a, "r": b, "t": c_, "avg_all": float(v)} for (a, b, c_), v in zip(GRID, cavg or [])]}
    return out


def add_trading_days(date_str, n):
    d = datetime.date.fromisoformat(date_str)
    k = 0
    while k < n:
        d += datetime.timedelta(days=1)
        if d.weekday() < 5:
            k += 1
    return d.isoformat()


def short_plan(p, comp, bt, mscore=None):
    """mscore：綜合分數（0–100）。有分數時，方向改用分數決定：80 以上偏多、20 以下偏空，其他觀望"""
    i = len(p) - 1
    c = float(p["close"].iloc[i])
    atr = float(p["atr"].iloc[i])
    ma20, ma60 = float(p["ma20"].iloc[i]), float(p["ma60"].iloc[i])
    d = int(comp["dir"][i]) if mscore is None else (1 if mscore >= 80 else -1 if mscore <= 20 else 0)
    s = comp["last_sig"][i]
    comps = [
        {"name": "趨勢（季線 60 日均線）", "v": int(comp["trend"][i]),
         "txt": f"收盤 {c:.2f} {'在' if c > ma60 else '低於'}季線 {ma60:.2f}，季線{'上彎' if comp['trend'][i] > 0 else ('下彎' if comp['trend'][i] < 0 else '方向不明')}"},
        {"name": "動能（月線 20 日均線、近 20 日漲跌）", "v": int(comp["mom"][i]),
         "txt": f"收盤{'在' if c > ma20 else '低於'}月線 {ma20:.2f}，近 20 日{'上漲' if c > p['close'].iloc[i - 20] else '下跌'} {abs(c / p['close'].iloc[i - 20] - 1) * 100:.1f}%"},
        {"name": "近 5 日訊號", "v": int(comp["sig"][i]),
         "txt": (f"{s['type']}（{p['date'].iloc[s['i']]}）" if s is not None and comp["sig"][i] != 0 else "沒有新的型態、背離或 KD 交叉")},
    ]
    plan = {"dir": d, "score": int(comp["score"][i]), "comps": comps, "price": c, "atr": atr, "date": p["date"].iloc[i], "mscore": mscore}
    if d != 0:
        b = bt["long" if d > 0 else "short"]
        dist = min(max(b["k"] * atr, 0.03 * c), MAX_STOP * c)
        plan.update({"k": b["k"], "r": b["r"], "t": b["t"],
                     "stop": round(c - dist if d > 0 else c + dist, 2),
                     "target": (round(c + b["r"] * dist if d > 0 else c - b["r"] * dist, 2) if b["r"] else None),
                     "stop_pct": dist / c, "exit_by": add_trading_days(plan["date"], b["t"])})
    # 觀望時：差哪些條件
    need = []
    for want, label in ((1, "偏多"), (-1, "偏空")):
        miss = [x["name"].split("（")[0] for x in comps if x["v"] != want]
        need.append({"to": label, "missing": miss, "have": 3 - len(miss)})
    plan["need"] = need
    plan["ma20"], plan["ma60"] = ma20, ma60
    return plan


# ---------------------------------------------------------------- 長期
def rolling_pct(x, win=1250, minp=500):
    """每天的值在過去 win 天裡的百分位（只用過去資料）"""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(minp, n):
        w = x[max(0, i - win):i + 1]
        w = w[~np.isnan(w)]
        if len(w) >= minp:
            out[i] = (w < x[i]).mean()
    return out


def long_components(p, val_series=None, etf=False):
    c = p["close"].values
    n = len(c)
    ma200 = p["close"].rolling(200).mean().values
    ma200_prev = np.r_[np.full(60, np.nan), ma200[:-60]]
    trend = np.where((c > ma200) & (ma200 > ma200_prev), 1, np.where((c < ma200) & (ma200 < ma200_prev), -1, 0))
    hi250 = p["high"].rolling(250, min_periods=60).max().values
    dd = c / hi250 - 1
    if etf or val_series is None:
        vs = np.where(dd <= -0.10, 1, np.where(dd >= -0.02, -1, 0))   # ETF：用回檔幅度代替估值
        pct = None
    else:
        pct = rolling_pct(val_series)
        vs = np.where(pct <= 0.30, 1, np.where(pct >= 0.80, -1, 0))
        vs = np.where(np.isnan(pct), 0, vs)
    score = trend + vs
    status = np.where(score >= 1, 1, np.where(score <= -1, -1, 0))
    status[:250] = 0
    return {"trend": trend, "val": vs, "pct": pct, "dd": dd, "ma200": ma200, "status": status}


def fwd_dist(c, idx, h):
    r = np.array([c[i + h] / c[i] - 1 for i in idx if i + h < len(c)])
    if len(r) == 0:
        return {"n": 0}
    return {"n": len(r), "loss": float((r < 0).mean()), "p10": float(np.percentile(r, 10)), "med": float(np.median(r)),
            "p90": float(np.percentile(r, 90)), "min": float(r.min()), "max": float(r.max())}


def long_plan(p, comp, val, etf):
    i = len(p) - 1
    c = float(p["close"].iloc[i])
    cv = p["close"].values
    st = int(comp["status"][i])
    atrp = float(p["atr"].iloc[i] / c)
    hi = 0.08 if etf else 0.12               # 加碼間距：ETF 最多 8%，個股最多 12%
    step = float(min(hi, max(0.04 if etf else 0.05, round(3 * atrp * 100) / 100)))
    ma200 = float(comp["ma200"][i])
    if np.isnan(ma200):
        comps = [{"name": "長期趨勢（200 日均線）", "v": 0, "txt": "上市未滿 200 個交易日，還沒有長期均線"}]
        ma200 = None
    else:
        comps = [{"name": "長期趨勢（200 日均線）", "v": int(comp["trend"][i]),
                  "txt": f"收盤 {c:.2f} {'在' if c > ma200 else '低於'} 200 日均線 {ma200:.2f}，均線{'上彎' if comp['trend'][i] > 0 else ('下彎' if comp['trend'][i] < 0 else '持平')}"}]
    if etf or comp["pct"] is None:
        comps.append({"name": "離一年高點", "v": int(comp["val"][i]),
                      "txt": f"比近一年最高點{'低' if comp['dd'][i] < 0 else '高'} {abs(comp['dd'][i]) * 100:.1f}%（回檔超過 10% 視為加碼機會，離高點 2% 以內視為偏貴）"})
    else:
        comps.append({"name": f"估值（{val['key']}）", "v": int(comp["val"][i]),
                      "txt": f"目前在近 5 年第 {comp['pct'][i] * 100:.0f} 百分位（30 以下算便宜、80 以上算貴）"})
    hold = {str(y): fwd_dist(cv, range(0, len(cv)), d) for y, d in ((1, 250), (3, 750), (5, 1250))}
    same = [j for j in range(250, len(cv)) if comp["status"][j] == st]
    cond = fwd_dist(cv, same, 250)
    plan = {"status": st, "comps": comps, "price": c, "step": step, "batches": 4,
            "levels": [round(c * (1 - step * k), 2) for k in range(4)],
            "hold": hold, "cond": cond, "ma200": ma200}
    if val and not etf:
        plan["trim_price"] = round(val["base"] * val["band"]["mult"][4], 2)
        plan["trim_key"] = val["key"]
    return plan


def backtest_long(items):
    """items: list of (close array, status array)。各狀態之後 1 年的報酬，和全部日子比較"""
    res = {}
    for st in (1, 0, -1):
        r = []
        for c, s in items:
            r += [c[i + 250] / c[i] - 1 for i in range(250, len(c) - 250) if s[i] == st]
        r = np.array(r)
        res[str(st)] = {"n": len(r), "loss": float((r < 0).mean()) if len(r) else None, "med": float(np.median(r)) if len(r) else None,
                        "p10": float(np.percentile(r, 10)) if len(r) else None}
    allr = np.array([c[i + 250] / c[i] - 1 for c, s in items for i in range(250, len(c) - 250)])
    res["all"] = {"n": len(allr), "loss": float((allr < 0).mean()), "med": float(np.median(allr)), "p10": float(np.percentile(allr, 10))}
    return res

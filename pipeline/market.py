"""全市場：每天補官方全市場資料（hist 分支）、建 29 項特徵、全市場 walk-forward、最終模型替全部股票打分數。

研究依據：P0-2b（全市場股票池、官方含息標籤）、P0-2c（29 項特徵在全市場 IC 0.127，10/10 年優於只用價格）。
股票池規則（跟驗證相同）：普通股；前 20 個交易日平均成交金額 ≥ 1,000 萬（只用到前一天）；至少 120 個交易日的歷史。

  update_hist()  在 fetch.py 裡呼叫：把最近缺的日子補進 hist 分支（官方每天各市場 3 張表＋月營收），推回 GitHub
  run()          在 engine 裡呼叫：回傳全市場分數、walk-forward 樣本外預測、統計；同一次執行（同一台機器）會快取
"""
import datetime
import gzip
import json
import os
import pickle
import subprocess
import sys
import time
import urllib.request
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model as M  # noqa: E402
import tcal  # noqa: E402

H = M.H
LOOK = 120
LIQ = 1e7
MIN_DAYS = 120
HIST = os.environ.get("TW_HIST", os.path.join(ROOT, "hist"))
CACHE = "/tmp/tw_market_{}.pkl"
COVER = {"tw": "2014-01-02", "tp": "2014-12-01"}   # 法人資料從哪天開始有（櫃買 API 沒有更早的）
G = {}


def log(*a):
    print("[market]", *a, flush=True)


# ---------------------------------------------------------------- hist 分支
def _git(*args, cwd=ROOT, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def ensure_hist():
    """hist 分支放在 ROOT/hist（git worktree），之後可以直接在裡面 commit、push"""
    if os.path.isdir(os.path.join(HIST, "tw")):
        return True
    try:
        _git("fetch", "--depth=1", "origin", "hist")
        _git("worktree", "add", "-f", "--detach", HIST, "FETCH_HEAD")
        return os.path.isdir(os.path.join(HIST, "tw"))
    except subprocess.CalledProcessError as e:
        log("hist checkout failed", e.stderr[-300:])
        return False


def _rev_live(ind=None):
    """證交所／櫃買中心 OpenAPI 每月營業收入彙總表（只有最新公布的月份；單位千元 → 元，跟 FinMind 一致）。
    ind（dict）有給的話，順便記下每檔的產業別"""
    out = {}
    for url in ("https://openapi.twse.com.tw/v1/opendata/t187ap05_L", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                rows = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            log("revenue api failed", url, e)
            continue
        for x in rows:
            ym = str(x.get("資料年月", ""))
            try:
                y, m, v = int(ym[:-2]) + 1911, int(ym[-2:]), float(x["營業收入-當月營收"]) * 1000
            except (ValueError, KeyError):
                continue
            sid = str(x.get("公司代號", "")).strip()
            out[sid] = [y, m, v]
            if ind is not None and x.get("產業別"):
                ind[sid] = str(x["產業別"]).strip()
    return out


def update_hist(days_back=40):
    """補最近缺的日子（行情、法人、本益比；只抓還沒有的），月營收加最新公布的月份，然後推回 hist 分支"""
    if not ensure_hist():
        return False
    import history as HI
    HI.HIST = HIST
    start = datetime.date.today() - datetime.timedelta(days=days_back)
    t0 = time.time()
    for ds in ("tw", "tp", "tw_inst", "tp_inst", "tw_pe", "tp_pe"):
        try:
            HI.run(ds, start, 15)
        except Exception as e:
            log("update failed", ds, e)
    try:
        for k, v in HI.gaps().items():           # 整個市場缺一天：不能默默當成「沒有買賣」，要看得到
            print(f"::warning::hist {k} 有開市但沒有資料：{'、'.join(v)}（下次執行會再補）", flush=True)
    except Exception as e:
        log("gap check failed", e)
    # 月營收：live 檔存 {代號: [[年, 月, 營收], ...]}，讀的時候跟 rev0～rev2（2014 起的回補）合併
    try:
        ind = {}
        live = _rev_live(ind)
        if ind:
            info = HI.load("info", "all")
            info.setdefault("ind", {}).update(ind)
            HI.save("info", "all", info)
        obj = HI.load("rev_live", "all")
        data = obj.setdefault("rev", {})
        n = 0
        for sid, row in live.items():
            if row not in data.get(sid, []):
                data.setdefault(sid, []).append(row)
                n += 1
        HI.save("rev_live", "all", obj)
        log("revenue live rows", len(live), "new", n)
    except Exception as e:
        log("revenue live failed", e)
    try:
        _git("add", "-A", cwd=HIST)
        if _git("diff", "--cached", "--quiet", cwd=HIST, check=False).returncode:
            _git("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                 "commit", "-q", "-m", f"hist {datetime.date.today()}", cwd=HIST)
            _git("push", "-q", "origin", "HEAD:refs/heads/hist", cwd=HIST)
            log("hist pushed")
    except subprocess.CalledProcessError as e:
        log("hist push failed", e.stderr[-300:])
    log(f"update_hist {time.time()-t0:.0f}s")
    return True


# ---------------------------------------------------------------- 讀資料
def _days(name):
    import glob
    for f in sorted(glob.glob(os.path.join(HIST, name, "*.json.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            yield from json.load(fh)["days"].items()


def load_all():
    import officialdata as O
    df, names, ev = O.load_hist(HIST)
    df = O.official_returns(df, ev)
    df = df[df["sid"].str.match(r"^[1-9]\d{3}$")][["sid", "date", "o", "h", "l", "c", "vol", "val", "R", "mkt", "ref_unknown"]]   # 普通股
    # 法人、本益比：每檔存成（日期陣列, float32 陣列），比 dict 省很多記憶體（多個子程序共用時也不會被複製）
    def compact(name, order):
        tmp = {}
        for mk in ("tw", "tp"):
            for d, rows in _days(f"{mk}_{name}"):
                for s, v in rows.items():
                    tmp.setdefault(s, []).append((d, [np.nan if v[i] is None else v[i] for i in order]))
        out = {}
        for s, lst in tmp.items():
            lst.sort()
            out[s] = (np.array([x[0] for x in lst]), np.array([x[1] for x in lst], dtype="float32"))
        return out
    inst = compact("inst", (0, 1, 2))
    per = compact("pe", (0, 2, 1))                                       # 存的是 [本益比, 殖利率, 淨值比] → [本益比, 淨值比, 殖利率]
    rev = {}
    for k in ("rev0", "rev1", "rev2", "rev_live"):
        p = os.path.join(HIST, k, "all.json.gz")
        if os.path.exists(p):
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for s, v in json.load(fh).get("rev", {}).items():
                    for y, m, r in v:
                        rev.setdefault(s, {})[(int(y), int(m))] = r
    rev = {s: [{"revenue_year": y, "revenue_month": m, "revenue": v[(y, m)]} for y, m in sorted(v)] for s, v in rev.items()}
    last_inst = max(d for d, _ in _days("tw_inst"))
    return df, dict(names), inst, per, rev, last_inst


def _industry():
    try:
        with gzip.open(os.path.join(HIST, "info", "all.json.gz"), "rt", encoding="utf-8") as fh:
            return json.load(fh).get("ind", {})
    except OSError:
        return {}


# ---------------------------------------------------------------- 每檔特徵（跟網站、P0-2c 同一套）
def _one(sid):
    import engine as E
    import plan as PL
    g = G["by"][sid]
    cal, pos, mk, unk = G["cal"], G["pos"], G["mk"], G["unk"].get(sid, [])
    listed_last = g["date"].max()
    val = g["val"].fillna(0).values
    liq_by_date = dict(zip(g["date"], pd.Series(val).rolling(20, min_periods=20).mean().shift(1).values))
    t = g[g["c"].notna()]
    if len(t) < 60:
        return None
    tr = np.cumprod(1 + t["R"].fillna(0).values)                       # 含息報酬指數
    adj = tr / t["c"].values
    p = pd.DataFrame({"date": t["date"].values, "open": t["o"].values * adj, "high": t["h"].values * adj,
                      "low": t["l"].values * adj, "close": tr, "volume": t["vol"].fillna(0).values})
    p["open"] = p["open"].fillna(p["close"])
    p["high"] = p[["high", "close", "open"]].max(axis=1)
    p["low"] = p[["low", "close", "open"]].min(axis=1)
    p = p[p["volume"] > 0].reset_index(drop=True)
    if len(p) < 60:
        return None
    p["exclude"] = False
    p = E.indicators(p)
    piv = E.zigzag(p)
    events = []
    for fn in (lambda: E.find_double(p, piv, True), lambda: E.find_double(p, piv, False),
               lambda: E.find_hs(p, piv, True), lambda: E.find_hs(p, piv, False)):
        events += fn()[0]
    events += E.find_divergence(p, piv) + E.find_kd(p)
    events = [e for e in events if e["i"] >= 60]
    sig = PL.short_components(p, events)["sig"]
    def as_dict(x):
        return {} if x is None else {d: [float(a) for a in v] for d, v in zip(x[0], x[1].tolist())}
    ins = as_dict(G["inst"].get(sid))
    dates = p["date"].values
    lo_d = next((d for d in dates if d >= COVER[G["first_mkt"].get(sid, "tw")]), None)
    if lo_d is not None:
        ins.setdefault(lo_d, [0, 0, 0])
        hi = [d for d in dates if d <= G["last_inst"]]
        if hi:
            ins.setdefault(hi[-1], [0, 0, 0])
    f = M.features(p, mk, as_dict(G["per"].get(sid)), ins, G["rev"].get(sid, []), sig)
    f["sid"] = sid
    # 標籤：市場日曆第 20 個交易日的含息報酬（下市：最後一次成交出場，之後當現金）
    trs = pd.Series(p["close"].values, index=p["date"].values)
    tr_all = trs.reindex(cal[pos[p["date"].iloc[0]]:]).ffill()
    di = np.array([pos[d] for d in f["date"]])
    ei = di + H
    valid = ei < len(cal)
    end = np.where(valid, np.array(cal)[np.minimum(ei, len(cal) - 1)], None)
    f["fwd"] = [tr_all.get(e) / trs.iloc[k] - 1 if valid[k] else np.nan for k, e in enumerate(end)]
    f["lend"] = end
    f["kind"] = ["delisted" if v and e > listed_last else "" for v, e in zip(valid, end)]
    ex = np.zeros(len(f), dtype=bool)
    for u in unk:                                                      # 官方沒給參考價的日子：標籤或特徵回看區間碰到就排除
        ui = pos[u]
        ex |= (di - LOOK < ui) & (ui <= np.where(valid, ei, len(cal) - 1))
    f["excl"] = ex
    # 持股健檢（P2）：60 個交易日後的含息報酬（同樣的下市處理）、同期 0050、離一年最高收盤多遠
    ei60 = di + 60
    v60 = ei60 < len(cal)
    end60 = np.where(v60, np.array(cal)[np.minimum(ei60, len(cal) - 1)], None)
    bench = G["bench"]
    f["fwd60"] = np.array([tr_all.get(e) / trs.iloc[k] - 1 if v60[k] else np.nan for k, e in enumerate(end60)], dtype="float32")
    f["b60"] = np.array([bench[e] / bench[d] - 1 if v60[k] and e in bench and d in bench else np.nan
                         for k, (d, e) in enumerate(zip(f["date"], end60))], dtype="float32")
    ex60 = np.zeros(len(f), dtype=bool)
    for u in unk:
        ui = pos[u]
        ex60 |= (di - LOOK < ui) & (ui <= np.where(v60, ei60, len(cal) - 1))
    f.loc[ex60, ["fwd60", "b60"]] = np.nan
    # 噴出模型（P6）的標籤：跟 research/p6_surge.py 同一套。只留完整 20 天（或中途下市）的，最近還沒滿 20 天的當作沒有答案
    mg, tp = _surge_labels(t["o"].values * adj, t["h"].values * adj, tr)
    for k, v in (("maxg", mg), ("tp20", tp)):
        s_ = pd.Series(v, index=t["date"].values).reindex(f["date"]).values
        f[k] = np.where(valid, s_, np.nan).astype("float32")
    f["dd"] = (trs / trs.rolling(252, min_periods=120).max() - 1).values.astype("float32")
    f["liq"] = [liq_by_date.get(d, np.nan) for d in f["date"]]
    f["ndays"] = np.arange(len(f)) + 1
    f["close"] = t.set_index("date")["c"].reindex(f["date"]).values     # 實際收盤（顯示用）
    f["listed_last"] = listed_last
    f[M.FCOLS] = f[M.FCOLS].astype("float32")
    lite = _lite(sid, t, tr, p, piv, cal, pos) if listed_last == cal[-1] else None
    # 回本試算的起點：每 5 個交易日取一次（上市滿一年後），看之後 3 年。用市場日曆，下市後當現金（價格不再變），不會丟掉下市的股票
    rec = None
    j0 = pos[p["date"].iloc[0]]
    samp = [(k, pos[d] - j0) for k, d in enumerate(p["date"].values) if k >= 250 and k % 5 == 0]
    samp = [(k, j) for k, j in samp if j + 750 < len(tr_all) and not ex[k]]
    if samp:
        first, low = M._passage(tr_all.values, [j for _, j in samp])
        if first is not None:
            rec = ([p["date"].iloc[k] for k, _ in samp], first.astype("float32"), low.astype("float32"))
    return f[["date", "sid", "fwd", "lend", "excl", "kind", "liq", "ndays", "close", "listed_last",
              "fwd60", "b60", "dd", "maxg", "tp20"] + M.FCOLS], lite, rec


def _surge_labels(o, h, c, tp_=M.SURGE_TP):
    """每一天 i：隔天（i+1）開盤買，之後最多 20 個交易日（自己的交易日，下市就到最後一天）。
    maxg＝這段期間最高價 / 買價 − 1；tp20＝盤中碰到 +20% 就賣（開盤就跳過 +20% 用開盤價），沒碰到就最後一天收盤賣。
    價格都是含息還原；開盤、最高價缺的用收盤。最後一天沒有隔天，是 NaN"""
    from numpy.lib.stride_tricks import sliding_window_view
    o = np.where(np.isfinite(o) & (o > 0), o, c)
    h = np.where(np.isfinite(h) & (h > 0), h, c)
    n = len(c)
    mg, tp = np.full(n, np.nan), np.full(n, np.nan)
    if n < 2:
        return mg, tp
    pad = lambda x: sliding_window_view(np.concatenate([x[1:], np.full(H, np.nan)]), H)[:n - 1]   # 第 i 列＝x[i+1 : i+1+H]
    wh, wo = pad(h), pad(o)
    e = o[1:]
    mg[:-1] = np.nanmax(wh, axis=1) / e - 1
    thr = e * (1 + tp_)
    hit = wh >= thr[:, None]
    anyh = hit.any(axis=1)
    k = hit.argmax(axis=1)
    ok = wo[np.arange(n - 1), k]
    r_hit = np.where(ok >= thr, ok / e - 1, tp_)
    last_c = c[np.minimum(np.arange(n - 1) + H, n - 1)]
    tp[:-1] = np.where(anyh, r_hit, last_c / e - 1)
    return mg, tp


LITE_DAYS = 460          # 簡易頁走勢：近一年（250 天）＋算年線需要的前 200 天


def _nz(x, nd=2):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _lite(sid, t, tr, p, piv, cal, pos):
    """簡易個股頁要的資料（自選股以外）。價格用含息還原、再換算成今天的實際價位，均線和年線才不會被除權息切斷"""
    k = float(t["c"].iloc[-1]) / float(tr[-1])
    ser = pd.Series(tr * k, index=t["date"].values)
    c0 = max(0, len(cal) - LITE_DAYS)
    c = ser.reindex(cal[c0:]).ffill()
    c = c[c.notna()]
    px = float(t["c"].iloc[-1])
    atr = float(p["atr"].iloc[-1]) * k if "atr" in p and np.isfinite(p["atr"].iloc[-1]) else None
    lows = [x["p"] * k for x in piv if x["t"] == "L" and x["p"] * k < px]
    support = max(lows[-1] if lows else 0, px - 3 * atr if atr else 0, px * 0.85)
    vol20 = float(t["vol"].tail(20).sum())
    out = {"px": _nz(px), "chg": _nz(t["R"].iloc[-1], 4), "c": [round(float(v), 2) for v in c.values],
           "atr": _nz(atr), "support": _nz(support), "liq": _nz(float(t["val"].tail(20).mean()), 0)}
    x = G["per"].get(sid)
    if x is not None and len(x[0]):
        pe, pb, dy = (float(v) for v in x[1][-1])
        out.update(pe=_nz(pe, 1) if pe and pe > 0 else None, pb=_nz(pb), dy=_nz(dy), per_d=str(x[0][-1]))
    x = G["inst"].get(sid)
    if x is not None and len(x[0]):
        d = x[0][-20:]
        net = np.nansum(x[1][-20:], axis=0)
        out.update(inst=[_nz(v / 1000, 0) for v in net], inst_d=[str(d[0]), str(d[-1])],
                   inst_pct=_nz(float(net.sum()) / vol20, 4) if vol20 > 0 else None)
    r = G["rev"].get(sid) or []
    if r:
        last = r[-1]
        prev = next((q for q in r if q["revenue_year"] == last["revenue_year"] - 1 and q["revenue_month"] == last["revenue_month"]), None)
        out["rev"] = {"ym": f"{last['revenue_year']}-{last['revenue_month']:02d}",
                      "yoy": _nz(last["revenue"] / prev["revenue"] - 1, 4) if prev and prev["revenue"] else None}
    return out


def build(procs=None, bench=None):
    import engine as E
    t0 = time.time()
    dev = os.environ.get("TW_MARKET_DEVCACHE")                         # 開發用：把讀好的資料存起來，重跑比較快
    if dev and os.path.exists(dev):
        with open(dev, "rb") as fh:
            df, names, inst, per, rev, last_inst = pickle.load(fh)
    else:
        df, names, inst, per, rev, last_inst = load_all()
        if dev:
            with open(dev, "wb") as fh:
                pickle.dump((df, names, inst, per, rev, last_inst), fh, protocol=4)
    log(f"loaded {len(df)} rows {df['sid'].nunique()} stocks in {time.time()-t0:.0f}s")
    cal = sorted(df["date"].unique())
    mkp = pd.DataFrame(E.load("price_TAIEX.json"))
    G.update(by={s: g for s, g in df[["sid", "date", "o", "h", "l", "c", "vol", "val", "R", "mkt"]].groupby("sid")},
             cal=cal, pos={d: i for i, d in enumerate(cal)}, mk=pd.DataFrame({"date": mkp["date"], "mc": mkp["close"]}),
             unk=df[df["ref_unknown"]].groupby("sid")["date"].apply(list).to_dict(),
             inst=inst, per=per, rev=rev, last_inst=last_inst,
             first_mkt=df.sort_values("date").groupby("sid")["mkt"].first().to_dict(),
             bench=bench or {})
    sids = sorted(G["by"])
    if os.environ.get("TW_MARKET_LIMIT"):                                # 測試用：只算前 N 檔
        sids = sids[:int(os.environ["TW_MARKET_LIMIT"])]
    del df
    with Pool(procs or int(os.environ.get("TW_MARKET_PROCS", 2))) as pool:
        parts, lites, recs = [], {}, {}
        for res in pool.imap_unordered(_one, sids, chunksize=16):
            if res is None:
                continue
            parts.append(res[0])
            sid_ = res[0]["sid"].iloc[0]
            if res[1]:
                lites[sid_] = res[1]
            if res[2] is not None:
                recs[sid_] = res[2]
    mkt_of = {s: g["mkt"].iloc[-1] for s, g in G["by"].items()}
    G.clear()
    fdf = pd.concat(parts, ignore_index=True)
    del parts
    fdf[M.FCOLS] = fdf[M.FCOLS].astype("float32")
    log(f"features {len(fdf)} rows in {time.time()-t0:.0f}s")
    names = dict(names, _lite=lites, _ind=_industry(), _rec=recs)
    return fdf, names, mkt_of, cal


def universe(fdf):
    return fdf[(fdf["liq"] >= LIQ) & fdf["r120"].notna()]


def live_market(u, cal):
    """全市場分數的上線紀錄：raw/log_m/{日期}.json 是當天收盤後真的給出的分數；20 個交易日後用同一份官方資料對答案"""
    d = os.path.join(ROOT, "raw", "log_m")
    days = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
    if not days:
        return None
    fw = u[u["date"].isin(days)][["date", "sid", "fwd"]].dropna()
    out = []
    for day in days:
        sc = json.load(open(os.path.join(d, day + ".json")))
        t = fw[fw["date"] == day]
        t = t[t["sid"].isin(sc.keys())]
        if len(t) < 100:
            continue
        s_ = t["sid"].map(sc).astype(float)
        out.append({"day": day, "n": int(len(t)), "top": float(t.loc[s_ >= 80, "fwd"].mean()), "bot": float(t.loc[s_ <= 20, "fwd"].mean()),
                    "all": float(t["fwd"].mean()), "ic": float(s_.rank().corr(t["fwd"].rank()))})
    pos = {x: i for i, x in enumerate(cal)}
    first = days[0]
    due = tcal.add(first, 20, cal)   # 還沒到的日子照證交所公布的休市日估
    res = {"since": first, "logged": len(days), "checked": len(out), "due_hint": due, "days": out[-250:]}
    if out:
        res.update(top=float(np.mean([x["top"] for x in out])), bot=float(np.mean([x["bot"] for x in out])),
                   all=float(np.mean([x["all"] for x in out])), ic=float(np.mean([x["ic"] for x in out])),
                   win_days=int(sum(x["top"] > x["all"] for x in out)))
    res["alarm"] = live_alarm(out)
    return res


def live_alarm(out):
    """PROTOCOL 第 5 節（2026-12-16 訂）：最近 40 個已對答案的天，高分組超額和上線 IC"""
    n = len(out)
    if n < 20:
        return {"state": "collecting", "n": n}
    w = out[-40:]
    ex = float(np.mean([x["top"] - x["all"] for x in w if np.isfinite(x["top"])]))
    ic = float(np.mean([x["ic"] for x in w]))
    if n >= 40 and ex <= 0 and ic <= 0:
        st = "pause"
    elif ex <= 0 or ic <= 0:
        st = "caution"
    else:
        st = "ok"
    return {"state": st, "n": n, "window": len(w), "excess": ex, "ic": ic}


def live_surge(u, cal):
    """噴出模型（P6）的上線紀錄：raw/log_s/{日期}.json＝{代號: [當天百分位, 前 20 日平均成交金額（萬）]}。
    滿 20 個交易日後對答案（PROTOCOL 第 6 節）：網站預設清單（成交 5,000 萬以上的前 10 檔）vs 全部有排名的股票"""
    d = os.path.join(ROOT, "raw", "log_s")
    days = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
    if not days:
        return None
    lab = u[u["date"].isin(days)][["date", "sid", "maxg", "tp20"]].dropna()
    out = []
    for day in days:
        lg = json.load(open(os.path.join(d, day + ".json")))
        t = lab[(lab["date"] == day) & lab["sid"].isin(lg.keys())].copy()
        if len(t) < 100:
            continue
        t["pct"] = t["sid"].map(lambda s_: lg[s_][0])
        t["liq"] = t["sid"].map(lambda s_: lg[s_][1] or 0)
        top = t[t["liq"] * 1e4 >= M.SURGE_LIQ].nlargest(10, "pct")
        if len(top) < 10:
            continue
        out.append({"day": day, "n": int(len(t)), "hit_top": float((top["maxg"] >= M.SURGE_TP).mean()),
                    "hit_all": float((t["maxg"] >= M.SURGE_TP).mean()), "tp_top": float(top["tp20"].mean()),
                    "tp_all": float(t["tp20"].mean()), "sids": top["sid"].tolist()})
    pos = {x: i for i, x in enumerate(cal)}
    first = days[0]
    due = tcal.add(first, 20, cal)
    res = {"since": first, "logged": len(days), "checked": len(out), "due_hint": due, "days": out[-250:]}
    if out:
        res.update(hit_top=float(np.mean([x["hit_top"] for x in out])), hit_all=float(np.mean([x["hit_all"] for x in out])),
                   tp_top=float(np.mean([x["tp_top"] for x in out])), tp_all=float(np.mean([x["tp_all"] for x in out])))
    res["alarm"] = surge_alarm(out)
    return res


def live_interim(lites, cal, kind):
    """還沒滿 20 天的名單，到今天為止的暫時成績（只給人看，不是正式對答案，也不影響警報）：
    從名單當天收盤算到最新收盤、含息、沒扣成本；每一天的名單先平均，再把每一天平均"""
    d = os.path.join(ROOT, "raw", "log_m" if kind == "score" else "log_s")
    pos, out = {x: i for i, x in enumerate(cal)}, []
    for day in sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []:
        k = len(cal) - 1 - pos[day] if day in pos else 0
        if not 1 <= k < H:
            continue
        lg = json.load(open(os.path.join(d, day + ".json")))
        r = {s: lites[s]["c"][-1] / lites[s]["c"][-1 - k] - 1 for s in lg if s in lites and len(lites[s]["c"]) > k and lites[s]["c"][-1 - k] > 0}
        if kind == "score":
            top = [s for s in r if lg[s] is not None and lg[s] >= 80]
        else:
            top = sorted((s for s in r if (lg[s][1] or 0) * 1e4 >= M.SURGE_LIQ), key=lambda s: -lg[s][0])[:10]
        if top and len(r) >= 100:
            out.append((np.mean([r[s] for s in top]), np.mean(list(r.values()))))
    return {"days": len(out), "top": float(np.mean([x[0] for x in out])), "all": float(np.mean([x[1] for x in out])), "to": str(cal[-1])} if out else None


def surge_corr(lites, top, n=60):
    """噴出前 10 檔近 n 天每日漲跌的平均兩兩相關，跟同一天「成交夠大的股票隨機挑 10 檔」比（只描述事實，不是預測）"""
    sids = [t["sid"] for t in top if t["liq"] is not None and t["liq"] * 1e4 >= M.SURGE_LIQ][:10]
    pool = [s for s, L in lites.items() if (L.get("liq") or 0) >= M.SURGE_LIQ and len(L["c"]) > n]
    sids = [s for s in sids if s in pool]
    if len(sids) < 8 or len(pool) < 50:
        return None
    c = np.array([lites[s]["c"][-n - 1:] for s in pool], dtype=float)
    r = c[:, 1:] / c[:, :-1] - 1
    ok = r.std(axis=1) > 0
    pool, r = [s for s, o in zip(pool, ok) if o], r[ok]
    q, ix = np.corrcoef(r), {s: i for i, s in enumerate(pool)}
    avg = lambda g: float((q[np.ix_(g, g)].sum() - len(g)) / (len(g) * (len(g) - 1)))
    rng = np.random.default_rng(0)
    return {"top": round(avg([ix[s] for s in sids if s in ix]), 2), "n": n,
            "rand": round(float(np.mean([avg(rng.choice(len(pool), 10, replace=False)) for _ in range(300)])), 2)}


def surge_alarm(out):
    """PROTOCOL 第 6 節（2026-12-16 訂）：最近 40 個已對答案的天，命中率倍數和停利報酬差"""
    n = len(out)
    if n < 20:
        return {"state": "collecting", "n": n}
    w = out[-40:]
    ha = float(np.mean([x["hit_all"] for x in w]))
    ratio = float(np.mean([x["hit_top"] for x in w])) / ha if ha > 0 else float("nan")
    diff = float(np.mean([x["tp_top"] - x["tp_all"] for x in w]))
    if n >= 40 and not (ratio >= 1.3) and diff <= 0:
        st = "pause"
    elif not (ratio >= 2):
        st = "caution"
    else:
        st = "ok"
    return {"state": st, "n": n, "window": len(w), "ratio": ratio, "diff": diff}


def surge_today(u, rows, day):
    """今天的噴出清單（給網站）和要記錄的排名（raw/log_s）。失敗回傳 None，不影響其他結果"""
    try:
        sday, ss = M.surge_scores(u)
    except Exception:
        import traceback
        traceback.print_exc()
        return None
    if sday != day:
        log("surge: latest day", sday, "!= scores day", day)
        return None
    info = {r["sid"]: r for r in rows}
    ss = ss.sort_values("pred", ascending=False).reset_index(drop=True)
    top = []
    for i, r in enumerate(ss.itertuples()):
        x = info.get(r.sid, {})
        liq = x.get("liq")
        top.append({"sid": r.sid, "name": x.get("name", r.sid), "mkt": "上市" if x.get("mkt") == "tw" else "上櫃", "ind": x.get("ind"),
                    "close": x.get("close"), "liq": None if liq is None else round(liq / 1e4), "score": x.get("score"),
                    "rank": i + 1, "pct": round(float(r.pct), 1), "d_ma200": x.get("d_ma200"), "r20": x.get("r20")})
    log_ = {t["sid"]: [t["pct"], t["liq"]] for t in top}
    keep = [t for t in top if t["liq"] is not None and t["liq"] * 1e4 >= M.SURGE_LIQ][:30]
    keep += [t for t in top[:30] if t not in keep]
    keep.sort(key=lambda t: t["rank"])
    return {"day": day, "n": len(top), "top": keep, "log": log_}


def run(bench_close=None):
    """回傳 dict：day、scores（DataFrame，跟 model.final_scores 同格式）、importance、oos、summary、universe 統計、rows（全市場每檔最新資料）"""
    if not os.path.isdir(os.path.join(HIST, "tw")) and not ensure_hist():
        return None
    import glob
    stamp = max(os.path.basename(f)[:7] for f in glob.glob(os.path.join(HIST, "tw", "*.json.gz")))
    st = json.load(open(os.path.join(HIST, "tw", "_status.json"))) if os.path.exists(os.path.join(HIST, "tw", "_status.json")) else {}
    key = CACHE.format(st.get("last", stamp))
    if os.path.exists(key):
        log("use cache", key)
        with open(key, "rb") as fh:
            return pickle.load(fh)
    fail = key + ".failed"
    if os.path.exists(fail):          # 同一份資料這次工作已經失敗過（第二次執行 engine 不要再花十幾分鐘重試）
        log("skip: failed before on same data", fail)
        return None
    try:
        return _run(bench_close, key)
    except Exception:
        open(fail, "w").close()
        raise


def _run(bench_close, key):
    t0 = time.time()
    bench = {} if bench_close is None else {str(d): float(v) for d, v in bench_close.items()}
    fdf, names, mkt_of, cal = build(bench=bench)
    lites, inds, recs = names.pop("_lite", {}), names.pop("_ind", {}), names.pop("_rec", {})
    keep = ["date", "sid", "fwd", "lend", "excl", "kind", "fwd60", "b60", "dd", "maxg", "tp20"] + M.FCOLS
    u = universe(fdf)[keep].sort_values(["date", "sid"]).reset_index(drop=True)
    fs = fdf.sort_values("date")
    last = fs.groupby("sid").tail(1)
    prev_ma = fs.groupby("sid").nth(-2).set_index("sid")["d_ma200"].to_dict()    # 前一個交易日離年線多遠（總覽的「站回／跌破年線」）
    del fdf, fs
    import gc
    gc.collect()
    imp = {}
    oos = M.walk_forward(u, feats=M.FCOLS, imp=imp)
    log(f"walk-forward {time.time()-t0:.0f}s")
    oos_imp = M.oos_importance(imp)
    oos = M.smooth(oos)              # 回測、統計、持股健檢都用跟網站一樣的 5 日平均分數（P4）
    live_m = live_market(u, cal)
    oos = oos[["date", "sid", "pred", "fwd"]]          # 只留需要的欄位，省記憶體
    gc.collect()
    # 持股健檢的統計（P2）：樣本外分數的當天百分位 × 60 日後報酬、0050、年線、離高點
    hold_rules = recovery = None
    try:
        x = oos[["date", "sid", "pred"]].copy()
        x["rk"] = x.groupby("date")["pred"].rank(pct=True)
        x = x.merge(u[["date", "sid", "fwd60", "b60", "dd", "d_ma200"]], on=["date", "sid"], how="left")
        if bench:
            hold_rules = M.hold_rules_market(x, u["sid"].nunique())
            keys = pd.DataFrame([(s_, d_) for s_, r_ in recs.items() for d_ in r_[0]], columns=["sid", "date"])
            y = keys.merge(x[["sid", "date", "rk", "dd", "d_ma200"]].dropna(), on=["sid", "date"])
            y["k"] = M.hold_class((y["d_ma200"] > 0).values, (y["dd"] < -0.4).values, y["rk"].values)
            y["top"] = y["rk"] >= 0.8
            recovery = M.recovery_market(recs, y[["sid", "date", "k", "top"]], bench_close)
            del y, keys
        del x
        log(f"hold rules {time.time()-t0:.0f}s")
    except Exception as ex:
        import traceback
        traceback.print_exc()
        log(f"hold rules failed {ex}")
    del recs
    gc.collect()
    day, scores, importance = M.final_scores(u)
    log(f"final scores {len(scores)} on {day}")
    summ = M.summary(oos, bench_close) if bench_close is not None else None
    sc = scores.set_index("sid")["score"]
    sx = scores.set_index("sid")
    rows = []
    for r in last.itertuples():
        reason = None
        if r.date != day:
            reason = "已下市或停止交易" if r.listed_last < cal[-1] else "今天沒有成交"
        elif not (r.liq >= LIQ):
            reason = "成交量太少（前 20 日平均每天不到 1,000 萬元）"
        elif np.isnan(r.r120):
            reason = f"上市只有 {int(r.ndays)} 個交易日，不到 {MIN_DAYS} 天"
        elif r.sid not in sc.index:
            reason = "近期有減資、面額變更等特殊事件，暫停評分"
        rows.append({"sid": r.sid, "name": names.get(r.sid, r.sid), "mkt": mkt_of.get(r.sid), "date": r.date,
                     "close": None if pd.isna(r.close) else float(r.close), "score": None if r.sid not in sc.index else int(sc[r.sid]),
                     "noscore": reason if r.sid not in sc.index else None, "liq": None if pd.isna(r.liq) else float(r.liq),
                     "r20": None if pd.isna(r.r20) else float(r.r20), "rs20": None if pd.isna(r.rs20) else float(r.rs20),
                     "rs60": None if pd.isna(r.rs60) else float(r.rs60), "d_ma200": None if pd.isna(r.d_ma200) else float(r.d_ma200),
                     "prev_d_ma200": None if pd.isna(prev_ma.get(r.sid, np.nan)) else float(prev_ma[r.sid]),
                     "score1": None if r.sid not in sx.index else int(sx.at[r.sid, "score1"]),
                     "score_prev": None if r.sid not in sx.index or pd.isna(sx.at[r.sid, "score_prev"]) else int(sx.at[r.sid, "score_prev"]),
                     "ev": None if r.sid not in sx.index or pd.isna(sx.at[r.sid, "ev"]) else sx.at[r.sid, "ev"]})
    # 簡易個股頁：分數、排名、影響最大的幾項指標在今天全部股票裡的百分位（跟自選股完整頁同一套）
    srt = scores.sort_values("pred", ascending=False).reset_index(drop=True)
    rank = {s_: i + 1 for i, s_ in enumerate(srt["sid"])}
    by = scores.set_index("sid")
    reason_of = {r["sid"]: r for r in rows}
    for sid_, L in lites.items():
        r = reason_of.get(sid_, {})
        L.update(sid=sid_, name=names.get(sid_, sid_), mkt="上市" if mkt_of.get(sid_) == "tw" else "上櫃",
                 ind=inds.get(sid_), day=cal[-1], score=r.get("score"), score1=r.get("score1"), noscore=r.get("noscore"),
                 rank=rank.get(sid_), n=int(len(scores)))
        if sid_ in by.index:
            b = by.loc[sid_]
            L["why"] = [{"k": k, "name": M.FEATS[k], "pct": round(float(b["p_" + k]), 2)}
                        for k, _ in [x for x in importance if not x[0].startswith("mkt_")][:8] if np.isfinite(b["p_" + k])]
    for r in rows:
        r["ind"] = inds.get(r["sid"])
    # 噴出模型（P6）：多訓練一個模型替今天排名；上線紀錄對答案
    surge = surge_today(u, rows, day)
    if surge is not None:
        surge["live"] = live_surge(u, cal)
        try:
            surge["corr"] = surge_corr(lites, surge["top"])
        except Exception as ex:
            log(f"surge corr failed {ex}")
    for k_, tgt in (("score", live_m), ("surge", (surge or {}).get("live"))):
        try:
            if tgt is not None:
                tgt["interim"] = live_interim(lites, cal, k_)
        except Exception as ex:
            log(f"interim {k_} failed {ex}")
    if surge is not None:
        log(f"surge {surge['n']} ranked, {time.time()-t0:.0f}s")
    res = {"day": day, "scores": scores, "lite": lites, "cal": [str(x) for x in cal[-LITE_DAYS:]], "importance": importance, "oos": oos,
           "summary": summ, "rows": rows, "hold_rules": hold_rules, "recovery": recovery, "oos_importance": oos_imp, "live_m": live_m, "surge": surge, "n_universe_today": int(len(scores)), "n_stocks": int(u["sid"].nunique()),
           "n_listed_today": int((last["date"] == day).sum()), "last_label": str(u.loc[u["fwd"].notna(), "date"].max()),
           "seconds": round(time.time() - t0)}
    try:
        with open(key, "wb") as fh:
            pickle.dump(res, fh)
    except OSError:
        pass
    log(f"run done {res['seconds']}s")
    return res

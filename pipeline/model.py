"""綜合分數：把動能、均線、波動、量、法人、營收、估值、大盤、型態訊號合成一個分數。
回測一律 walk-forward：每一年只用那一年以前的資料訓練，預測那一年，所以每個成績都是「沒看過答案」的。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

H = 20                       # 預測未來 20 個交易日
COST_ROUND = 0.001425 * 2 + 0.003
FEATS = {
    "r5": "近 5 日漲跌", "r20": "近 20 日漲跌", "r60": "近 60 日漲跌", "r120": "近半年漲跌",
    "d_ma20": "離月線多遠", "d_ma60": "離季線多遠", "d_ma200": "離年線多遠", "slope60": "季線斜率",
    "atrp": "波動大小", "vr": "近期量能放大", "rsi": "RSI", "kd": "KD 的 K 值", "pos60": "在近 60 日區間的位置",
    "rs20": "近 20 日比大盤強多少", "rs60": "近 60 日比大盤強多少", "mkt_ma200": "大盤離年線多遠", "mkt_r20": "大盤近 20 日漲跌",
    "sig": "近 5 日型態訊號", "f5": "外資近 5 日買賣超", "f20": "外資近 20 日買賣超", "t5": "投信近 5 日買賣超", "t20": "投信近 20 日買賣超",
    "rev_yoy": "最新月營收年增率", "rev_yoy3": "近 3 個月營收年增率", "rev_acc": "營收成長加速", "pe_pct": "本益比在自己 5 年歷史的位置",
    "ey": "盈餘殖利率（本益比倒數）", "pbr": "股價淨值比", "dy": "現金殖利率",
}
FCOLS = list(FEATS)
# 模型版本（網站「模型與資料版本」顯示；改模型或標籤時更新，並寫一份 research/reports 報告）
MODEL_VERSION = "1.4"
MODEL_CHANGES = [
    ("1.4", "2027-01-02", "虧損公司不再沿用以前賺錢時的本益比（P13；修正錯誤，準度沒有變差，也沒有證明會多賺）"),
    ("1.3", "2026-12-06", "訓練資料先依日期、代號排序，結果跟資料排列順序無關（P0-3b）"),
    ("1.2", "2026-12-05", "關閉提早停止：用到全部訓練資料、結果固定（P0-1b）"),
    ("1.1", "2026-12-05", "依標籤實際結束日隔離＋5 日 embargo；法人缺資料不再當成沒買賣（P0-1）"),
    ("1.0", "2026-12", "目標改成同日報酬排名"),
]


def _rolling_pct(x, win=1250, minp=250):
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(minp, n):
        w = x[max(0, i - win):i + 1]
        w = w[~np.isnan(w)]
        if len(w) >= minp and not np.isnan(x[i]):
            out[i] = (w < x[i]).mean()
    return out


def features(p, mkt, per, inst, rev, sig):
    """p: 個股日 K（含指標）；mkt: 加權指數（date, close）；per: date→[PER,PBR,DY]；inst: date→[外資,投信,自營]；rev: 月營收列表"""
    c = p["close"].values
    d = pd.DataFrame({"date": p["date"].values})
    s = pd.Series(c)
    for k in (5, 20, 60, 120):
        d[f"r{k}"] = s / s.shift(k) - 1
    ma200 = s.rolling(200).mean()
    d["d_ma20"] = s / p["ma20"].values - 1
    d["d_ma60"] = s / p["ma60"].values - 1
    d["d_ma200"] = s / ma200 - 1
    d["slope60"] = p["ma60"] / p["ma60"].shift(20) - 1
    d["atrp"] = p["atr"].values / c
    v = p["volume"].astype(float)
    d["vr"] = v.rolling(5).mean() / v.rolling(60).mean()
    d["rsi"] = p["rsi"].values
    d["kd"] = p["k"].values
    d["pos60"] = p["pos60"].values
    m = d[["date"]].merge(mkt, on="date", how="left")["mc"].ffill().values
    ms = pd.Series(m)
    d["rs20"] = d["r20"] - (ms / ms.shift(20) - 1)
    d["rs60"] = d["r60"] - (ms / ms.shift(60) - 1)
    d["mkt_ma200"] = ms / ms.rolling(200).mean() - 1
    d["mkt_r20"] = ms / ms.shift(20) - 1
    d["sig"] = sig
    # 法人：買賣超股數 ÷ 20 日均量
    # 法人資料涵蓋期間（第一筆到最後一筆）之內，某天沒有資料＝法人那天沒買賣（官方表只列有交易的股票），記 0；
    # 涵蓋期間之外＝根本沒有資料，記成缺值（模型會當成「不知道」，而不是「沒買賣」）
    lo, hi = (min(inst), max(inst)) if inst else ("9999", "0000")
    cover = (d["date"] >= lo) & (d["date"] <= hi)
    iv = d["date"].map(lambda x: inst.get(x, [np.nan] * 3))
    fr = pd.Series([a[0] for a in iv], dtype=float).where(~cover.values, lambda x: x.fillna(0))
    tr = pd.Series([a[1] for a in iv], dtype=float).where(~cover.values, lambda x: x.fillna(0))
    v20 = v.rolling(20).mean().replace(0, np.nan)
    d["f5"], d["f20"] = fr.rolling(5).sum() / v20, fr.rolling(20).sum() / v20
    d["t5"], d["t20"] = tr.rolling(5).sum() / v20, tr.rolling(20).sum() / v20
    if not inst:
        for k in ("f5", "f20", "t5", "t20"):
            d[k] = np.nan
    # 月營收：M 月營收在 M+1 月 11 日才算公布（避免偷看）
    if rev:
        rv = pd.DataFrame(rev).sort_values(["revenue_year", "revenue_month"])
        rv["yoy"] = rv["revenue"] / rv["revenue"].shift(12) - 1
        rv["yoy3"] = rv["revenue"].rolling(3).sum() / rv["revenue"].shift(12).rolling(3).sum() - 1
        rv["yoy12"] = rv["revenue"].rolling(12).sum() / rv["revenue"].shift(12).rolling(12).sum() - 1
        ny = rv["revenue_year"] + (rv["revenue_month"] == 12)
        nm = rv["revenue_month"] % 12 + 1
        rv["avail"] = [f"{int(y):04d}-{int(mm):02d}-11" for y, mm in zip(ny, nm)]
        rv = rv.sort_values("avail")
        j = pd.merge_asof(d[["date"]].assign(_d=pd.to_datetime(d["date"])).sort_values("_d"),
                          rv.assign(_d=pd.to_datetime(rv["avail"]))[["_d", "yoy", "yoy3", "yoy12"]], on="_d")
        j = j.sort_index()
        d["rev_yoy"] = j["yoy"].clip(-1, 3).values
        d["rev_yoy3"] = j["yoy3"].clip(-1, 3).values
        d["rev_acc"] = (j["yoy3"] - j["yoy12"]).clip(-2, 2).values
    else:
        d["rev_yoy"] = d["rev_yoy3"] = d["rev_acc"] = np.nan
    # 估值
    pv = d["date"].map(lambda x: per.get(x, [np.nan] * 3))
    # 官方表上虧損公司的本益比是空白（或 0），但有淨值比 → 視為虧損：ey＝0、pe_pct＝缺值（P13，2027-01-02）。
    # 整列都沒有資料的日子（官方缺資料）才沿用前一天的狀態。以前一律往前補，虧損公司會一直沿用賺錢時的本益比
    pe_ = pd.Series([a[0] for a in pv], dtype=float).replace(0, np.nan)
    pb_ = pd.Series([a[1] for a in pv], dtype=float).replace(0, np.nan)
    pe = pe_.where(pe_.notna() | pb_.isna(), 0.0).ffill().replace(0, np.nan)
    d["pe_pct"] = _rolling_pct(pe.values) if per else np.nan
    d["ey"] = (1 / pe).fillna(0) if per else np.nan
    d["pbr"] = pb_.ffill() if per else np.nan
    d["dy"] = pd.Series([a[2] for a in pv], dtype=float).ffill() if per else np.nan
    d["fwd"] = s.shift(-H) / s - 1
    d["lend"] = d["date"].shift(-H)   # 標籤結束那天（這檔股票自己的第 H 個交易日；停牌時會比市場晚）
    d["excl"] = p["exclude"].values
    return d


EMBARGO = 5   # 訓練標籤結束到測試開始之間，再多空幾個交易日


def _target(df):
    """訓練目標：同一天裡，之後 20 天漲幅的排名（-0.5～0.5）。
    比直接學「超額報酬」穩：少數暴漲股（例如這幾年的 AI 股）不會主導整個模型。
    2026-12 錯誤分析後改用；walk-forward 驗證：進場勝率 9/10 年較高、最差 10% 虧損較小。"""
    return df.groupby("date")["fwd"].rank(pct=True) - 0.5


def _model(early_stopping=False, seed=0):
    """early_stopping 關掉：實測 2019/2023/2026 各 5 個種子都跑滿 250 輪、從沒提早停過，
    開著只會隨機丟掉 10% 訓練資料、讓結果隨種子跳動（2026-12 P0-1b）。關掉後結果固定、用到全部資料。"""
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=300,
                                         l2_regularization=1.0, early_stopping=early_stopping, random_state=seed)


def walk_forward(df, first_year=2017, make=None, frac=1.0, seed=0, feats=None, verbose=True, imp=None):
    """df: 全部股票的特徵（含 sid, date, fwd）。回傳每一筆的樣本外預測。
    make/frac/seed/feats 給研究比較用（research/compare.py）：換模型、每年訓練資料只抽 frac 比例、換特徵"""
    make = make or _model
    fc = feats or FCOLS
    # 依（日期, 代號）排序：資料超過 20 萬筆時模型會抽樣決定切分點，抽到哪些列跟排列順序有關；
    # 先排好，結果就跟資料怎麼建出來無關（P0-3 發現：同資料不同順序 IC 差 ±0.0005）
    df = df.sort_values(["date", "sid"], kind="mergesort").reset_index(drop=True)
    df = df[~df["excl"]].copy()
    df["year"] = df["date"].str[:4].astype(int)
    df["ex"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")   # 超額報酬：跟同一天全部股票平均比
    df["tg"] = _target(df)
    preds, gap = [], {}
    last = df["year"].max()
    cal = sorted(df["date"].unique())
    pos = {d: i for i, d in enumerate(cal)}
    df["li"] = df["lend"].map(pos)
    for y in range(first_year, last + 1):
        first = next((i for i, d in enumerate(cal) if d >= f"{y}-01-01"), None)
        if first is None:
            continue
        # 訓練資料的標籤必須在測試第一天之前結束，再多隔 EMBARGO 個交易日
        tr = df[(df["li"] + EMBARGO < first) & df["ex"].notna()]
        assert tr.empty or tr["lend"].max() < cal[first], "標籤跟測試期重疊"
        gap[y] = first - int(tr["li"].max()) if len(tr) else None
        te = df[df["year"] == y]
        if len(tr) < 20000 or te.empty:
            continue
        if frac < 1:
            tr = tr.sample(frac=frac, random_state=seed * 1000 + y)
        m = make().fit(tr[fc], tr["tg"])
        te = te.assign(pred=m.predict(te[fc]))
        if imp is not None:
            imp[y] = _oos_perm(m, te, fc, y)
        preds.append(te)
        if verbose:
            print("  walk-forward", y, "train", len(tr), "test", len(te))
    if verbose:
        print("  訓練標籤結束到測試開始的交易日間隔:", gap)
    return pd.concat(preds) if preds else pd.DataFrame()


def _oos_perm(m, te, fc, y, n=30000):
    """樣本外的指標重要度：這一年的測試資料（模型沒看過）裡，把一項指標打亂後，預測跟實際排名的相關掉多少"""
    t = te[te["tg"].notna()]
    if len(t) < 2000:
        return None
    t = t.sample(min(n, len(t)), random_state=y)
    X, yv = t[fc].copy(), t["tg"].values
    base = float(np.corrcoef(m.predict(X), yv)[0, 1])
    rng = np.random.default_rng(y)
    out = {}
    for c in fc:
        keep = X[c].values.copy()
        X[c] = rng.permutation(keep)
        out[c] = base - float(np.corrcoef(m.predict(X), yv)[0, 1])
        X[c] = keep
    return {"base": base, "drop": out}


def oos_importance(imp):
    """把每一年的樣本外重要度整理成：平均掉多少、幾年是正的"""
    years = {y: v for y, v in imp.items() if v}
    if not years:
        return None
    feats = list(next(iter(years.values()))["drop"])
    rows = []
    for k in feats:
        d = [v["drop"][k] for v in years.values()]
        rows.append({"k": k, "name": FEATS.get(k, k), "drop": float(np.mean(d)), "pos_years": int(sum(x > 0 for x in d)), "years": len(d)})
    rows.sort(key=lambda r: -r["drop"])
    return {"rows": rows, "base": float(np.mean([v["base"] for v in years.values()])), "start": min(years), "end": max(years)}


SMOOTH = 5   # P4（2026-12-10）：網站分數＝最近 5 個交易日「當天百分位」的平均，再換回當天排名


def smooth(o, k=SMOOTH):
    """o 有 date、sid、pred → pred 換成「最近 k 個交易日當天百分位的平均」（只影響排序；P4 驗證過預測力沒有明顯變差、穩定很多）"""
    o = o.sort_values(["sid", "date"]).copy()
    o["_pc"] = o.groupby("date")["pred"].rank(pct=True)
    o["pred"] = o.groupby("sid")["_pc"].transform(lambda x: x.rolling(k, min_periods=1).mean())
    return o.drop(columns="_pc")


def hyst_event(vals, lo=75, hi=85, th=80):
    """P4 的緩衝區：從 75 以下升到 80 以上才算「升到 80」、從 85 以上掉到 80 以下才算「掉出 80」。回傳最後一天有沒有發生（"up"／"down"／None）"""
    ev, state, mn, mx = None, None, None, None
    for v in vals:
        ev = None
        if state is None:
            state, mn, mx = v >= th, v, v
            continue
        mn, mx = min(mn, v), max(mx, v)
        if not state and v >= th:
            ev = "up" if mn < lo else None
            state, mn, mx = True, v, v
        elif state and v < th:
            ev = "down" if mx >= hi else None
            state, mn, mx = False, v, v
    return ev


def final_scores(df):
    """用到目前為止全部有答案的資料訓練，替最新一天打分數（0–100，越高越好）。
    分數用最近 5 個交易日的平均（P4）；另外給單日分數（score1）、上一個交易日的分數（score_prev）、跨過 80 的事件（ev）"""
    df = df[~df["excl"]].copy()
    df["ex"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")
    df["tg"] = _target(df)
    tr = df[df["ex"].notna()]
    m = _model().fit(tr[FCOLS], tr["tg"])
    days = sorted(df["date"].unique())[-25:]
    last = days[-1]
    ta = df[df["date"].isin(days)][["date", "sid"] + FCOLS].copy()
    ta["pred"] = m.predict(ta[FCOLS])
    ta["s1"] = ta.groupby("date")["pred"].rank(pct=True) * 100
    ta = smooth(ta)
    ta["sc"] = ta.groupby("date")["pred"].rank(pct=True) * 100
    ev = {sid: hyst_event(g["sc"].values) for sid, g in ta.groupby("sid") if g["date"].iloc[-1] == last}
    prev = ta[ta["date"] == days[-2]].set_index("sid")["sc"] if len(days) > 1 else pd.Series(dtype=float)
    te = df[df["date"] == last].copy()
    t_ = ta[ta["date"] == last].set_index("sid")
    te["pred"] = te["sid"].map(t_["pred"])
    te["score"] = te["sid"].map(t_["sc"]).round().astype(int)
    te["score1"] = te["sid"].map(t_["s1"]).round().astype(int)
    te["score_prev"] = te["sid"].map(prev).round()
    te["ev"] = te["sid"].map(ev)
    samp = tr.sample(min(30000, len(tr)), random_state=0)
    imp = permutation_importance(m, samp[FCOLS], samp["tg"], n_repeats=3, random_state=0)
    importance = sorted(((FCOLS[i], float(imp.importances_mean[i])) for i in range(len(FCOLS))), key=lambda x: -x[1])
    # 每個特徵在今天全部股票裡的百分位（用來解釋分數）
    pct = te[FCOLS].rank(pct=True)
    return last, te[["sid", "pred", "score", "score1", "score_prev", "ev"]].assign(**{f"p_{k}": pct[k] for k in FCOLS}), importance


SURGE_TP = 0.20        # P6：噴出模型的停利（+20%）
SURGE_LIQ = 5e7        # P6：網站預設只列每天成交 5,000 萬以上（2026-12-16 使用者決定）


def surge_scores(df, col="maxg"):
    """P6 噴出模型（research/p6_surge.py，2026-12-16 通過）：預測「隔天開盤買進後 20 個交易日內最多漲到多少」的當天排名。
    同一組 29 項特徵、同一個模型設定；用到目前為止全部有完整 20 天答案的資料訓練，替最新一天排名。
    不做 5 日平均（研究用的就是當天的預測）。回傳 (最新日期, DataFrame[sid, pred, pct])，pct 是當天百分位 0–100"""
    d = df.loc[~df["excl"], ["date", "sid", col] + FCOLS]
    d = d.sort_values(["date", "sid"], kind="mergesort")
    tg = d.groupby("date")[col].rank(pct=True) - 0.5
    ok = d[col].notna().values
    m = _model().fit(d.loc[ok, FCOLS], tg[ok])
    last = d["date"].max()
    te = d.loc[d["date"] == last, ["sid"] + FCOLS]
    te = te.assign(pred=m.predict(te[FCOLS]))
    te["pct"] = te["pred"].rank(pct=True) * 100
    return last, te[["sid", "pred", "pct"]].reset_index(drop=True)


def health(oos, fwd="fwd"):
    """模型近期健康度：最近 3／6／12 個月（以「答案已知」的最後一天往回算）的 IC、分數最高 20% 贏平均、Q5−Q1，
    跟過去所有同長度期間比（百分位）。事先定的警告規則：最近 6 個月 IC 低於歷史第 10 百分位，或最高 20% 贏平均 ≤ 0。"""
    o = oos.dropna(subset=[fwd]).copy()
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    g = o.groupby("date")
    o["rk"] = g["pred"].rank(pct=True)
    o["ex"] = o[fwd] - g[fwd].transform("mean")
    d = pd.DataFrame({"ic": g.apply(lambda x: x["pred"].rank().corr(x[fwd].rank()), include_groups=False),
                      "q5": o[o["rk"] > 0.8].groupby("date")["ex"].mean(),
                      "q1": o[o["rk"] <= 0.2].groupby("date")["ex"].mean()}).dropna().sort_index()
    d["qs"] = d["q5"] - d["q1"]
    out = {"last": d.index[-1], "all": {k: float(d[k].mean()) for k in ("ic", "q5", "qs")}, "win": {}}
    for nm, n in (("3m", 63), ("6m", 126), ("12m", 252)):
        roll = d[["ic", "q5", "qs"]].rolling(n).mean().dropna()
        cur = roll.iloc[-1]
        hist = roll.iloc[:-n] if len(roll) > n else roll          # 不跟自己重疊的過去期間
        out["win"][nm] = {"from": d.index[-n], "ic": float(cur["ic"]), "q5": float(cur["q5"]), "qs": float(cur["qs"]),
                          "ic_pct": float((hist["ic"] < cur["ic"]).mean()), "q5_pct": float((hist["q5"] < cur["q5"]).mean())}
    w6 = out["win"]["6m"]
    out["warn"] = bool(w6["ic_pct"] < 0.10 or w6["q5"] <= 0)
    return out


def calibration(oos, fwd="fwd", bins=10):  # noqa: C901
    """分數校準：把每天的分數（當天排名 0–100）分成 bins 個區間，看之後實際怎樣。
    每區：樣本數、平均報酬、比同一天全部平均多多少、贏過同一天「中位數」的比例（基準剛好 50%）、報酬為正的比例。
    不用「贏過平均」當勝率：報酬右偏，少數大漲股把平均拉高，連最高分組贏過平均的比例都不到 50%。
    另外逐年看「80 分以上」「20 分以下」兩區（網站的『相對強／相對弱』）。"""
    o = oos.dropna(subset=[fwd]).copy()
    o = o[o.groupby("date")["sid"].transform("size") >= 20]
    o["score"] = o.groupby("date")["pred"].rank(pct=True) * 100
    o["ex"] = o[fwd] - o.groupby("date")[fwd].transform("mean")
    o["exm"] = o[fwd] - o.groupby("date")[fwd].transform("median")
    o["b"] = np.minimum((o["score"] // (100 / bins)).astype(int), bins - 1)
    g = o.groupby("b")
    rows = [{"lo": int(b * 100 / bins), "hi": int((b + 1) * 100 / bins), "n": int(len(x)), "ret": float(x[fwd].mean()),
             "ex": float(x["ex"].mean()), "win": float((x["exm"] > 0).mean()), "win_avg": float((x["ex"] > 0).mean()),
             "up": float((x[fwd] > 0).mean())} for b, x in g]
    o["y"] = o["date"].str[:4]
    yr = {}
    for y, x in o.groupby("y"):
        hi, lo = x[x["score"] >= 80], x[x["score"] <= 20]
        yr[y] = {"hi_win": float((hi["exm"] > 0).mean()), "hi_ex": float(hi["ex"].mean()), "hi_up": float((hi[fwd] > 0).mean()),
                 "lo_win": float((lo["exm"] > 0).mean()), "lo_ex": float(lo["ex"].mean()), "n": int(len(x))}
    return {"bins": rows, "years": yr, "all_up": float((o[fwd] > 0).mean())}


def summary(oos, bench, top=10, step=20):
    """網站用的樣本外成績：每 20 個交易日換一次股，買分數最高的 10 檔，跟同一批股票全部平均買、0050 比"""
    o = oos.dropna(subset=["fwd"]).copy()
    o["ex"] = o["fwd"] - o.groupby("date")["fwd"].transform("mean")
    ic = o.groupby("date").apply(lambda g: g["pred"].rank().corr(g["fwd"].rank()) if len(g) > 20 else np.nan, include_groups=False).dropna()
    o["q"] = o.groupby("date")["pred"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) if len(x) >= 20 else np.nan)
    qret = {int(k): float(v) for k, v in o.groupby("q")["fwd"].mean().items()}
    qwin = {int(k): float(v) for k, v in o.groupby("q")["ex"].apply(lambda x: (x > 0).mean()).items()}
    # 分數最高 20% 比同一天全部平均多賺多少（每 20 日）：每天一個值，月區塊 bootstrap 信賴區間（P0-2b：比「前 10 名」穩）
    q5 = o[o["q"] == 4].groupby("date")["ex"].mean().dropna()
    mo = q5.groupby(q5.index.str[:7])
    sums, cnts = mo.sum().values, mo.size().values
    idx = np.random.default_rng(0).integers(0, len(sums), size=(2000, len(sums)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    q5y = q5.groupby(q5.index.str[:4]).mean()
    q5ex = {"mean": float(q5.mean()), "ci": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))],
            "years_pos": int((q5y > 0).sum()), "years": int(len(q5y)), "by_year": {k: float(v) for k, v in q5y.items()}}
    by = {d: g for d, g in o.groupby("date")}
    alld = sorted(by)
    mdd = lambda x: float((np.asarray(x) / np.maximum.accumulate(np.asarray(x)) - 1).min())

    def run(k):
        port = eq = 1.0
        prev, rows = set(), []
        for d in alld[k::step]:
            g = by[d]
            if len(g) < 30:
                continue
            pick = set(g.nlargest(top, "pred")["sid"])
            r = g[g["sid"].isin(pick)]["fwd"].mean()
            turn = len(pick - prev) / top if prev else 1.0
            prev = pick
            r -= turn * COST_ROUND
            ra = g["fwd"].mean()
            port *= 1 + r
            eq *= 1 + ra
            rows.append((d, port, eq, r, ra))
        cv = pd.DataFrame(rows, columns=["date", "port", "eq", "r", "ra"])
        yrs = (pd.Timestamp(cv["date"].iloc[-1]) - pd.Timestamp(cv["date"].iloc[0])).days / 365.25
        bc = bench.reindex(cv["date"]).ffill().bfill()
        bcur = (bc / bc.iloc[0]).values
        st = {"port_cagr": float(cv["port"].iloc[-1] ** (1 / yrs) - 1), "eq_cagr": float(cv["eq"].iloc[-1] ** (1 / yrs) - 1),
              "bench_cagr": float(bcur[-1] ** (1 / yrs) - 1), "port_mdd": mdd(cv["port"]), "eq_mdd": mdd(cv["eq"]),
              "bench_mdd": mdd(bcur), "beat": float((cv["r"] > cv["ra"]).mean())}
        return cv, bcur, st

    # 換股起始日有 step 種選法：全部都算，網站顯示中位數（P0-1b：單一起始日可差到 ±10pp）
    runs = [run(k) for k in range(step)]
    med = lambda key: float(np.median([x[2][key] for x in runs]))
    pc = np.array([x[2]["port_cagr"] for x in runs])
    cv, bcur, _ = runs[int(np.argmin(np.abs(pc - np.median(pc))))]   # 圖用最接近中位數的那一種
    return {"ic": float(ic.mean()), "ic_pos": float((ic > 0).mean()),
            "ic_year": {k: float(v) for k, v in ic.groupby(ic.index.str[:4]).mean().items()},
            "q_ret": qret, "q_win": qwin, "q5_ex": q5ex, "calib": calibration(oos, bins=5), "health": health(oos), "periods": len(cv), "start": alld[0], "end": alld[-1],
            "port_cagr": med("port_cagr"), "port_cagr_lo": float(pc.min()), "port_cagr_hi": float(pc.max()),
            "eq_cagr": med("eq_cagr"), "bench_cagr": med("bench_cagr"),
            "port_mdd": med("port_mdd"), "port_mdd_worst": float(min(x[2]["port_mdd"] for x in runs)),
            "eq_mdd": med("eq_mdd"), "bench_mdd": med("bench_mdd"), "beat": med("beat"), "starts": step,
            "by_year": {y: {"port": float(np.prod(1 + g["r"]) - 1), "eq": float(np.prod(1 + g["ra"]) - 1)}
                        for y, g in cv.assign(y=cv["date"].str[:4]).groupby("y")},
            "curve": {"d": cv["date"].tolist(), "port": [round(x, 4) for x in cv["port"]], "eq": [round(x, 4) for x in cv["eq"]],
                      "bench": [round(float(x), 4) for x in bcur]}}


def regime_of(m200, m20):
    """跟 error_analysis 的大盤分組一致；回傳今天屬於哪一組"""
    if m20 < -0.05:
        return "大盤近 20 天急跌超過 5%"
    if m200 < -0.08:
        return "大盤在年線下超過 8%"
    if m200 < 0 and m20 < 0:
        return "大盤剛跌破年線（0～-8%）而且還在跌"
    if m200 < 0:
        return None
    return "大盤在年線上 0～10%" if m200 <= 0.10 else "大盤在年線上超過 10%"


def error_analysis(oos, today=None):
    """模型什麼時候容易錯：用樣本外的「分數剛進入前 20% 就買、抱 20 天」來看，依年份、大盤狀況、個股波動分組。"""
    o = oos.dropna(subset=["fwd"]).sort_values(["sid", "date"]).copy()
    o["rk"] = o.groupby("date")["pred"].rank(pct=True)
    prev = o.groupby("sid")["rk"].shift(1)
    e = o[(o["rk"] >= 0.8) & (prev < 0.8)].copy()
    e["ret"] = e["fwd"] - COST_ROUND
    o["atrq"] = o.groupby("date")["atrp"].rank(pct=True)
    e["atrq"] = o.loc[e.index, "atrq"]

    def st(t, allr=None):
        if len(t) < 100:
            return None
        d = {"n": int(len(t)), "win": float((t["ret"] > 0).mean()), "avg": float(t["ret"].mean())}
        if allr is not None:
            d["all"] = float(allr)
        return d
    years = []
    for y, t in e.groupby(e["date"].str[:4]):
        a = o[o["date"].str[:4] == y]
        d = st(t, a["fwd"].mean() - COST_ROUND)
        if d:
            top = a[a["rk"] >= 0.8]["fwd"].mean()
            d.update({"y": y, "beat": bool(top > a["fwd"].mean())})
            years.append(d)
    m200, m20 = e["mkt_ma200"], e["mkt_r20"]
    regimes = [
        ("大盤近 20 天急跌超過 5%", m20 < -0.05),
        ("大盤在年線下超過 8%", m200 < -0.08),
        ("大盤剛跌破年線（0～-8%）而且還在跌", m200.between(-0.08, 0) & (m20 < 0)),
        ("大盤在年線上 0～10%", m200.between(0, 0.10)),
        ("大盤在年線上超過 10%", m200 > 0.10),
    ]
    reg = []
    for name, msk in regimes:
        d = st(e[msk])
        if d:
            d["name"] = name
            reg.append(d)
    vol = []
    for name, lo, hi in (("波動最小的 1/3（金融、傳產居多）", 0, 1 / 3), ("中間", 1 / 3, 2 / 3), ("波動最大的 1/3（電子、題材股居多）", 2 / 3, 1.01)):
        a = o[(o["atrq"] > lo) & (o["atrq"] <= hi)]
        sp = a[a["rk"] >= 0.8]["fwd"].mean() - a[a["rk"] <= 0.2]["fwd"].mean()
        d = st(e[(e["atrq"] > lo) & (e["atrq"] <= hi)])
        if d:
            d.update({"name": name, "spread": float(sp)})
            vol.append(d)
    now = None
    if today is not None and not np.isnan(today[0]):
        now = {"mkt_ma200": float(today[0]), "mkt_r20": float(today[1]), "regime": regime_of(today[0], today[1])}
    return {"all": st(e), "years": years, "regimes": reg, "vol": vol, "now": now}


HOLD_SWITCH_COST = 0.0045      # 賣掉股票再買 0050：手續費＋證交稅（股票 0.3%、ETF 0.1%）
HOLD_RULES = [                 # 持股健檢的狀況分組；前端用同樣的條件判斷（年線、離一年高點、綜合分數）
    ("switch", "年線下、離一年高點跌不到 40%、分數低於 80"),
    ("deep_hi", "年線下、離一年高點跌超過 40%、分數 50 以上"),
    ("deep", "年線下、離一年高點跌超過 40%、分數低於 50"),
    ("hi_below", "年線下、離一年高點跌不到 40%、分數 80 以上"),
    ("hold", "年線上、分數低於 80"),
    ("hold_hi", "年線上、分數 80 以上"),
]


def hold_rules(oos, closes, bench):
    """持股健檢：在每一種狀況下，「續抱 60 個交易日」跟「賣掉改買 0050」哪個比較好（樣本外分數）"""
    rows = []
    for sid, g in oos.groupby("sid"):
        c = closes.get(sid)
        if c is None:
            continue
        cs = pd.Series(c.values.astype(float), index=c.index)
        t = pd.DataFrame({"date": cs.index, "f60": (cs.shift(-60) / cs - 1).values,
                          "dd": (cs / cs.rolling(252, min_periods=120).max() - 1).values,
                          "up": (cs > cs.rolling(200).mean()).values, "ma_ok": cs.rolling(200).mean().notna().values})
        rows.append(g[["sid", "date", "pred"]].merge(t, on="date"))
    if not rows:
        return None
    x = pd.concat(rows)
    b = bench.astype(float)
    x["b60"] = x["date"].map((b.shift(-60) / b - 1).to_dict())
    x["rk"] = x.groupby("date")["pred"].rank(pct=True)
    x = x.dropna(subset=["f60", "b60", "dd"])
    x = x[x["ma_ok"]]
    x["adv"] = x["f60"] - (x["b60"] - HOLD_SWITCH_COST)
    deep, hi, up = x["dd"] < -0.4, x["rk"] >= 0.8, x["up"].astype(bool)
    masks = {"switch": ~up & ~deep & ~hi, "deep_hi": ~up & deep & (x["rk"] >= 0.5), "deep": ~up & deep & (x["rk"] < 0.5), "hi_below": ~up & ~deep & hi, "hold": up & ~hi, "hold_hi": up & hi}
    out = {}
    for k, name in HOLD_RULES:
        t = x[masks[k]]
        if len(t) < 300:
            continue
        yy = t.groupby(t["date"].str[:4])["adv"].mean()
        out[k] = {"name": name, "n": int(len(t)), "hold": float(t["f60"].mean()), "hold_med": float(t["f60"].median()),
                  "etf": float((t["b60"] - HOLD_SWITCH_COST).mean()), "adv": float(t["adv"].mean()), "adv_med": float(t["adv"].median()),
                  "pwin": float((t["adv"] > 0).mean()), "worst10": float(np.percentile(t["f60"], 10)),
                  "years": int(len(yy)), "neg_years": int((yy < 0).sum()), "start": t["date"].min()[:4], "end": t["date"].max()[:4]}
    return out


HOLD_SELL = ("switch", "deep_hi", "deep", "hi_below")   # 年線下：網站建議出場換股（P2 全市場重驗後，2026-12-07）
COST_STK = 0.001425 * 2 + 0.003                          # 換成別的個股：賣（手續費＋證交稅）＋買（手續費）


def hold_class(up, deep, rk):
    """持股健檢的 6 種狀況（numpy 陣列版）"""
    return np.where(up, np.where(rk >= 0.8, "hold_hi", "hold"),
                    np.where(deep, np.where(rk >= 0.5, "deep_hi", "deep"), np.where(rk >= 0.8, "hi_below", "switch")))


def _boot_q(daily, rng, n=2000):
    """季區塊 bootstrap（60 日報酬彼此重疊，用季當區塊），回傳平均的 95% 區間"""
    q = daily.index.str[:4] + "Q" + ((daily.index.str[5:7].astype(int) - 1) // 3).astype(str)
    g = daily.groupby(q)
    sums, cnts = g.sum().values, g.size().values
    idx = rng.integers(0, len(sums), size=(n, len(sums)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def hold_rules_market(x, n_stocks):
    """P2 的方法（research/p2_hold_market.py）每天重算：x 要有 date、sid、rk、fwd60、b60、dd、d_ma200。
    判定（事先定好）：每天平均 adv 的季區塊 95% 區間下限 > 0 或 ≥7 年為正 → 續抱較好；上限 < 0 或 ≥7 年為負 → 換股較好；其他差不多"""
    x = x.dropna(subset=["fwd60", "b60", "dd", "d_ma200"]).copy()
    if x.empty:
        return None
    top = x[x["rk"] >= 0.8].groupby("date")["fwd60"].mean().rename("top60")
    x = x.join(top, on="date")
    x["adv"] = x["fwd60"] - (x["b60"] - HOLD_SWITCH_COST)
    x["adv_top"] = x["fwd60"] - (x["top60"] - COST_STK)
    x["k"] = hold_class((x["d_ma200"] > 0).values, (x["dd"] < -0.4).values, x["rk"].values)
    rng = np.random.default_rng(0)
    out = {}
    for k, name in HOLD_RULES:
        t = x[x["k"] == k]
        if len(t) < 300:
            continue
        daily = t.groupby("date")["adv"].mean()
        lo, hi = _boot_q(daily, rng)
        yy = t.groupby(t["date"].str[:4])["adv"].mean()
        pos, neg, m = int((yy > 0).sum()), int((yy < 0).sum()), float(daily.mean())
        v = "hold" if (lo > 0 or pos >= 7) and m > 0 else "switch" if (hi < 0 or neg >= 7) and m < 0 else "same"
        out[k] = {"name": name, "n": int(len(t)), "stocks": int(t["sid"].nunique()), "hold": float(t["fwd60"].mean()),
                  "hold_med": float(t["fwd60"].median()), "etf": float((t["b60"] - HOLD_SWITCH_COST).mean()),
                  "adv": m, "ci": [lo, hi], "adv_top": float(t.groupby("date")["adv_top"].mean().mean()),
                  "pwin": float((t["adv"] > 0).mean()), "worst10": float(np.percentile(t["fwd60"], 10)),
                  "years": int(len(yy)), "neg_years": neg, "pos_years": pos, "verdict": v,
                  "start": t["date"].min()[:4], "end": t["date"].max()[:4]}
    out["_meta"] = {"universe": "market", "stocks": int(n_stocks), "rule": "P2"}
    return out


def recovery_market(recs, cls, bench):
    """回本試算（全市場版）：recs＝{代號: (起點日期, 第一次漲到各幅度的天數, 1 年內最低)}；cls＝DataFrame(sid, date, k, top)。
    全市場一批（含下市），所以只有一組數字（放在 cons）"""
    acc = {}
    for sid, g in cls.groupby("sid"):
        r = recs.get(sid)
        if r is None:
            continue
        at = {d: i for i, d in enumerate(r[0])}
        for d, k, top in zip(g["date"].values, g["k"].values, g["top"].values):
            i = at.get(d)
            if i is None:
                continue
            for key in (k, "top" if top else None):
                if key:
                    a = acc.setdefault(key, ([], []))
                    a[0].append(r[1][i])
                    a[1].append(r[2][i])
    stocks = {}
    for key, (f, l) in acc.items():
        s = _rec_summary(np.array(f, dtype=float), np.array(l, dtype=float))
        if s:
            stocks[key] = {"cons": s}
    b = bench.astype(float).values
    f, l = _passage(b, list(range(0, len(b) - 751, 3)))
    return {"g": REC_G, "h": REC_H, "etf": _rec_summary(f, l), "stocks": stocks, "universe": "market",
            "start": str(bench.index[0])[:4], "cost": 0.0044 + 0.001425 + 0.001}


CASH_REGIMES = [
    ("crash", "大盤近 20 天急跌超過 5%"),
    ("deep", "大盤在年線下超過 8%"),
    ("falling", "大盤剛跌破年線、而且還在跌"),
    ("base", "大盤在年線下、但已經止跌"),
    ("normal", "大盤在年線上 0～10%"),
    ("hot", "大盤在年線上超過 10%（偏熱）"),
]


def cash_regime(m200, m20):
    if m20 < -0.05:
        return "crash"
    if m200 < -0.08:
        return "deep"
    if m200 < 0:
        return "falling" if m20 < 0 else "base"
    return "normal" if m200 <= 0.10 else "hot"


def portfolio_stats(fdf, closes, bench, seed=0):
    """持股頁的組合建議用：(1) 不同大盤狀況下買 0050、之後 60 天的結果；(2) 0050 佔幾成、其餘隨機 3 檔個股，持有一年的結果"""
    b = bench.astype(float)
    m = fdf.groupby("date")[["mkt_ma200", "mkt_r20"]].first().dropna()
    b60 = (b.shift(-60) / b - 1)
    t = m.join(b60.rename("b60"), how="inner")
    now = m.iloc[-1]
    t = t.dropna()
    t["reg"] = [cash_regime(a, c) for a, c in zip(t["mkt_ma200"], t["mkt_r20"])]
    regs = []
    for k, name in CASH_REGIMES:
        g = t[t["reg"] == k]["b60"]
        if len(g) >= 30:
            regs.append({"k": k, "name": name, "days": int(len(g)), "avg": float(g.mean()), "med": float(g.median()),
                         "win": float((g > 0).mean()), "p10": float(np.percentile(g, 10))})
    C = pd.DataFrame({s: c.astype(float) for s, c in closes.items()})
    C = C.sort_index()
    bb = b.reindex(C.index).ffill()
    H, rng = 250, np.random.default_rng(seed)
    W = (0.0, 0.3, 0.5, 0.7, 1.0)
    res = {w: [] for w in W}
    idx = list(range(0, len(C) - H - 1, 21))
    for i in idx:
        win = C.iloc[i:i + H + 1]
        ok = win.columns[win.notna().all()]
        if len(ok) < 30 or np.isnan(bb.iloc[i]):
            continue
        rel = (win[ok] / win[ok].iloc[0]).values
        bp = (bb.iloc[i:i + H + 1] / bb.iloc[i]).values
        for _ in range(150):
            s = rel[:, rng.choice(rel.shape[1], 3, replace=False)].mean(1)
            for w in W:
                v = w * bp + (1 - w) * s
                res[w].append((v[-1] - 1, float((v / np.maximum.accumulate(v) - 1).min())))
    mix = []
    for w in W:
        a = np.array(res[w])
        if len(a):
            mix.append({"core": w, "med": float(np.median(a[:, 0])), "avg": float(a[:, 0].mean()), "p10": float(np.percentile(a[:, 0], 10)),
                        "mdd_med": float(np.median(a[:, 1])), "mdd_p10": float(np.percentile(a[:, 1], 10)), "n": int(len(a))})
    return {"cash": regs, "now": {"mkt_ma200": float(now["mkt_ma200"]), "mkt_r20": float(now["mkt_r20"]),
                                  "reg": cash_regime(now["mkt_ma200"], now["mkt_r20"])},
            "mix": mix, "start": str(C.index[0])[:4], "end": str(C.index[-1])[:4]}


REC_G = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.6, 2.0]   # 回本需要漲的幅度
REC_H = [250, 500, 750]                                                          # 1、2、3 年（交易日）


def _passage(c, idx, T=750):
    """每個起點 i 之後 T 天的路徑：各漲幅第一次達到的天數（沒達到 = inf），以及 1 年內的最低點"""
    idx = [i for i in idx if i + T < len(c)]
    if not idx:
        return None, None
    P = np.stack([c[i + 1:i + 1 + T] / c[i] - 1 for i in idx])
    first = np.full((len(idx), len(REC_G)), np.inf)
    for k, g in enumerate(REC_G):
        hit = P >= g
        anyh = hit.any(1)
        first[anyh, k] = hit[anyh].argmax(1) + 1
    return first, P[:, :250].min(1)


def _rec_summary(first, low):
    if first is None or len(first) < 200:
        return None
    out = {"n": int(len(first)), "p": [[float((first[:, k] <= h).mean()) for h in REC_H] for k in range(len(REC_G))],
           "med": [None if np.median(first[:, k]) == np.inf else int(np.median(first[:, k])) for k in range(len(REC_G))],
           "down": [float((low <= -x).mean()) for x in (0.1, 0.2, 0.3)]}
    return out


def recovery_stats(oos, closes, bench, large):
    """回本試算：從某個狀況出發，之後 1～3 年內漲到 +g 的機率、一般要多久，以及 1 年內再跌的機率。
    續抱個股依持股健檢的狀況分組；個股分成自選股（事後挑的贏家多，偏樂觀）和大型股（較保守）兩批。"""
    rk = oos[["sid", "date", "pred"]].copy()
    rk["rk"] = rk.groupby("date")["pred"].rank(pct=True)
    rk = rk.set_index(["sid", "date"])["rk"]
    acc = {}
    for sid, c in closes.items():
        cs = c.astype(float)
        v = cs.values
        ma = cs.rolling(200).mean().values
        hi = cs.rolling(252, min_periods=120).max().values
        dates = list(cs.index)
        samp = list(range(250, len(v) - 751, 5))
        if not samp:
            continue
        first, low = _passage(v, samp)
        if first is None:
            continue
        grp = "cons" if sid in large else "opt"
        for row, i in enumerate(samp[:len(first)]):
            r = rk.get((sid, dates[i]))
            if r is None or np.isnan(ma[i]):
                continue
            up, deep = v[i] > ma[i], v[i] / hi[i] - 1 < -0.4
            k = ("hold_hi" if r >= 0.8 else "hold") if up else (("deep_hi" if r >= 0.5 else "deep") if deep else ("hi_below" if r >= 0.8 else "switch"))
            for key in (k, "top" if r >= 0.8 else None):
                if key:
                    a = acc.setdefault((key, grp), ([], []))
                    a[0].append(first[row])
                    a[1].append(low[row])
    stocks = {}
    for (key, grp), (f, l) in acc.items():
        s = _rec_summary(np.array(f), np.array(l))
        if s:
            stocks.setdefault(key, {})[grp] = s
    b = bench.astype(float).values
    f, l = _passage(b, list(range(0, len(b) - 751, 3)))
    return {"g": REC_G, "h": REC_H, "etf": _rec_summary(f, l), "stocks": stocks,
            "start": str(bench.index[0])[:4], "cost": 0.0044 + 0.001425 + 0.001}   # 賣股（手續費＋0.3%證交稅）＋買 ETF（手續費＋0.1%）

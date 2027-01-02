"""P13：自我檢討小組提出的測試（2027-01-02，看結果前寫好）

  python research/p13_panel_tests.py load    → $TW_TMP/p13_all.pkl（重新讀官方歷史資料，$TW_HIST 要先補好 2026-12-07）
  python research/p13_panel_tests.py feat    → $TW_TMP/p13_feat.pkl（新舊本益比、有無資料缺口的特徵並存）
  python research/p13_panel_tests.py train <score|surge> <old|new>  → $TW_TMP/p13_<目標>_<版本>.pkl（2017 起逐年樣本外）
  python research/p13_panel_tests.py hole    → research/reports/p13_hole.json
  python research/p13_panel_tests.py eval    → research/reports/p13_panel_tests.json

三個 AI（模型研究員、風控員、懷疑派審查員）各自檢查後互相質疑，留下兩個要用歷史資料判定的項目。
判定期間：名單日 2017-01-01～2026-10-31（2026-11 以後看過了，只列參考）。

== M3【正確性修正】虧損公司的本益比 ==
  現在 model.features 先把本益比的空值往前補，虧損公司（官方本益比空白）一直沿用以前賺錢時的值。
  改法：當天有淨值比、沒有本益比 → 視為虧損：ey = 0、pe_pct = 缺值。整列沒資料的日子才沿用前一天的狀態。其他特徵不變。
  及格（全部要過）：
   綜合分數（5 日平均後的排名，全部有分數的股票）
    a. 每日 IC 差（新 − 舊）月區塊 bootstrap 95% 區間下限 ≥ −0.010；
    b. 前 10 名組合（成交 ≥ 5,000 萬、隔天開盤、含成本滑價、抱 20 天、20 種起始日）最大回撤中位數惡化 ≤ 3pp。
   噴出（成交 ≥ 5,000 萬前 10 名，+20% 停利、最多 20 天）
    c. 碰到 +20% 的比例下降 ≤ 2pp，而且至少 7 年仍 ≥ 全部股票的 2 倍；
    d. 最大回撤中位數惡化 ≤ 3pp。
  不宣稱會多賺。

== M8【效果】噴出前 30 名裡買分數最高的 10 檔 ==
  先篩成交 ≥ 5,000 萬，再取噴出排名前 30，買其中綜合分數（5 日平均）最高的 10 檔。買賣規則、成本同上面的噴出。
  M3 及格就用新版的兩個模型，否則用舊版。只測 30，不再試 20、50。
  及格（全部要過，跟原本的噴出前 10 逐日配對）：
    1. 每筆平均淨報酬改善 ≥ 0.5pp，而且月區塊 bootstrap 95% 區間下限 > 0；
    2. 10 年中至少 7 年較好；
    3. 碰到 +20% 的比例下降 ≤ 3pp，最大回撤中位數惡化 ≤ 3pp；
    4. 組合年化中位數不低於原本；
    5. 每筆平均淨報酬高於「同樣 30 檔裡，近 20 天波動最低的 10 檔」（不然只是低波動效果，P12 已測過類似的）。
  沒過就不改；檢定力有限（真效果 0.5pp 時約 1/3 機會通過），沒過只能說「沒有證明」。
  通過也不直接上線，先並排記錄 40 個已對答案的交易日。
  只報告：只照波動排序的前 10 名（噴出模型有沒有比單純挑高波動強）。

== M2 的影響（不判定，只量大小）==
  2026-12-07 上市法人資料被誤標休市，模型把那天當成「法人沒買賣」。
  用同一個模型（只用 2026-12-04 以前已知的答案訓練），分別餵有缺口和補好的資料，比較 12-07～12-31 的分數。
"""
import json, os, pickle, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline")); sys.path.insert(0, HERE)
import model as M  # noqa: E402

T = os.environ.get("TW_TMP", "/tmp") + "/"
END, HOLE = "2026-10-31", "2026-12-07"
OLD = list(M.FCOLS)
NEW = [{"ey": "ey_n", "pe_pct": "pe_n"}.get(k, k) for k in OLD]
HC = {k: k + "_h" for k in ("f5", "f20", "t5", "t20")}
EXTRA = ["ey_n", "pe_n", "vol20"] + list(HC.values())


def fast_pct(x, win=1250, minp=250):
    """同 model._rolling_pct，用 pandas 滾動排名，快很多（feat 會抽樣核對）"""
    s = pd.Series(np.asarray(x, dtype=float))
    r = s.rolling(win + 1, min_periods=minp)
    out = ((r.rank(method="min") - 1) / r.count()).where(s.notna()).values.copy()
    out[:minp] = np.nan
    return out


def load():
    import market
    with open(T + "p13_all.pkl", "wb") as fh:
        pickle.dump(market.load_all(), fh, protocol=4)


def feat():
    import market
    class SerialPool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, f, it, chunksize=1):
            for i, s in enumerate(it):
                r = f(s)
                if r is None:
                    continue
                g = r[0]
                g = g[(g["liq"] >= market.LIQ) & g["r120"].notna()]          # 只留有分數的列，省記憶體
                g = g[["date", "sid", "fwd", "lend", "excl", "kind", "liq", "maxg", "tp20"] + M.FCOLS].copy()
                g["liq"] = g["liq"].astype("float32"); g["fwd"] = g["fwd"].astype("float64")
                if i % 300 == 0:
                    print(i, s, round(time.time() - t0), flush=True)
                if len(g):
                    yield g, None, None
    t0, orig, slow, chk = time.time(), M.features, M._rolling_pct, [0, 0.0]

    def features(p, mkt, per, inst, rev, sig):
        n = chk[0]; chk[0] += 1
        M._rolling_pct = (lambda x: _both(x)) if n % 200 == 0 else fast_pct

        def _both(x):
            a, b = slow(x), fast_pct(x)
            assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(np.nan_to_num(a - b)), initial=0) < 1e-9, "fast_pct 不一致"
            return a
        d = orig(p, mkt, per, inst, rev, sig)
        st, last = np.full(len(d), np.nan), np.nan
        for i, x in enumerate(d["date"].values):
            v = per.get(x)
            if v is not None:
                if v[0] == v[0] and v[0] != 0:
                    last = v[0]
                elif v[1] == v[1] and v[1] != 0:                              # 有淨值比、沒本益比＝虧損
                    last = 0.0
            st[i] = last
        pe = pd.Series(st).replace(0, np.nan)
        d["ey_n"] = (1 / pe).fillna(0) if per else np.nan
        d["pe_n"] = fast_pct(pe.values) if per else np.nan
        d["vol20"] = pd.Series(p["close"].values).pct_change().rolling(20).std().values
        for k, v in HC.items():
            d[v] = d[k]
        dv = d["date"].values
        if sid_mkt(p) == "tw" and HOLE in inst and HOLE in dv:                # 有缺口的版本：那天當成 0
            j = int(np.nonzero(dv == HOLE)[0][0]); v20 = p["volume"].astype(float).rolling(20).mean().replace(0, np.nan).values
            for a, q in ((0, "f"), (1, "t")):
                for w in (5, 20):
                    d.loc[j:j + w - 1, f"{q}{w}_h"] = (d[f"{q}{w}"].values - inst[HOLE][a] / v20)[j:j + w]
        return d
    cur = {}
    one = market._one

    def _one(s):
        cur["m"] = market.G["by"][s]["mkt"].iloc[-1]
        return one(s)
    sid_mkt = lambda p: cur["m"]
    market._one, M.features, market.Pool = _one, features, SerialPool
    M.FCOLS[:] = OLD + EXTRA
    market._lite = lambda *a, **k: None
    M._passage = lambda *a, **k: (None, None)
    os.environ["TW_MARKET_DEVCACHE"] = T + "p13_all.pkl"
    f = market.build()[0].sort_values(["date", "sid"]).reset_index(drop=True)
    f.to_pickle(T + "p13_feat.pkl")
    print("feat", f.shape, round(time.time() - t0))


def train(target, ver):
    f = pd.read_pickle(T + "p13_feat.pkl")
    fc = OLD if ver == "old" else NEW
    f = f[["date", "sid", "fwd", "lend", "excl", "maxg"] + fc]
    if target == "surge":
        f["fwd"] = f["maxg"]
    o = M.walk_forward(f, feats=fc, verbose=False)[["date", "sid", "pred"]]
    if target == "score":
        o = M.smooth(o)
        o["pred"] = o.groupby("date")["pred"].rank(pct=True) * 100
    o.to_pickle(T + f"p13_{target}_{ver}.pkl")
    print(target, ver, len(o))


def hole():
    f = pd.read_pickle(T + "p13_feat.pkl")
    f = f[~f["excl"]]
    f["tg"] = f.groupby("date")["fwd"].rank(pct=True) - 0.5
    tr = f[f["fwd"].notna() & (f["lend"] <= "2026-12-04")]
    m = M._model().fit(tr[OLD], tr["tg"])
    te = f[f["date"] >= "2026-11-27"].copy()
    del f, tr
    for n, c in (("ok", OLD), ("hole", [HC.get(k, k) for k in OLD])):
        X = te[c].copy(); X.columns = OLD
        q = M.smooth(te[["date", "sid"]].assign(pred=m.predict(X)))
        te[n] = q["pred"].reindex(te.index)
        te[n] = te.groupby("date")[n].rank(pct=True) * 100
    rows = []
    for d, g in te[te["date"] >= "2026-12-04"].groupby("date"):
        a, b = set(g.nlargest(10, "ok")["sid"]), set(g.nlargest(10, "hole")["sid"])
        hi, hh = set(g[g["ok"] >= 80]["sid"]), set(g[g["hole"] >= 80]["sid"])
        rows.append({"date": d, "corr": float(g["ok"].corr(g["hole"])), "mean_abs": float((g["ok"] - g["hole"]).abs().mean()),
                     "max_abs": float((g["ok"] - g["hole"]).abs().max()), "top10_same": len(a & b), "hi_same": round(len(hi & hh) / len(hi), 3)})
    json.dump(rows, open(os.path.join(HERE, "reports", "p13_hole.json"), "w"), indent=1)
    te[["date", "sid", "ok", "hole"]].to_pickle(T + "p13_hole.pkl")
    print(pd.DataFrame(rows).round(3).to_string())


def evaluate():
    import p12_falling_knife as P
    P.DEV = T + "p13_all.pkl"
    lab = P.labels()
    f = pd.read_pickle(T + "p13_feat.pkl")[["date", "sid", "liq", "fwd", "vol20"]]
    for t in ("score", "surge"):
        for v in ("old", "new"):
            f = f.merge(pd.read_pickle(T + f"p13_{t}_{v}.pkl").rename(columns={"pred": f"{t}_{v}"}), on=["date", "sid"])
    res = {}
    # M3 a：IC（全部有分數的股票）
    z = f[(f["date"] <= END) & f["fwd"].notna()]
    ic = z.groupby("date")[["score_old", "score_new", "fwd"]].apply(lambda g: g.rank().corr().loc["fwd", ["score_old", "score_new"]])
    d = ic["score_new"] - ic["score_old"]
    res["M3_ic"] = {"old": float(ic["score_old"].mean()), "new": float(ic["score_new"].mean()), "diff": float(d.mean()),
                    "ci": P.boot(d.values, d.index.str[:7]), "years_better": int((d.groupby(d.index.str[:4]).mean() > 0).sum())}
    x = f[f["liq"] >= P.LIQ].merge(lab, on=["date", "sid"]).dropna(subset=["hold", "vol20"]).reset_index(drop=True)
    cost = M.COST_ROUND + 2 * np.where(x["liq"] >= 1e8, 0.001, 0.002)
    x["nh"], x["nt"], x["buy"] = x["hold"] - cost, x["tp"] - cost, x["gap"] < P.LIMIT
    full, x = x, x[x["date"] <= END].copy()
    dates = sorted(x["date"].unique())
    allhit = x["hit"].groupby(x["date"].str[:4]).mean()

    def top(col, ret, y=x, pool=None, asc=False):
        if pool:
            y = y.sort_values(["date", pool, "sid"], ascending=[True, False, True]).groupby("date").head(30)
        t = y.sort_values(["date", col, "sid"], ascending=[True, asc, True]).groupby("date").head(10)
        r = t[ret].where(t["buy"], 0.0).groupby(t["date"]).sum() / 10
        return t, r

    def summ(t, r):
        hy = t["hit"].groupby(t["date"].str[:4]).mean()
        return {"net": float(r.mean()), "hit": float(t["hit"].mean()), "hit_2x_years": int((hy >= 2 * allhit).sum()),
                "vol_median": float(t["vol20"].median()), **P.port(r, sorted(r.index))}

    def cmp(r1, r0):
        q = r1 - r0; yr = q.groupby(q.index.str[:4]).mean()
        return {"diff": float(q.mean()), "ci": P.boot(q.values, q.index.str[:7]), "years_better": int((yr > 0).sum()), "by_year": yr.round(4).to_dict()}
    so, sn = top("score_old", "nh"), top("score_new", "nh")
    uo, un = top("surge_old", "nt"), top("surge_new", "nt")
    A, B, C, D = summ(*so), summ(*sn), summ(*uo), summ(*un)
    res["M3"] = {"score_old": A, "score_new": B, "surge_old": C, "surge_new": D, "score_cmp": cmp(sn[1], so[1]), "surge_cmp": cmp(un[1], uo[1])}
    res["M3"]["pass"] = {"a": res["M3_ic"]["ci"][0] >= -0.010, "b": A["mdd_med"] - B["mdd_med"] <= 0.03,
                         "c": C["hit"] - D["hit"] <= 0.02 and D["hit_2x_years"] >= 7, "d": C["mdd_med"] - D["mdd_med"] <= 0.03}
    v = "new" if all(res["M3"]["pass"].values()) else "old"
    base = un if v == "new" else uo
    mix, low = top(f"score_{v}", "nt", pool=f"surge_{v}"), top("vol20", "nt", pool=f"surge_{v}", asc=True)
    onlyv = top("vol20", "nt")
    b, m, l = summ(*base), summ(*mix), summ(*low)
    c = cmp(mix[1], base[1])
    res["M8"] = {"version": v, "base": b, "mix": m, "lowvol_of_30": l, "cmp": c, "vs_lowvol": cmp(mix[1], low[1]),
                 "ref_only_vol": summ(*onlyv), "ref_surge_vs_only_vol": cmp(base[1], onlyv[1]),
                 "pass": {"1": c["diff"] >= 0.005 and c["ci"][0] > 0, "2": c["years_better"] >= 7,
                          "3": b["hit"] - m["hit"] <= 0.03 and b["mdd_med"] - m["mdd_med"] <= 0.03,
                          "4": m["cagr_med"] >= b["cagr_med"], "5": m["net"] > l["net"]}}
    late = full[full["date"] > END]
    res["ref_late"] = {"dates": [late["date"].min(), late["date"].max()], "surge": float(top(f"surge_{v}", "nt", late)[1].mean()),
                       "mix": float(top(f"score_{v}", "nt", late, pool=f"surge_{v}")[1].mean()), "all": float(late["nt"].mean())}
    json.dump(res, open(os.path.join(HERE, "reports", "p13_panel_tests.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item())
    print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()))


if __name__ == "__main__":
    {"load": load, "feat": feat, "train": train, "hole": hole, "eval": evaluate}[sys.argv[1]](*sys.argv[2:])

"""P12 的獨立重算＋補充（不改判定）。矩陣寫法，不呼叫 p12_falling_knife.py；報酬用 P10 另外算好的 r20。
  python research/p12_verify.py hist            → 重算 A 的接刀差距、兩個前 10 名單的差距，加上年線上／下、虧損分布（事後）
  python research/p12_verify.py live <raw 資料夾> <hist 資料夾> → 上線名單（2026-12-04 起）的接刀股和其他高分股（事後）"""
import glob, gzip, json, os, pickle, sys
import numpy as np, pandas as pd
T = os.environ.get("TW_TMP", "/tmp") + "/"
COST = 0.00585


def hist():
    with open(T + "tw_load_all.pkl", "rb") as fh:
        d = pickle.load(fh)[0]
    d = d[d["c"].notna() & d["sid"].str.match(r"^[1-9]\d{3}$") & (d["date"] >= "2016-06-01")][["sid", "date", "R"]].sort_values(["sid", "date"])
    g = d.groupby("sid")["R"]
    d["lr"] = np.log1p(d["R"].fillna(0))
    d["r60"] = np.expm1(d.groupby("sid")["lr"].rolling(60).sum().reset_index(level=0, drop=True))
    d["vol"] = d["R"].fillna(0).groupby(d["sid"]).rolling(20).std().reset_index(level=0, drop=True)
    x = pd.read_pickle(T + "p8_score.pkl").merge(pd.read_pickle(T + "p7_oos.pkl"), on=["date", "sid"])
    x = x[(x["liq"] >= 5e7) & (x["date"] <= "2026-10-31")].merge(d[["sid", "date", "r60", "vol"]], on=["date", "sid"])
    x = x.merge(pd.read_pickle(T + "p10_x.pkl")[["sid", "date", "gap", "r20"]], on=["date", "sid"]).dropna(subset=["r20", "r60", "vol"])
    x["net"] = x["r20"] - COST - np.where(x["liq"] >= 1e8, .002, .004)
    x["k"] = (x["r60"] <= -.25) & (x["vol"] >= .04)
    h = x[(x["score"] >= 80) & (x["gap"] < .095)].copy()
    h["base"] = h["date"].map(h[~h["k"]].groupby("date")["net"].mean())
    k = h[h["k"]].dropna(subset=["base"])
    print("A n", len(k), "knife", k["net"].mean(), "other", k["base"].mean(), "diff", (k["net"] - k["base"]).mean())
    print(((k["net"] - k["base"]).groupby(k["date"].str[:4]).mean()).round(4).to_dict())
    for c in ("score", "pred"):
        v = []
        for _, q in x.groupby("date"):
            r = q["net"].where(q["gap"] < .095, 0).values; s = q[c].values; n = q["k"].values
            a = np.argsort(-s)[:10]; b = np.argsort(-np.where(n, -1e9, s))[:10]
            v.append((r[a].mean(), r[b].mean()))
        v = np.array(v); print("top10 抱滿20天", c, v.mean(0), "diff", (v[:, 1] - v[:, 0]).mean())
    p = pd.DataFrame(json.load(open(T + "p11_data/price_TAIEX.json", encoding="utf-8"))).sort_values("date")
    print("加權指數", p["date"].min(), "最大單日變動", p["close"].pct_change().abs().max())  # 0050 有分割，不能直接算年線
    below = set(p["date"][p["close"] < p["close"].rolling(240).mean()])
    z = k["date"].isin(below)
    for n, q in (("年線下", k[z]), ("年線上", k[~z])):
        print(n, len(q), "knife", q["net"].mean(), "other", q["base"].mean(), "diff", (q["net"] - q["base"]).mean())
    o = h[~h["k"]]
    for n, q in (("接刀股", h[h["k"]]), ("其他高分股", o), ("其他高分股(同日)", o[o["date"].isin(set(k["date"]))])):
        print(n, len(q), "虧>10%", (q["net"] < -.1).mean(), "虧>20%", (q["net"] < -.2).mean(), "std", q["net"].std(), "q05/q95", q["net"].quantile([.05, .95]).tolist())
    m = k.groupby(k["date"].str[:7]).agg(n=("net", "size"), net=("net", "mean"), base=("base", "mean")).sort_values("n", ascending=False)
    print("集中度：前 5 個月占", m["n"].head(5).sum() / m["n"].sum()); print(m.head(10).round(3).to_string())


def live(B, hist_dir):
    # 2027-01-02 更正：每日小檔 official/ 的 12-03、12-07 少了一個市場，改用 hist 分支的完整行情（第二個參數）
    rows = []
    for m in ("tw", "tp"):
        for f in sorted(glob.glob(hist_dir + f"/{m}/2026-*.json.gz"))[-6:]:
            for d, r in json.loads(gzip.open(f).read())["days"].items():
                rows += [(s, d, v[0], v[3]) for s, v in r.items() if v[3] and len(s) == 4 and s[0] != "0"]
    P = pd.DataFrame(rows, columns=["s", "d", "o", "c"]); O = P.pivot(index="d", columns="s", values="o").astype(float); C = P.pivot(index="d", columns="s", values="c").astype(float)
    r60 = C / C.shift(60) - 1; vol = C.pct_change(fill_method=None).rolling(20).std(); last = C.ffill().iloc[-1]; days = list(C.index); res = []
    for f in sorted(glob.glob(B + "/log_m/*.json")):
        d = os.path.basename(f)[:-5]; i = days.index(d)
        if i + 1 >= len(days): continue
        L = pd.Series(json.load(open(f)), dtype=float); H = [s for s in L.index[L >= 80] if s in C]
        e = O.iloc[i + 1][H]; r = last[H] / e - 1 - COST; r = r[(e / C.iloc[i][H] - 1 < .095)].dropna()
        k = (r60.loc[d, r.index] <= -.25) & (vol.loc[d, r.index] >= .04)
        al = [s for s in L.index if s in C]; ea = O.iloc[i + 1][al]; ra = (last[al] / ea - 1 - COST)[(ea / C.iloc[i][al] - 1 < .095)]
        res.append((d, int(k.sum()), int((~k).sum()), r[k].mean(), r[~k].mean(), r.mean(), ra.mean()))
    R = pd.DataFrame(res, columns=["名單日", "接刀", "其他", "接刀報酬", "其他報酬", "全部高分股", "全部股票"]); print(days[-1]); print(R.round(4).to_string()); print(R.iloc[:, 1:].mean())


if __name__ == "__main__":
    hist() if sys.argv[1] == "hist" else live(*sys.argv[2:4])

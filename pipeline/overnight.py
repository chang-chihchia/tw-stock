"""盤前資料：美股（標普 500、那斯達克、費城半導體、VIX）、台積電 ADR、台指期夜盤。

台股收盤後，晚上真正會影響隔天開盤的是美股和台指期夜盤。這裡負責：
  update()   抓最新資料，存到 raw/overnight/（第一次會補 2015 年起的歷史）
  summary()  依「幾個市場同時大動」判斷等級，並回測過去同樣等級時台股隔天和 20 天後的表現

夜盤的日期依期交所的規則，算在「它所屬的交易日」：例如週三 15:00 開始的夜盤，算週四。
"""
import datetime
import html
import json
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "raw", "overnight")
US = {"GSPC": "^GSPC", "IXIC": "^IXIC", "SOX": "^SOX", "VIX": "^VIX", "TSM": "TSM"}
NAMES = {"GSPC": "標普 500", "IXIC": "那斯達克", "SOX": "費城半導體", "VIX": "恐慌指數 VIX", "TSM": "台積電 ADR", "TXN": "台指期夜盤"}
TZ = datetime.timezone(datetime.timedelta(hours=8))

# 大跌、大漲的門檻：同時有幾個成立，決定等級
DOWN = [("GSPC", -0.02, "標普 500 跌超過 2%"), ("SOX", -0.03, "費半跌超過 3%"), ("VIX", 0.25, "恐慌指數漲超過 25%"),
        ("TXN", -0.02, "台指期夜盤跌超過 2%"), ("TSM", -0.04, "台積電 ADR 跌超過 4%")]
UP = [("GSPC", 0.02, "標普 500 漲超過 2%"), ("SOX", 0.03, "費半漲超過 3%"), ("VIX", -0.15, "恐慌指數跌超過 15%"),
      ("TXN", 0.02, "台指期夜盤漲超過 2%"), ("TSM", 0.04, "台積電 ADR 漲超過 4%")]


def _get(url, tries=2):
    hdr = {"User-Agent": "Mozilla/5.0 (tw-stock personal research)"}
    tok = os.environ.get("FINMIND_TOKEN")
    if tok and "finmindtrade" in url:
        hdr["Authorization"] = "Bearer " + tok
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60) as r:
                return r.read().decode("utf-8", "ignore")
        except Exception as e:
            err = e
            time.sleep(3)
    raise err


def _fm(dataset, data_id, start, end=None):
    url = f"https://api.finmindtrade.com/api/v4/data?dataset={dataset}&data_id={urllib.request.quote(data_id)}&start_date={start}"
    if end:
        url += f"&end_date={end}"
    d = json.loads(_get(url))
    if d.get("status") != 200:
        raise RuntimeError(d.get("msg", "FinMind error"))
    return d.get("data", [])


def _load(name, default):
    p = os.path.join(DIR, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return default


def _save(name, obj):
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def update_us():
    for key, sym in US.items():
        rows = _load(f"us_{key}.json", [])
        start = (datetime.date.fromisoformat(rows[-1]["date"]) - datetime.timedelta(days=10)).isoformat() if rows else "2015-01-01"
        try:
            new = _fm("USStockPrice", sym, start)
        except Exception as e:
            print("overnight: US", key, e)
            continue
        m = {r["date"]: r for r in rows}
        for r in new:
            m[r["date"]] = {"date": r["date"], "close": float(r["Close"])}
        _save(f"us_{key}.json", [m[d] for d in sorted(m)])


def taifex_night(day):
    """期交所「盤後交易時段」行情：day 是夜盤所屬的交易日。回傳近月台指期 (收盤, 漲跌%)"""
    url = ("https://www.taifex.com.tw/cht/3/futDailyMarketReport?queryType=2&marketCode=1&commodity_id=TX&queryDate="
           + day.strftime("%Y/%m/%d"))
    s = _get(url)
    i = s.find("盤後交易時段行情表")
    if i < 0:
        return None
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", s[i:i + 30000], re.S):
        c = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        if len(c) >= 8 and c[0] == "TX" and re.fullmatch(r"\d{6}", c[1]):
            close, pct = c[5].replace(",", ""), c[7].replace("▲", "").replace("▼", "-").replace("%", "").replace(",", "")
            if not close or close == "-":
                return None
            return float(close), float(pct) / 100
    return None


def update_night():
    night = _load("night.json", {})
    if not night:                                   # 第一次：用 FinMind 補 2017 年起的夜盤
        for y in range(2017, datetime.date.today().year + 1):
            try:
                rows = _fm("TaiwanFuturesDaily", "TX", f"{y}-01-01", f"{y}-12-31")
            except Exception as e:
                print("overnight: night backfill", y, e)
                break
            df = pd.DataFrame(rows)
            if df.empty:
                continue
            df = df[(df["trading_session"] == "after_market") & (df["contract_date"].astype(str).str.len() == 6)]
            df = df.sort_values(["date", "contract_date"]).groupby("date").head(1)
            for _, r in df.iterrows():
                if r["close"] > 0:
                    night[r["date"]] = {"close": float(r["close"]), "pct": float(r["spread_per"]) / 100}
            time.sleep(1)
    today = datetime.datetime.now(TZ).date()
    for k in range(0, 8):                           # 最近幾個交易日：用期交所官網補
        d = today - datetime.timedelta(days=k)
        if d.weekday() >= 5 or d.isoformat() in night:
            continue
        try:
            r = taifex_night(d)
        except Exception as e:
            print("overnight: taifex", d, e)
            r = None
        if r:
            night[d.isoformat()] = {"close": r[0], "pct": r[1]}
    _save("night.json", dict(sorted(night.items())))


def update():
    try:
        update_us()
    except Exception as e:
        print("overnight: us failed", e)
    try:
        update_night()
    except Exception as e:
        print("overnight: night failed", e)


def _next_trading_day(now):
    d = now.date()
    if now.hour >= 14 or d.weekday() >= 5:          # 收盤後或週末：看下一個交易日
        d += datetime.timedelta(days=1)
    import tcal
    cl = tcal.closed()
    while not tcal.is_open(d.isoformat(), cl):
        d += datetime.timedelta(days=1)
    return d


def _frame(taiex):
    """每個台股交易日 D，配上 D 之前最後一個美股交易日的漲跌，以及屬於 D 的夜盤"""
    us = None
    for key in US:
        rows = _load(f"us_{key}.json", [])
        if not rows:
            return None
        s = pd.DataFrame(rows).set_index("date")["close"].astype(float)
        s = s.pct_change().rename(key)
        us = s.to_frame() if us is None else us.join(s, how="outer")
    us = us.sort_index()
    night = _load("night.json", {})
    tw = pd.DataFrame(taiex)[["date", "open", "close"]]
    tw = tw[tw["close"] > 0].sort_values("date").reset_index(drop=True)
    tw["prev"] = tw["close"].shift(1)
    tw["gap"] = tw["open"] / tw["prev"] - 1
    tw["day"] = tw["close"] / tw["prev"] - 1
    tw["intraday"] = tw["close"] / tw["open"] - 1
    tw["f20"] = tw["close"].shift(-20) / tw["open"] - 1
    tw["k"] = pd.to_datetime(tw["date"]) - pd.Timedelta(days=1)
    u = us.reset_index().rename(columns={"index": "date"})
    u["k"] = pd.to_datetime(u["date"])
    tw = pd.merge_asof(tw, u.drop(columns="date").sort_values("k"), on="k", direction="backward")
    tw["TXN"] = tw["date"].map(lambda d: night.get(d, {}).get("pct"))
    return tw, us, night


def _level(v):
    def hit(k, th):
        x = v.get(k)
        return x is not None and not pd.isna(x) and (x <= th if th < 0 else x >= th)
    dn = [t for k, th, t in DOWN if hit(k, th)]
    up = [t for k, th, t in UP if hit(k, th)]
    n, sig, dr = (len(dn), dn, -1) if len(dn) >= len(up) else (len(up), up, 1)
    if n == 0:
        return "normal", 0, []
    return ("major" if n >= 3 else "big" if n == 2 else "watch"), dr, sig


def summary(taiex):
    f = _frame(taiex)
    if f is None:
        return None
    tw, us, night = f
    hist = tw[tw["date"] >= "2017-06-01"].dropna(subset=["GSPC", "SOX", "VIX"]).copy()
    lv = [_level(r) for r in hist[["GSPC", "SOX", "VIX", "TSM", "TXN"]].to_dict("records")]
    hist["lv"] = [f"{a}{'' if a == 'normal' else ('_dn' if d < 0 else '_up')}" for a, d, _ in lv]
    stats = {}
    for k, g in hist.groupby("lv"):
        g20 = g["f20"].dropna()
        stats[k] = {"n": int(len(g)), "gap": float(g["gap"].mean()), "day": float(g["day"].mean()),
                    "intraday": float(g["intraday"].mean()), "up_after_open": float((g["intraday"] > 0).mean()),
                    "f20": float(g20.mean()) if len(g20) else None, "f20_win": float((g20 > 0).mean()) if len(g20) else None}
    now = datetime.datetime.now(TZ)
    for_date = _next_trading_day(now).isoformat()
    last_us = us.dropna(subset=["GSPC"]).index[-1]
    vals = {k: (None if pd.isna(us.loc[last_us, k]) else float(us.loc[last_us, k])) for k in US}
    nt = night.get(for_date)
    vals["TXN"] = nt["pct"] if nt else None
    level, dr, sig = _level(vals)
    lk = f"{level}{'' if level == 'normal' else ('_dn' if dr < 0 else '_up')}"
    ref = min(datetime.date.fromisoformat(for_date), now.date() + datetime.timedelta(days=1))   # 連假時下個交易日很遠，美股新不新要看今天
    age = (ref - datetime.date.fromisoformat(last_us)).days
    exp = ref - datetime.timedelta(days=1)
    while exp.weekday() >= 5:
        exp -= datetime.timedelta(days=1)
    us_late = last_us < exp.isoformat()             # 美股最新一天還沒進來（資料源比較慢）
    return {"for_date": for_date, "us_date": last_us, "night_date": for_date if nt else None, "vals": vals, "names": NAMES,
            "level": level, "dir": dr, "key": lk, "signals": sig, "stats": stats, "stale": age > 4, "us_late": us_late,
            "updated": now.strftime("%Y-%m-%d %H:%M"), "since": str(hist["date"].min())[:4]}


if __name__ == "__main__":
    update()

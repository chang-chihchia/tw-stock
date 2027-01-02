"""官方資料：證交所「每日收盤行情」＋櫃買中心「上櫃股票行情」，一天各一次請求，存成每日快照拿來交叉比對"""
import datetime, json, os, sys, time, urllib.request

import tcal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFF = os.path.join(ROOT, "raw", "official")
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def snapshot(d):
    """回傳 {代號: [開, 高, 低, 收, 成交股數]}；非交易日回傳空 dict"""
    out = {}
    tw = _get(f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={d:%Y%m%d}&type=ALLBUT0999&response=json")
    if tw.get("stat") == "OK":
        for t in tw.get("tables", []):
            f = t.get("fields") or []
            if "證券代號" in f and "收盤價" in f:
                ix = {k: f.index(k) for k in ("證券代號", "開盤價", "最高價", "最低價", "收盤價", "成交股數")}
                for r in t["data"]:
                    v = [_num(r[ix[k]]) for k in ("開盤價", "最高價", "最低價", "收盤價", "成交股數")]
                    if None not in v:
                        out[r[ix["證券代號"]].strip()] = v
    time.sleep(3)
    tp = _get(f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={d:%Y/%m/%d}&response=json")
    if str(tp.get("date")) == f"{d:%Y%m%d}":
        for t in tp.get("tables", []):
            f = t.get("fields") or []
            if "代號" in f and "收盤" in f:
                ix = {k: f.index(k) for k in ("代號", "開盤", "最高", "最低", "收盤", "成交股數")}
                for r in t["data"]:
                    v = [_num(r[ix[k]]) for k in ("開盤", "最高", "最低", "收盤", "成交股數")]
                    if None not in v:
                        out[r[ix["代號"]].strip()] = v
    time.sleep(3)
    return out


def save(d, snap, sub=""):
    folder = OFF + sub
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{d:%Y-%m-%d}.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, separators=(",", ":"))


def per_snapshot(d):
    """{代號: [本益比, 股價淨值比, 殖利率%]}：證交所 BWIBBU_d ＋ 櫃買中心 本益比"""
    out = {}
    tw = _get(f"https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU_d?date={d:%Y%m%d}&selectType=ALL&response=json")
    if tw.get("stat") == "OK":
        f = tw["fields"]
        ix = {k: f.index(k) for k in ("證券代號", "本益比", "股價淨值比", "殖利率(%)")}
        for r in tw["data"]:
            out[str(r[ix["證券代號"]]).strip()] = [_num(r[ix["本益比"]]) or 0.0, _num(r[ix["股價淨值比"]]) or 0.0, _num(r[ix["殖利率(%)"]]) or 0.0]
    time.sleep(3)
    tp = _get(f"https://www.tpex.org.tw/www/zh-tw/afterTrading/peQryDate?date={d:%Y/%m/%d}&response=json")
    if str(tp.get("date")) == f"{d:%Y%m%d}" and tp.get("tables"):
        t = tp["tables"][0]
        f = t["fields"]
        ix = {k: f.index(k) for k in ("股票代號", "本益比", "股價淨值比", "殖利率(%)")}
        for r in t["data"]:
            out[str(r[ix["股票代號"]]).strip()] = [_num(r[ix["本益比"]]) or 0.0, _num(r[ix["股價淨值比"]]) or 0.0, _num(r[ix["殖利率(%)"]]) or 0.0]
    time.sleep(3)
    return out


def inst_snapshot(d):
    """{代號: [外資買賣超股數, 投信, 自營商]}：證交所 T86 ＋ 櫃買中心 三大法人"""
    out = {}
    tw = _get(f"https://www.twse.com.tw/rwd/zh/fund/T86?date={d:%Y%m%d}&selectType=ALLBUT0999&response=json")
    if tw.get("stat") == "OK":
        for r in tw["data"]:
            v = [_num(x) or 0.0 for x in r]
            out[str(r[0]).strip()] = [v[4] + v[7], v[10], v[11]]
    time.sleep(3)
    tp = _get(f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={d:%Y/%m/%d}&response=json")
    if str(tp.get("date")) == f"{d:%Y%m%d}" and tp.get("tables"):
        for r in tp["tables"][0]["data"]:
            v = [_num(x) or 0.0 for x in r]
            out[str(r[0]).strip()] = [v[10], v[13], v[22]]
    time.sleep(3)
    return out


# 一定每天都有資料的大型股，用來判斷「這個市場的資料有沒有進來」（任一檔有就算有，避免剛好停牌）
SENTINEL = (("上市", ("2330", "2317", "2454", "2412", "1301")), ("上櫃", ("6488", "8069", "5347", "5483", "3105")))


def missing_markets(snap):
    return [n for n, ids in SENTINEL if not any(s in snap for s in ids)]


def update(days_back=7, keep=90, refill=6):
    """補最近幾天還沒抓的快照（收盤行情、本益比、法人買賣超）；只保留最近 keep 天。
    只進來一個市場的快照先留著用，但不算完整，之後每次執行都再補（2026-12-03、12-07 就是這樣少了一個市場）；
    每次最多補 refill 個舊的日子，避免拖太久"""
    today = datetime.date.today()
    try:
        tcal.update(_get)
    except Exception as e:
        print("holidays fail (沿用上次的休市日)", e, file=sys.stderr)
    priced = set()
    for sub, fn in (("", snapshot), ("_per", per_snapshot), ("_inst", inst_snapshot)):
        folder = OFF + sub
        os.makedirs(folder, exist_ok=True)
        have, part = set(), set()
        for x in os.listdir(folder):
            with open(os.path.join(folder, x), encoding="utf-8") as f:
                (part if missing_markets(json.load(f)) else have).add(x[:-5])
        recent = [(today - datetime.timedelta(days=k)).isoformat() for k in range(days_back, -1, -1)]
        recent = [x for x in recent if datetime.date.fromisoformat(x).weekday() < 5 and x not in have]
        # 行情有開市、這裡卻沒有（或只有一個市場）的舊日子
        older = sorted(x for x in (part | (priced - have)) if x < min(recent, default=today.isoformat()) and x not in recent)[-refill:]
        for x in older + recent:
            d = datetime.date.fromisoformat(x)
            try:
                s = fn(d)
            except Exception as e:  # 官方網站暫時連不上：不中斷，下次再補
                print("official fail", sub, d, e, file=sys.stderr)
                continue
            if s:
                gone = missing_markets(s)
                if x in part and gone:                      # 還是只有一個市場：保留原本的
                    print(f"::warning::官方快照{sub or '_price'} {d} 還缺{'、'.join(gone)}")
                    continue
                save(d, s, sub)
                print("official", sub or "_price", d, len(s), f"（缺{'、'.join(gone)}，下次再補）" if gone else "")
        files = sorted(os.listdir(folder))
        for x in files[:-keep]:
            os.remove(os.path.join(folder, x))
        if not sub:
            priced = set(x[:-5] for x in files[-keep:])


if __name__ == "__main__":
    update(int(sys.argv[1]) if len(sys.argv) > 1 else 7)

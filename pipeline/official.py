"""官方資料：證交所「每日收盤行情」＋櫃買中心「上櫃股票行情」，一天各一次請求，存成每日快照拿來交叉比對"""
import datetime, json, os, sys, time, urllib.request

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


def save(d, snap):
    os.makedirs(OFF, exist_ok=True)
    with open(os.path.join(OFF, f"{d:%Y-%m-%d}.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, separators=(",", ":"))


def update(days_back=7, keep=90):
    """補最近幾天還沒抓的快照；只保留最近 keep 天"""
    os.makedirs(OFF, exist_ok=True)
    have = set(x[:-5] for x in os.listdir(OFF))
    today = datetime.date.today()
    for k in range(days_back, -1, -1):
        d = today - datetime.timedelta(days=k)
        if d.weekday() >= 5 or d.isoformat() in have:
            continue
        try:
            s = snapshot(d)
        except Exception as e:  # 官方網站暫時連不上：不中斷，檢核頁會顯示比對天數變少
            print("official fail", d, e, file=sys.stderr)
            continue
        if s:
            save(d, s)
            print("official", d, len(s))
    files = sorted(os.listdir(OFF))
    for x in files[:-keep]:
        os.remove(os.path.join(OFF, x))


if __name__ == "__main__":
    update(int(sys.argv[1]) if len(sys.argv) > 1 else 7)

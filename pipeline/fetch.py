"""抓資料：歷史資料存在 raw/（GitHub Actions 用 data 分支保存），每晚只補新的。
免費資料源有每小時次數上限：碰到上限就停，下次執行接著補。"""
import json, time, os, sys, datetime, urllib.request, urllib.error, urllib.parse, zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "raw")

# 自選股：使用者三竹的「AI/CPO」「台股」兩組（排除興櫃與期貨）。產業分組在 engine 裡依產業分類自動排
WATCH = ["TAIEX",
         "3363", "3163", "4977", "4979", "3450", "3081", "4991", "6442", "3481", "3037", "4958", "00981A", "00403A",
         "2327", "6213", "2324", "2303", "8358", "3264", "6190", "3701", "8046", "3105", "3189", "6515", "8074",
         "8064", "5289", "8996", "8299", "5347", "6239", "3532", "3374", "3017", "00993A", "3443", "6415", "1560",
         "2356", "2492", "2911", "3026", "3231", "4967", "2368", "3491", "7769", "2383",
         "2330", "0050", "00662", "006208", "00646", "00631L", "2454", "2308", "2344", "2337", "2408", "6147",
         "1785", "2409", "6640", "6643", "2412", "2603", "2382", "2537", "1513", "6919", "6446", "5443", "2002",
         "6789", "6443", "6770", "2338", "6187", "6830", "2345", "4960", "2485", "3049", "4919", "2369", "5244",
         "1303", "1326", "3583", "3714", "1449", "1802", "7772", "3693"]
INDEX = {"TAIEX"}
ETF = {"00981A", "00403A", "00993A", "0050", "00662", "006208", "00646", "00631L"}
LEVERAGED = {"00631L"}
# 統計母體：自選股（不含 ETF、指數）＋其他大型上市股，讓型態統計樣本夠多
EXTRA = ["2317", "2881", "1301", "2313", "2376", "2379", "3711", "2882", "2891", "2886", "1216", "1101", "2609",
         "3045", "2884", "2357", "2395", "3008", "2207", "2892", "5880", "2880", "2885", "2912", "4904", "2615",
         "6505", "2301", "4938", "2474", "2801", "9910"]
START = "2014-01-01"


class LimitHit(Exception):
    pass


calls = 0


def get(url, tries=3):
    global calls
    for i in range(tries):
        try:
            calls += 1
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if e.code in (402, 429) or "limit" in body.lower() or "upper" in body.lower():
                raise LimitHit(body[:200])
            print("  retry", i, e.code, body[:120], file=sys.stderr)
        except Exception as e:
            print("  retry", i, e, file=sys.stderr)
        time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def finmind(dataset, sid=None, start=START):
    q = {"dataset": dataset, "start_date": start}
    if sid:
        q["data_id"] = sid
    tok = os.environ.get("FINMIND_TOKEN")
    if tok:
        q["token"] = tok
    d = get("https://api.finmindtrade.com/api/v4/data?" + urllib.parse.urlencode(q))
    if d.get("status") != 200:
        msg = str(d.get("msg"))
        if "limit" in msg.lower() or "upper" in msg.lower() or d.get("status") in (402, 429):
            raise LimitHit(msg)
        raise RuntimeError(f"{dataset} {sid}: {msg}")
    time.sleep(0.4)
    return d["data"]


def path(name):
    return os.path.join(DATA, name)


def load(name, default=None):
    try:
        with open(path(name), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def save(name, obj):
    with open(path(name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def merge_by_date(old, new):
    m = {r["date"]: r for r in old}
    for r in new:
        m[r["date"]] = r
    return [m[k] for k in sorted(m)]


def incr(name, dataset, sid, back_days=10):
    """有舊資料就從最後日期往前 back_days 天開始補（蓋掉可能被修正的資料）"""
    old = load(name)
    if old:
        last = datetime.date.fromisoformat(old[-1]["date"])
        new = finmind(dataset, sid, (last - datetime.timedelta(days=back_days)).isoformat())
        save(name, merge_by_date(old, new))
    else:
        save(name, finmind(dataset, sid))


def symbols():
    return list(dict.fromkeys(WATCH + EXTRA))


def needs_fund(s):
    return s not in ETF and s not in INDEX


def inst_full(s):
    """法人買賣超歷史（只在第一次抓；之後每天用官方快照）：存成 [日期, 外資, 投信, 自營商]"""
    rows = finmind("TaiwanStockInstitutionalInvestorsBuySell", s)
    agg = {}
    for r in rows:
        a = agg.setdefault(r["date"], [0.0, 0.0, 0.0])
        net = float(r["buy"]) - float(r["sell"])
        k = 0 if r["name"].startswith("Foreign") else 1 if r["name"] == "Investment_Trust" else 2
        a[k] += net
    save(f"inst_{s}.json", [[d] + agg[d] for d in sorted(agg)])


def main():
    os.makedirs(DATA, exist_ok=True)
    today = datetime.date.today()
    status = {"date": today.isoformat(), "done": [], "pending": [], "limit": None}
    try:                                     # 盤前資料（美股、費半、VIX、台積電 ADR、台指期夜盤）：次數很少，先抓
        import overnight
        overnight.update()
    except Exception as e:
        print("overnight update failed", e)
    try:
        info = load("info.json")
        if not info or (today.weekday() == 0) or not os.path.exists(path("info.json")):
            save("info.json", get("https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo"))
        for s in symbols():
            incr(f"price_{s}.json", "TaiwanStockPrice", s)
            if s not in INDEX:
                # 除權息結果：沒有就抓全部；之後每檔大約每 5 天更新一次，分散次數
                if not os.path.exists(path(f"div_{s}.json")) or (zlib.crc32(s.encode()) + today.toordinal()) % 5 == 0:
                    save(f"div_{s}.json", finmind("TaiwanStockDividendResult", s))
            if needs_fund(s):
                # 本益比、法人：歷史只抓一次，之後每天用官方全市場快照補（不佔次數）
                if not os.path.exists(path(f"per_{s}.json")):
                    save(f"per_{s}.json", finmind("TaiwanStockPER", s))
                if not os.path.exists(path(f"inst_{s}.json")):
                    inst_full(s)
                rev = load(f"rev_{s}.json")
                want = (today.replace(day=1) - datetime.timedelta(days=1))  # 上個月
                if not rev:
                    save(f"rev_{s}.json", finmind("TaiwanStockMonthRevenue", s, "2012-01-01"))
                elif today.day >= 5 and (rev[-1]["revenue_year"], rev[-1]["revenue_month"]) < (want.year, want.month):
                    new = finmind("TaiwanStockMonthRevenue", s, (today - datetime.timedelta(days=75)).isoformat())
                    keyed = {(r["revenue_year"], r["revenue_month"]): r for r in rev + new}
                    save(f"rev_{s}.json", [keyed[k] for k in sorted(keyed)])
            status["done"].append(s)
    except LimitHit as e:
        status["limit"] = str(e)
        print("資料源次數到上限，下次執行再補：", e, file=sys.stderr)
    status["pending"] = [s for s in symbols() if s not in status["done"]]
    save("fetch_status.json", status)
    print(f"finmind calls {calls}, done {len(status['done'])}, pending {len(status['pending'])}")
    # 全市場（hist 分支）：補最近缺的官方行情、法人、本益比、月營收，推回 GitHub
    try:
        import market
        market.update_hist()
    except Exception as e:
        print("全市場資料更新失敗（網站改用自選股模型）：", e, file=sys.stderr)
    # 先跑一次分析，讓今天的「判斷紀錄」寫進 raw/log，跟著歷史資料一起存回 data 分支
    try:
        import engine
        engine.main()
    except Exception as e:
        print("分析失敗（不影響資料保存）：", e, file=sys.stderr)


if __name__ == "__main__":
    main()

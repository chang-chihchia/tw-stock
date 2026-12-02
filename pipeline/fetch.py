"""第一版資料抓取：FinMind 歷史資料（第三方彙整）+ 證交所官方資料（交叉比對用）"""
import json, time, os, sys, datetime, urllib.request, urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "raw")
os.makedirs(DATA, exist_ok=True)

WATCH = {"2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2308": "台達電", "2382": "廣達",
         "2412": "中華電", "2881": "富邦金", "2603": "長榮", "2002": "中鋼", "1301": "台塑",
         "2344": "華邦電", "2409": "友達", "3231": "緯創", "3037": "欣興", "3481": "群創",
         "0050": "元大台灣50", "006208": "富邦台50",
         "2313": "華通", "3017": "奇鋐", "2376": "技嘉", "2356": "英業達",
         "2345": "智邦", "2379": "瑞昱", "3711": "日月光投控",
         "2882": "國泰金", "2891": "中信金", "2886": "兆豐金",
         "1216": "統一", "1101": "台泥", "2609": "陽明", "3045": "台灣大"}
ETF = {"0050", "006208"}
# 統計母體：自選股（不含 ETF）+ 其他大型上市股，讓型態統計樣本夠多
EXTRA = ["2884", "2303", "2357", "2395", "3008", "2207", "1303", "2327", "3034", "2892", "5880",
         "2880", "2885", "2912", "4904", "2615", "1326", "6505", "2301", "2408", "4938", "2474",
         "2801", "9910"]
START = "2014-01-01"


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print("  retry", i, e, file=sys.stderr)
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def finmind(dataset, sid, start=START):
    q = urllib.parse.urlencode({"dataset": dataset, "data_id": sid, "start_date": start})
    d = get("https://api.finmindtrade.com/api/v4/data?" + q)
    if d.get("status") != 200:
        raise RuntimeError(f"{dataset} {sid}: {d.get('msg')}")
    return d["data"]


def save(name, obj):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    sids = list(WATCH) + EXTRA
    if which in ("all", "price"):
        for s in sids:
            if os.path.exists(os.path.join(DATA, f"price_{s}.json")):
                continue
            print("price", s)
            save(f"price_{s}.json", finmind("TaiwanStockPrice", s))
            save(f"div_{s}.json", finmind("TaiwanStockDividendResult", s))
            time.sleep(0.6)
    if which in ("all", "fund"):
        for s in WATCH:
            if s in ETF or os.path.exists(os.path.join(DATA, f"per_{s}.json")):
                continue
            print("fund", s)
            save(f"per_{s}.json", finmind("TaiwanStockPER", s))
            save(f"rev_{s}.json", finmind("TaiwanStockMonthRevenue", s, "2012-01-01"))
            time.sleep(0.6)
    if which in ("all", "info"):
        save("info.json", get("https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo"))
    if which in ("all", "twse"):
        # 官方來源：證交所個股日成交資訊，最近 3 個月，用來交叉比對
        t = datetime.date.today()
        months = []
        for k in range(3, -1, -1):
            y, m = t.year, t.month - k
            while m <= 0:
                y, m = y - 1, m + 12
            months.append(f"{y}{m:02d}01")
        for s in WATCH:
            out = []
            for m in months:
                try:
                    d = get(f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?date={m}&stockNo={s}&response=json", tries=2)
                    if d.get("stat") == "OK":
                        out += d["data"]
                except Exception as e:  # 官方來源連不上時不中斷，檢核頁會標示
                    print("  twse fail", s, m, e, file=sys.stderr)
                time.sleep(2.5)  # 證交所限流，放慢
            print("twse", s, len(out))
            save(f"twse_{s}.json", out)

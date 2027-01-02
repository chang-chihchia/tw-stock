"""研究用（P0-2）：2014 年起，證交所／櫃買中心「每天全部股票」的官方收盤行情，加上除權息、減資等公司行為表。

用途：建立「當時真的存在、真的有在交易」的全市場股票池，並用官方漲跌價差驗證還原價。
只在 GitHub Actions 跑（證交所擋雲端以外的連線），結果存在 hist 分支，不影響每日更新。

  python pipeline/history.py tw|tp [--budget 分鐘] [--start 2014-01-01] [--test 2014-12-01,2020-06-01]

存檔：hist/<市場>/YYYY-MM.json.gz
  {"days": {日期: {代號: 欄位}}, "closed": [休市日], "names": {代號: 名稱}, "events": [公司行為原始列], "ev_fields": [...]}
  tw 欄位：[開, 高, 低, 收, 成交股數, 成交金額, 漲跌價差(帶正負號；"X" 不比價時為 null)]
  tp 欄位：[開, 高, 低, 收, 成交股數, 成交金額, 漲跌(帶正負號), 發行股數, 次日參考價]
  沒有成交的日子開高低收為 null（仍保留，算流動性要用）。
"""
import datetime
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST = os.path.join(ROOT, "hist")
UA = {"User-Agent": "Mozilla/5.0 (research; personal use)"}
KEEP = re.compile(r"^(\d{4}|00\d{2,4}[A-Z]?)$")   # 普通股（4 碼）＋ ETF（00 開頭）；排除權證、特別股、債券
SLEEP = 3.2


def _get(url):
    """官方網站限速：每次請求後等 3 秒；被擋（回傳安全性頁面）時等久一點再試"""
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                txt = r.read().decode("utf-8", "replace")
            time.sleep(SLEEP)
            if txt.lstrip().startswith("<"):
                raise ValueError("html (blocked?)")
            return json.loads(txt)
        except (OSError, ValueError, json.JSONDecodeError) as e:   # OSError 包含連線被重設、逾時、URLError
            wait = 30 * (k + 1)
            print(f"  retry {k+1} in {wait}s: {e} {url[:90]}", flush=True)
            time.sleep(wait)
    raise RuntimeError("give up " + url)


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def _sign(s):
    s = str(s)
    if "X" in s:
        return None
    return -1.0 if "-" in s else 1.0


def fetch_tw(d):
    """證交所每日收盤行情（全部，不含權證）；休市回傳 None"""
    j = _get(f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={d:%Y%m%d}&type=ALLBUT0999&response=json")
    if j.get("stat") != "OK":
        return None, None, None
    for t in j.get("tables", []):
        f = t.get("fields") or []
        if "證券代號" in f and "收盤價" in f and "漲跌價差" in f:
            ix = {k: f.index(k) for k in ("證券代號", "證券名稱", "開盤價", "最高價", "最低價", "收盤價", "成交股數", "成交金額", "漲跌(+/-)", "漲跌價差")}
            rows, names = {}, {}
            for r in t["data"]:
                c = str(r[ix["證券代號"]]).strip()
                if not KEEP.match(c):
                    continue
                sg, df = _sign(r[ix["漲跌(+/-)"]]), _num(r[ix["漲跌價差"]])
                rows[c] = [_num(r[ix[k]]) for k in ("開盤價", "最高價", "最低價", "收盤價", "成交股數", "成交金額")] + \
                          [None if sg is None or df is None else sg * df]
                names[c] = str(r[ix["證券名稱"]]).strip()
            return rows, names, f
    return {}, {}, [t.get("fields") for t in j.get("tables", [])]


def fetch_tp(d):
    """櫃買中心上櫃股票行情；休市回傳 None"""
    j = _get(f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={d:%Y/%m/%d}&response=json")
    if str(j.get("date")) != f"{d:%Y%m%d}" or not j.get("tables") or not j["tables"][0].get("data"):
        return None, None, None
    t = j["tables"][0]
    f = [x.replace(" ", "") for x in t["fields"]]
    need = ("代號", "名稱", "開盤", "最高", "最低", "收盤", "成交股數", "成交金額(元)", "漲跌", "發行股數", "次日參考價")
    ix = {k: f.index(k) for k in need}
    rows, names = {}, {}
    for r in t["data"]:
        c = str(r[ix["代號"]]).strip()
        if not KEEP.match(c):
            continue
        rows[c] = [_num(r[ix[k]]) for k in ("開盤", "最高", "最低", "收盤", "成交股數", "成交金額(元)", "漲跌", "發行股數", "次日參考價")]
        names[c] = str(r[ix["名稱"]]).strip()
    return rows, names, f


def events_tw(y, m):
    """證交所：除權除息計算結果表（TWT49U）＋減資恢復買賣參考價（TWTAUU），一個月一次"""
    a, b = datetime.date(y, m, 1), (datetime.date(y + (m == 12), m % 12 + 1, 1) - datetime.timedelta(days=1))
    out, fields = [], {}
    for name, url in (("ex", f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate={a:%Y%m%d}&endDate={b:%Y%m%d}&response=json"),
                      ("cut", f"https://www.twse.com.tw/rwd/zh/reducation/TWTAUU?startDate={a:%Y%m%d}&endDate={b:%Y%m%d}&response=json")):
        try:
            j = _get(url)
        except RuntimeError as e:
            print("  events fail", name, e, flush=True)
            continue
        fields[name] = j.get("fields")
        for r in j.get("data", []) or []:
            out.append([name] + [str(x).strip() for x in r])
    return out, fields


def events_tp(y, m):
    """櫃買中心：除權息（含現金增資認購資料）"""
    a, b = datetime.date(y, m, 1), (datetime.date(y + (m == 12), m % 12 + 1, 1) - datetime.timedelta(days=1))
    out, fields = [], {}
    try:
        j = _get(f"https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate={a:%Y/%m/%d}&endDate={b:%Y/%m/%d}&response=json")
        t = (j.get("tables") or [{}])[0]
        fields["ex"] = t.get("fields")
        for r in t.get("data", []) or []:
            out.append(["ex"] + [str(x).strip() for x in r])
    except RuntimeError as e:
        print("  events fail", e, flush=True)
    return out, fields


# ---------------------------------------------------------------- 法人、估值（每天）、月營收（每月）
def _pick(f, inc, exc=()):
    """欄位名稱各年份不太一樣：找第一個包含 inc 全部字、不含 exc 任何字的欄位"""
    for i, x in enumerate(f):
        if all(k in x for k in inc) and not any(k in x for k in exc):
            return i
    return None


def _table(j, need):
    if "tables" in j:
        for t in j["tables"]:
            f = [str(x).replace(" ", "") for x in (t.get("fields") or [])]
            if any(need in x for x in f) and t.get("data"):
                return f, t["data"]
    if j.get("fields") and j.get("data"):
        return [str(x).replace(" ", "") for x in j["fields"]], j["data"]
    return None, None


def _inst_rows(f, data, code_key):
    ic = _pick(f, (code_key,))
    if sum(x == "買賣超股數" for x in f) >= 5 and len(f) == 24:
        # 櫃買新版（約 2018 年後）：欄位名稱只有「買進／賣出／買賣超」，依位置：外資(不含自營) 2-4、外資自營 5-7、外資合計 8-10、
        # 投信 11-13、自營(自行) 14-16、自營(避險) 17-19、自營合計 20-22、三大法人合計 23（已驗證：4+7=10、16+19=22、10+13+22=23）
        return {str(r[ic]).strip(): [_num(r[4]), _num(r[13]), _num(r[22])] for r in data if KEEP.match(str(r[ic]).strip())}
    fo = next((i for i, x in enumerate(f) if x.startswith(("外陸資買賣超股數", "外資買賣超股數", "外資及陸資淨買股數"))), None)
    tr = _pick(f, ("投信", "買賣超")) or _pick(f, ("投信", "淨買"))
    de = _pick(f, ("自營商", "買賣超"), ("外資自營商", "自行", "避險")) or _pick(f, ("自營", "淨買"), ("自行", "避險"))
    if None in (ic, fo, tr):
        return {}
    rows = {}
    for r in data:
        c = str(r[ic]).strip()
        if KEEP.match(c):
            rows[c] = [_num(r[fo]), _num(r[tr]), _num(r[de]) if de is not None else None]
    return rows


def fetch_tw_inst(d):
    """證交所三大法人買賣超日報（T86）：[外資, 投信, 自營商] 買賣超股數"""
    j = _get(f"https://www.twse.com.tw/rwd/zh/fund/T86?date={d:%Y%m%d}&selectType=ALLBUT0999&response=json")
    if j.get("stat") != "OK":
        return None, None, None
    f, data = _table(j, "證券代號")
    return (_inst_rows(f, data, "證券代號") if f else {}), {}, f


def fetch_tp_inst(d):
    j = _get(f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={d:%Y/%m/%d}&response=json")
    f, data = _table(j, "代號")
    if not f:
        return None, None, None
    return _inst_rows(f, data, "代號"), {}, f


def _pe_rows(f, data, code_key):
    ic, pe, dy, pb = _pick(f, (code_key,)), _pick(f, ("本益比",)), _pick(f, ("殖利率",)), _pick(f, ("淨值比",))
    rows = {}
    for r in data:
        c = str(r[ic]).strip()
        if KEEP.match(c):
            rows[c] = [_num(r[pe]) if pe is not None else None, _num(r[dy]) if dy is not None else None,
                       _num(r[pb]) if pb is not None else None]
    return rows


def fetch_tw_pe(d):
    """證交所個股日本益比、殖利率、股價淨值比（BWIBBU_d）：[本益比, 殖利率%, 淨值比]"""
    j = _get(f"https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU_d?date={d:%Y%m%d}&selectType=ALL&response=json")
    if j.get("stat") != "OK":
        return None, None, None
    f, data = _table(j, "證券代號")
    return (_pe_rows(f, data, "證券代號") if f else {}), {}, f


def fetch_tp_pe(d):
    j = _get(f"https://www.tpex.org.tw/www/zh-tw/afterTrading/peQryDate?date={d:%Y/%m/%d}&response=json")
    f, data = _table(j, "股票代號")
    if not f:
        return None, None, None
    return _pe_rows(f, data, "股票代號"), {}, f


DAILY = {"tw": fetch_tw, "tp": fetch_tp, "tw_inst": fetch_tw_inst, "tp_inst": fetch_tp_inst, "tw_pe": fetch_tw_pe, "tp_pe": fetch_tp_pe}


RECHECK = 60   # 最近幾天內「查無資料」不算休市，之後每次都再抓


def trading_days(mkt, since=""):
    """已經抓好的每日行情裡出現過的日子（法人、估值只抓這些日子，不用再試休市日）"""
    base = "tw" if mkt.startswith("tw") else "tp"
    out = set()
    import glob
    for f in glob.glob(os.path.join(HIST, base, "*.json.gz")):
        if os.path.basename(f)[:7] < since[:7]:
            continue
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            out.update(json.load(fh)["days"])
    return out


REV_PARTS = 3


def all_stocks():
    """2014 年後官方行情出現過的全部普通股（含已下市）"""
    import glob
    ids = set()
    for base in ("tw", "tp"):
        for f in glob.glob(os.path.join(HIST, base, "*.json.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                ids.update(k for k in json.load(fh)["names"] if re.match(r"^[1-9]\d{3}$", k))
    return sorted(ids)


def run_rev(part, budget_min):
    """月營收：公開資訊觀測站的彙總表擋 GitHub 的連線（404／307），改用 FinMind（網站本來就用它）逐檔抓。
    分成 REV_PARTS 份平行抓（匿名每個 IP 每小時約 300 次）。存 hist/rev{part}/all.json.gz：{代號: [[年, 月, 營收], ...]}"""
    t0 = time.time()
    name = f"rev{part}"
    obj = load(name, "all")
    data = obj.setdefault("rev", {})
    sids = [x for i, x in enumerate(all_stocks()) if i % REV_PARTS == part]
    n = 0
    for sid in sids:
        if sid in data:
            continue
        if time.time() - t0 > budget_min * 60:
            break
        url = ("https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockMonthRevenue&data_id="
               f"{sid}&start_date=2012-01-01")
        for k in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                    j = json.loads(r.read().decode("utf-8"))
            except OSError as e:
                code = getattr(e, "code", None)
                wait = 600 if code in (402, 429) else 30 * (k + 1)
                print(f"  {sid} retry {k+1} in {wait}s: {e}", flush=True)
                time.sleep(wait)
                continue
            if j.get("status") == 402:
                print("  rate limit, wait 10 min", flush=True)
                time.sleep(600)
                continue
            data[sid] = [[int(x["revenue_year"]), int(x["revenue_month"]), float(x["revenue"])] for x in j.get("data", [])]
            break
        n += 1
        time.sleep(1.0)
        if n % 50 == 0:
            print(name, n, "/", len(sids), f"{(time.time()-t0)/60:.0f}min", flush=True)
            save(name, "all", obj)
    save(name, "all", obj)
    done = all(x in data for x in sids)
    with open(os.path.join(HIST, name, "_status.json"), "w") as f:
        json.dump({"done": done, "stocks": len(sids), "have": sum(x in data for x in sids), "new": n}, f)
    print("finished", name, n, "done", done, flush=True)


def _path(mkt, ym):
    return os.path.join(HIST, mkt, f"{ym}.json.gz")


def load(mkt, ym):
    p = _path(mkt, ym)
    if os.path.exists(p):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return {"days": {}, "closed": [], "names": {}, "events": None, "ev_fields": None}


def save(mkt, ym, obj):
    os.makedirs(os.path.join(HIST, mkt), exist_ok=True)
    tmp = _path(mkt, ym) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, _path(mkt, ym))


def run(mkt, start, budget_min):
    t0 = time.time()
    fetch = DAILY[mkt]
    evf = {"tw": events_tw, "tp": events_tp}.get(mkt)
    tdays = trading_days(mkt, start.isoformat()) if mkt not in ("tw", "tp") else None
    # 2026-12-07 的教訓：官方還沒公布時查無資料，被永久記成休市，法人資料就這樣少了一天。
    # 所以最近 RECHECK 天內，只要那天有開市（法人、估值看行情；行情看另一個市場），就不管「休市」的註記，再抓一次
    opened = tdays if tdays is not None else trading_days("tp" if mkt == "tw" else "tw", start.isoformat())
    now = datetime.datetime.utcnow() + datetime.timedelta(hours=8)
    end = now.date() - datetime.timedelta(days=1 if now.hour < 16 else 0)
    d = start
    cur_ym, obj, n_new = None, None, 0
    while d <= end:
        ym = f"{d:%Y-%m}"
        if ym != cur_ym:
            if obj is not None:
                save(mkt, cur_ym, obj)
            cur_ym, obj = ym, load(mkt, ym)
            last_day = datetime.date(d.year + (d.month == 12), d.month % 12 + 1, 1) - datetime.timedelta(days=1)
            # 公司行為：整個月都過完才抓（避免抓到不完整的月份）
            if evf and obj["events"] is None and last_day < end:
                obj["events"], obj["ev_fields"] = evf(d.year, d.month)
        # 週六也要抓：台股有「補行交易日」（例如 2018-03-31、2017-09-30），漏掉會讓下一天的漲跌價差對不上
        fresh = (now.date() - d).days <= RECHECK
        known = d.isoformat() in obj["closed"] and not (fresh and d.isoformat() in opened)
        if d.weekday() < 6 and d.isoformat() not in obj["days"] and not known \
                and (tdays is None or d.isoformat() in tdays):
            if time.time() - t0 > budget_min * 60:
                print("budget reached at", d, flush=True)
                break
            rows, names, _ = fetch(d)
            if rows is None:
                if fresh and (d.isoformat() in opened or (now.date() - d).days <= 3):
                    print("  not published yet, retry next run", mkt, d, flush=True)
                elif d.isoformat() not in obj["closed"]:
                    obj["closed"].append(d.isoformat())
            elif rows:
                obj["closed"] = [x for x in obj["closed"] if x != d.isoformat()]
                obj["days"][d.isoformat()] = rows
                obj["names"].update(names)
                n_new += 1
                if n_new % 20 == 0:
                    print(mkt, d, len(rows), f"{(time.time()-t0)/60:.0f}min", flush=True)
                    save(mkt, cur_ym, obj)
            else:
                print("  no table", d, flush=True)
        d += datetime.timedelta(days=1)
    if obj is not None:
        save(mkt, cur_ym, obj)
    done = d > end
    with open(os.path.join(HIST, mkt, "_status.json"), "w") as f:
        json.dump({"done": done, "last": (d - datetime.timedelta(days=1)).isoformat(), "new_days": n_new,
                   "minutes": round((time.time() - t0) / 60, 1)}, f)
    print("finished", mkt, "new days", n_new, "done", done, flush=True)


def gaps(days=60):
    """最近 days 天：有開市、但某一種資料整天沒有的日子 {資料: [日期]}"""
    since = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    have = {}
    for k in DAILY:
        have[k] = set()
        for ym in {since[:7]} | {x[:7] for x in os.listdir(os.path.join(HIST, k)) if x[:7] >= since[:7] and x.endswith(".gz")}:
            have[k] |= {d for d in load(k, ym)["days"] if d >= since}
    cal = have["tw"] | have["tp"]
    return {k: sorted(cal - v) for k, v in have.items() if cal - v}


def test(mkt, dates):
    if mkt.startswith("rev"):
        print("== rev stocks", len(all_stocks()))
        return
    fetch = DAILY[mkt]
    for s in dates:
        d = datetime.date.fromisoformat(s)
        rows, names, f = fetch(d)
        print("==", mkt, s, "fields:", f)
        if rows:
            ks = sorted(rows)
            print("  n", len(rows), "sample", [(k, names.get(k), rows[k]) for k in ks[:2] + [k for k in ("2330", "1101", "6488", "8069") if k in rows]])
    if mkt in ("tw", "tp"):
        ev, fl = (events_tw if mkt == "tw" else events_tp)(int(dates[0][:4]), int(dates[0][5:7]))
        print("== events fields", fl)
        print("  n", len(ev), ev[:3])


if __name__ == "__main__":
    a = sys.argv[1:]
    mkt = a[0]
    opt = {a[i]: a[i + 1] for i in range(1, len(a) - 1, 2)}
    if opt.get("--test"):
        test(mkt, opt["--test"].split(","))
    elif mkt.startswith("rev"):
        run_rev(int(mkt[3:]), float(opt.get("--budget", 320)))
    else:
        run(mkt, datetime.date.fromisoformat(opt.get("--start", "2014-01-01")), float(opt.get("--budget", 320)))

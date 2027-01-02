"""交易日曆：過去用實際有開市的日子，未來用證交所公布的休市日（raw/holidays.json，official.py 每天更新）。
颱風假這類臨時休市事前不會知道，所以未來的日期都是預估；真的開市了就以實際交易日為準。"""
import datetime, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TZ = datetime.timezone(datetime.timedelta(hours=8))


def _path():
    return os.path.join(ROOT, "raw", "holidays.json")


def parse(rows):
    """證交所開休市日期表 → 休市日。表裡也有「開始交易日」「最後交易日」（那天有開市），要排除"""
    return sorted({r[0] for r in rows if "交易日" not in r[1]})


def closed():
    try:
        with open(_path(), encoding="utf-8") as f:
            return {d for v in json.load(f).values() for d in v}
    except (OSError, ValueError):
        return set()


def update(get):
    """抓官方休市日。官方網頁只給當年（年底會換成隔年），所以一年一年累積存起來"""
    j = get("https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?response=json")
    days = parse(j.get("data") or [])
    if str(j.get("stat", "")).lower() != "ok" or len(days) < 5:
        raise ValueError("休市日曆格式不對")
    try:
        with open(_path(), encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = {}
    for y in {d[:4] for d in days}:
        old[y] = [d for d in days if d[:4] == y]
    with open(_path(), "w", encoding="utf-8") as f:
        json.dump(old, f, separators=(",", ":"))
    return old


def is_open(d, cl=None):
    cl = closed() if cl is None else cl
    return datetime.date.fromisoformat(d).weekday() < 5 and d not in cl


def add(day, n, cal=()):
    """day 之後第 n 個交易日。cal＝實際有開市的日子（排序好的），cal 最後一天之前照實際算，之後照官方休市日估"""
    for d in cal:
        if d > day and n > 0:
            n, day = n - 1, d
    cl, x = closed(), datetime.date.fromisoformat(max([day] + list(cal[-1:])) if n else day)
    while n > 0:
        x += datetime.timedelta(days=1)
        n -= is_open(x.isoformat(), cl)
    return x.isoformat()


def site_closed(cal):
    """給網站用：近一年平日沒開市的日子＋官方公布的未來休市日"""
    have, out = set(cal), {d for d in closed() if d > cal[-1]}
    x, end = datetime.date.fromisoformat(cal[-min(len(cal), 260)]), datetime.date.fromisoformat(cal[-1])
    while x < end:
        x += datetime.timedelta(days=1)
        if x.weekday() < 5 and x.isoformat() not in have:
            out.add(x.isoformat())
    return sorted(d for d in out if datetime.date.fromisoformat(d).weekday() < 5)


def write_log(sub, day, obj, version, cal=(), now=None):
    """上線紀錄 raw/{sub}/{日期}.json：下個交易日 09:00 開盤後就不能再改（不然改過的模型會蓋掉當時真的給出的分數）。
    raw/log_ver.json 記每一天用的模型版本、寫入時間；開盤後才第一次寫的標 late"""
    now = now or datetime.datetime.now(TZ)
    limit = datetime.datetime.fromisoformat(add(day, 1, cal) + "T09:00:00").replace(tzinfo=TZ)
    d = os.path.join(ROOT, "raw", sub)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{day}.json")
    late = now >= limit
    if late and os.path.exists(p):
        print("log kept (already past next open)", sub, day)
        return False
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    vp = os.path.join(ROOT, "raw", "log_ver.json")
    try:
        with open(vp, encoding="utf-8") as f:
            ver = json.load(f)
    except (OSError, ValueError):
        ver = {}
    ver.setdefault(sub, {})[day] = {"v": version, "at": now.strftime("%Y-%m-%d %H:%M"), **({"late": True} if late else {})}
    with open(vp, "w", encoding="utf-8") as f:
        json.dump(ver, f, separators=(",", ":"))
    return True

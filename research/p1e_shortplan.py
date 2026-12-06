"""P1e：短線計畫改成「隔天開盤進場」重跑一次（不改網站，只比較）。
  python3 research/p1e_shortplan.py close|open|open_slip  → /tmp/bt_exec_<名稱>.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import plan as PL, engine
mode = sys.argv[1]
orig = PL.simulate
SLIP = 0.001

def sim_open(o, h, l, c, atr, i, direction, k, r, t):
    """第 i 天收盤後決定 → 第 i+1 天開盤進場；停損停利從第 i+1 天盤中開始檢查；最多持有到第 i+t 天收盤（跟原本同一天出場）"""
    n = len(c)
    if i + t >= n:
        return None
    e = o[i + 1]
    dist = min(max(k * atr[i], 0.03 * e), PL.MAX_STOP * e)
    if direction > 0:
        stop, tgt = e - dist, (e + r * dist if r else np.inf)
    else:
        stop, tgt = e + dist, (e - r * dist if r else -np.inf)
    for j in range(i + 1, i + t + 1):
        oj = o[j] if j > i + 1 else e
        if direction > 0:
            if oj <= stop: x, why = oj, "stop"
            elif l[j] <= stop: x, why = stop, "stop"
            elif oj >= tgt: x, why = oj, "target"
            elif h[j] >= tgt: x, why = tgt, "target"
            else: continue
        else:
            if oj >= stop: x, why = oj, "stop"
            elif h[j] >= stop: x, why = stop, "stop"
            elif oj <= tgt: x, why = oj, "target"
            elif l[j] <= tgt: x, why = tgt, "target"
            else: continue
        break
    else:
        x, why, j = c[i + t], "time", i + t
    extra = 2 * SLIP if mode == "open_slip" else 0.0
    ret = (x / e - 1 - PL.COST_LONG - extra) if direction > 0 else (1 - x / e - PL.COST_SHORT - extra)
    return ret, why, j - i

if mode != "close":
    PL.simulate = sim_open
ob = PL.backtest_short
def cap(u):
    out = ob(u); json.dump(out, open(f"/tmp/bt_exec_{mode}.json", "w"), default=float); return out
PL.backtest_short = cap
engine.main()

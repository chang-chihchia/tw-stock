"""P1：60 日模型與分數校準（全市場，P0-2b/P0-3 的同一個股票池、同一組價格特徵）。

  python3 research/p1_run.py        → /tmp/p1_oos_{20,60}.pkl、research/reports/p1_results.json

比較（PROTOCOL「效果改進」）：在 60 日標籤上，20 日模型的分數 vs 60 日模型的分數，同一批樣本配對。
60 日標籤彼此重疊更久：bootstrap 用「季」為區塊，前 10 名每 60 個交易日換股（60 種起始日）。
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import compare as C  # noqa: E402
import model as M  # noqa: E402
import p02b_run as P  # noqa: E402
import p03_run as P3  # noqa: E402
from p02b_build import PRICE_FEATS  # noqa: E402


def main():
    u = P3.universe("base")
    keep = ["date", "sid", "pred", "fwd", "fwd60", "kind", "kind60", "excl", "excl60"]
    if not os.path.exists("/tmp/p1_oos_20.pkl"):
        M.walk_forward(u, feats=PRICE_FEATS, verbose=False)[keep].to_pickle("/tmp/p1_oos_20.pkl")
        print("20 done", flush=True)
    if not os.path.exists("/tmp/p1_oos_60.pkl"):
        u60 = u.assign(fwd=u["fwd60"], lend=u["lend60"], excl=u["excl60"])
        o = M.walk_forward(u60, feats=PRICE_FEATS)
        o[keep].to_pickle("/tmp/p1_oos_60.pkl")
        print("60 done", flush=True)
    o20, o60 = pd.read_pickle("/tmp/p1_oos_20.pkl"), pd.read_pickle("/tmp/p1_oos_60.pkl")
    # 60 日標籤上的配對：同一批（日期, 代號），兩邊都排除 60 日特殊事件
    k = ["date", "sid"]
    j = o20[k + ["pred"]].merge(o60[k + ["pred", "fwd", "kind60"]].rename(columns={"kind60": "kind"}), on=k, suffixes=("_20", "_60"))
    A = j.rename(columns={"pred_20": "pred"})[k + ["pred", "fwd", "kind"]]
    B = j.rename(columns={"pred_60": "pred"})[k + ["pred", "fwd", "kind"]]
    r = C.paired(A, B, "20 日模型", "60 日模型", step=60, block="Q")
    ok, why = C.verdict(r, "improve")
    print(C.fmt(r, "improve"), flush=True)
    out = {
        "paired_on_60": {"ic": r["ic"], "qs": r["qs"], "verdict": ok, "why": why, "rows": int(len(j)),
                         "A": {x: r["A"][x] for x in ("ic", "qs", "cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst", "ic_year")},
                         "B": {x: r["B"][x] for x in ("ic", "qs", "cagr_med", "cagr_lo", "cagr_hi", "mdd_med", "mdd_worst", "ic_year")}},
        "m20_on20": P.evaluate(o20),
        "m60_on60": P.evaluate(B, step=60, block="Q"),
        "m20_on60": P.evaluate(A, step=60, block="Q"),
        "calib_m20_20": M.calibration(o20),
        "calib5_m20_20": M.calibration(o20, bins=5),
        "calib_m60_60": M.calibration(B),
        "calib_m20_60": M.calibration(A),
        "delist60": {"rows": int((B["kind"] == "delisted").sum()), "stale": int((B["kind"] == "stale").sum())},
    }
    with open(os.path.join(HERE, "reports", "p1_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()

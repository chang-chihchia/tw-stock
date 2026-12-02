# 台股分析

個人用的台股型態分析網站。每個交易日台北時間 18:00 由 GitHub Actions 自動抓資料、檢核、分析，再部署到 GitHub Pages。

- `pipeline/fetch.py`：抓資料（FinMind），只補新的；碰到免費次數上限就停，下次接著補
- `pipeline/official.py`：每天存一份證交所、櫃買中心的官方收盤行情，用來交叉比對
- `pipeline/engine.py`、`pipeline/plan.py`：資料檢核、除權息還原、型態辨識、回測、交易計畫，輸出 `site/index.json` 和 `site/stocks/`
- `site/`：網頁（可加到手機主畫面）
- `data` 分支：歷史資料，由排程自動維護，不用手動改

本機執行：

```
pip install -r requirements.txt
python pipeline/official.py 7
python pipeline/fetch.py
python pipeline/engine.py
cd site && python -m http.server
```

自選股和統計母體在 `pipeline/fetch.py` 的 `WATCH`、`EXTRA` 修改，產業分組會自動排。

所有數字都是歷史統計，不保證未來表現，也不是投資建議。

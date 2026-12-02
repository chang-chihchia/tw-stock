# 台股分析

個人用的台股型態分析網站。每個交易日台北時間 18:00 由 GitHub Actions 自動抓資料、檢核、分析，再部署到 GitHub Pages。

- `pipeline/fetch.py`：抓資料（FinMind 歷史資料、證交所官方資料）
- `pipeline/engine.py`：資料檢核、除權息還原、型態辨識、回測統計、估值，輸出 `site/data.json`
- `site/`：網頁（可加到手機主畫面）

本機執行：

```
pip install -r requirements.txt
python pipeline/fetch.py all
python pipeline/engine.py
cd site && python -m http.server
```

自選股和統計母體在 `pipeline/fetch.py` 的 `WATCH`、`EXTRA` 修改。

所有數字都是歷史統計，不保證未來表現，也不是投資建議。

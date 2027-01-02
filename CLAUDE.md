# 台股分析網站：給 Claude Code 的交接說明

這份檔案是給 Claude Code 每次開始工作時讀的。最後更新：2027-01-02。

## 使用者與合作規則（一定要遵守）

- 使用者 Chia，**一律用繁體中文回覆**，包括任務標題和步驟。
- **使用者說「好」之後才實作。** 先提出做法和要改什麼，等確認。不要無腦實作。
- 結果要有明確的數據支撐。研究照 `research/PROTOCOL.md`：
  - 先寫好「怎樣才算及格」，再看結果。
  - 沒通過就照實說。
  - 事後加做的分析要標明「事後」。
- **網站文字用白話**：重點直接標出來，其他折疊。
- 每次研究都寫一份報告到 `research/reports/YYYY-MM-DD_*.md`，使用者會拿去給 ChatGPT 審查。
- 使用者的目標很明確：**賺錢、找未來一個月會大漲（噴）的股票**。他不想定期買 0050。
  - 不要一直推 0050。
  - 但要誠實講風險、跟 0050 的比較、交易成本。
- 個人使用，可能分享給家人朋友，不販售。

## 架構

| 位置 | 內容 |
|---|---|
| `main` 分支 | 程式和網站（GitHub Pages） |
| `data` 分支 | 每日資料（`raw/`），排程自動 force-push，只有一個 commit |
| `hist` 分支 | 官方歷史資料（證交所／櫃買中心，2014 起），全市場模型用 |
| `.github/workflows/update.yml` | 每日排程（**不要改**） |
| `.github/workflows/history.yml` | 手動補歷史資料 |

**每日排程（update.yml）的流程**
1. 把 data 分支取到 `raw/`。
2. `official.py`。
3. `fetch.py`：自選股的資料，結尾會呼叫 `market.update_hist()` 和 `engine.main()`。
4. 推回 data 分支。
5. 再跑一次 `engine.py`。第二次會用 `/tmp/tw_market_*.pkl` 快取。
6. 部署 Pages。

整個工作約 22～25 分鐘，上限 50 分鐘。每次 push 到 main 也會觸發。

**`pipeline/`**
- `engine.py`：主流程。自選股完整頁、全市場分數整合、持股健檢統計、`site/index.json`、`site/m/*`、`site/research.json`。
- `market.py`：全市場（約 2,000 檔）。
  - 每天更新 hist。
  - 特徵、walk-forward、最終分數。
  - 簡易頁資料、持股健檢統計、回本試算、樣本外重要度。
  - 上線紀錄 `live_market`，上線警報 `live_alarm`。
- `model.py`：模型。
  - 主要函式：`walk_forward`、`final_scores`（5 日平均，P4）、`smooth`、`hyst_event`、`hold_rules_market`、`recovery_market`、`oos_importance`。
  - 模型是 HistGradientBoosting，`random_state=0`。
- `officialdata.py`、`history.py`：官方資料。
- `plan.py`：交易計畫。
- `tcal.py`：交易日曆（證交所休市日 `raw/holidays.json`）和上線紀錄的寫入保護（`write_log`：下個交易日 09:00 後不可覆寫，版本記在 `raw/log_ver.json`）。推算交易日一律用 `tcal.add`，不要再用 `busday_offset`。

**`site/index.html`**：整個前端，單一檔案。
- 頁面：總覽／持股／選股／追蹤／分析／統計（分數準不準、上線後、K 線、研究紀錄）／檢核／說明。
- 登入同步用 Firebase。
- 追蹤清單：`prefs.follow` ＋ `prefs.unfollow`（自選股預設都追蹤）。

**Claude 排程任務**：claude.ai 上有一個排程任務，每天 07:23 和 18:23 推 `site/news.json`（盤前快報／消息）。所以 **push 前一定要先 `git pull --rebase`**。

## 本機開發

```
pip install -r requirements.txt playwright && playwright install chromium
git worktree add -f --detach /tmp/hist origin/hist                                  # 官方歷史資料
git --work-tree=/tmp/rawtmp checkout origin/data -- . && cp -r /tmp/rawtmp/raw ./  # 每日資料（也可以手動取 data 分支）
TW_HIST=/tmp/hist python3 -c "import sys;sys.path.insert(0,'pipeline');import engine;engine.main()"
cd site && python3 -m http.server 8773
```

- 開發時可以設 `TW_MARKET_DEVCACHE=/tmp/tw_load_all.pkl`，載入資料比較快。
- 全市場第一次跑約 10 分鐘，**記憶體峰值約 6.2 GB**。7 GB 的機器會很緊；GitHub runner 有 16 GB。
- 測試前刪掉 `/tmp/tw_market_*.pkl`，不然會用到舊結果。
- **Windows 本機**（使用者的電腦，D:\tw-stock，16 GB）：`multiprocessing` 是 spawn，`market.build` 要改成單程序跑（替換 `market.Pool`）；`python -m http.server` 在這台會卡住，改用簡單的 Node 靜態伺服器（同時聽 IPv4/IPv6）；Playwright 的 Chromium 抓 jsdelivr 會卡，測試時用 `context.route` 代抓。

**改網站後一定要做的檢查**
- `python3 tools/stress.py`：完整壓力測試，要印出 `no errors`。網站要開在 8773 port。
- 用 Playwright 在 390px（手機）和 1200px（電腦）截圖，檢查沒有錯誤、沒有跑版，`scrollWidth <= innerWidth`。
- 測試時要設 `localStorage` 的 `tw-intro=1`、`tw-base-mkt=1`，並用 `service_workers='block'`。
- push 後等 Actions 跑完，下載 github-pages artifact，確認上線的內容是對的。

**研究用的暫存資料**（在 `/tmp`，換機器要重建）
- `/tmp/hist_off.pkl`、`/tmp/p02b_fdf.pkl`：`python3 research/p02b_build.py /tmp/hist`
- `/tmp/p02c_extra.pkl`：`research/p02c_full.py`（法人、估值、營收特徵）
- `/tmp/p02c_oos_full.pkl`：`research/p02c_full.py`（網站模型的樣本外預測）
- `/tmp/p3_wide.pkl`：`research/p3_portfolio_risk.py`
- `/tmp/p6_labels.pkl`、`/tmp/p6_oos.pkl`：`research/p6_surge.py labels`、`train`

## 研究紀錄（細節在 research/reports/）

| 研究 | 結果 |
|---|---|
| P0-2c | 全市場模型 IC 0.127，網站目前用的就是它 |
| P1b | 抱 60 天比每 20 天換好 |
| P2 | 持股健檢：年線下出場換股、年線上續抱，停損／移動停利優先 |
| P3 | 組合風險的估計值沒通過；網站只放過去的事實 |
| P4 | 分數改成近 5 日平均（穩定很多），總覽的變化加 75／85 緩衝區 |
| P5 | 大盤急跌時先不買／只買一半，三種都沒通過；部位改成依風險計算（每筆最多虧總資金 2%、單一檔 ≤ 10%） |
| PROTOCOL 第 5 節 | 上線警報規則（事先訂好）：滿 20 天會加註，滿 40 天可能暫停買進建議 |
| P6 噴出模型 | 通過；網站「噴出」頁（見下方「目前狀態」） |
| P8 長期模式 | 沒通過：個股「分批買進」沒有鑑別力，只因估值便宜的更差；分數 ≥ 80 好得多 |
| P9 噴出名單抱 5／10 天 | 10 天（+10% 停利）通過：命中 52% vs 21%、每筆 +0.7%；5 天沒通過（成本吃光）。抱 10 天年化比 20 天少約 6pp（保守滑價）；含滑價 20 天規則年化 14～17%，低於 0050 |
| P7 收盤前買（事後檢查） | 沒通過：當天收盤買只比隔天開盤買多 0.9pp（門檻 3pp），不做盤中名單；限價規則也沒通過。網站預設清單（≥5,000 萬）實際年化約 20.7%，低於 0050 |
| P10 漲停股 | 沒通過：漲停隔天開盤追進，抱 5／10／20 天每筆 −0.7%／0.0%／+1.1%，比同日平均只多 −0.1～+0.6pp、13 年只 5～8 年較好（中位數都是負的；隔天平均開高 2.1%）。漲停特徵加進噴出模型命中率 39.7%→40.0%（門檻 +3pp），模型不改 |
| P11 上線檢討（事後） | 上線到 12-30：分數 ≥ 80 平均 0.0%，全部股票 +2.0%、0050 +1.5%；噴出前 10 +0.1%。都還沒抱滿 20 天，不是正式對答案 |
| P12 排除接刀股（60 天跌 ≥ 25% 且日波動 ≥ 4%） | 沒通過：歷史上這種高分股反而比同日其他高分股好 1.7pp（不顯著），排除後噴出名單每筆 −0.01pp；名單不改。上線後接刀股占高分股 72%，只解釋約三分之一的落後，其餘原因未知 |
| P13 自我檢討小組 | 三個 AI 互相質疑後全員同意：沒有找到能多賺的改法；噴出前 30 挑高分沒通過。F1～F9 已改進網站（2027-01-02，模型 1.4）：停損線固定、年線下不列為買進建議、12-07 資料缺口自動補、虧損股本益比、噴出數字改成含滑價、交易日曆、下單確認等。分數前 10 名只挑年線下的年化 0.2%、只挑年線上的 11.2%（事後）。同期 0050 年化 23.7%，噴出約 19%、分數前 10 約 12% |

**重要事實**：2017–2026 年，網站分數挑的前 10 名年化 21.7%，0050 是 22.4%。分數贏一般股票，但**沒有贏 0050**。

## 目前狀態與待決定的事（2026-12-16）

1. **P6 噴出模型：已上線（2026-12-16 合併到 main），報告 `research/reports/2026-12-16_P6_launch.md`。**
   - 研究結果：前 10 檔一個月內碰到 +20% 的比例是 41%（一般股票 13%），年化 28.8%；最大回撤 −44%；41% 會先跌超過 15%；對滑價非常敏感。
   - 使用者決定：每檔總資金 10%、分散 10 檔、不加停損（沒驗證過）；網站預設只列成交 5,000 萬以上。
   - 程式：`market.py` 的 `_surge_labels`、`surge_today`、`live_surge`、`surge_alarm`；`model.surge_scores`；`engine.write_surge` → `site/m/surge.json`；上線紀錄 `raw/log_s/`；網站「噴出」頁。
   - 上線警報：PROTOCOL 第 6 節。第一次 20 日對答案約 2027-01-15（照交易日曆）。
   - 網站上的報酬數字改用含滑價的同口徑（`index.html` 的 `P13`）：噴出年化約 19%、同期 0050 約 24%。
2. **「長期」模式：P8 驗證沒通過（2026-12-17，報告 `research/reports/2026-12-17_P8_long_mode.md`）。** 個股「分批買進」1 年超額 +0.5%、只 4/9 年贏；低分股＋分批買進 −2.7%。網站已改（2026-12-17）：清單、追蹤、持股頁的長期標籤只留 ETF；沒有分數的個股改成「不給買賣建議」；說明頁加上 P8。**使用者決定保留**個股交易計畫的「切換分數／長期」按鈕和台積電、中華電預設長期，個股用長期模式時會加註 P8 沒通過。
3. **上線紀錄**：全市場分數從 2026-12-04 開始記錄（data 分支 `raw/log_m/`）。第一次 20 日對答案是 2027-01-05，滿 20 個已對答案的交易日大約在 2 月初（在那之前警報不判斷）；結果要照 PROTOCOL 第 5 節報告給使用者。
4. **最近 12 個月模型準度是 10 年最低**（IC 0.093），要持續觀察。
5. 使用者 12/2～12/4 的模擬交易連續停損，起因是大盤急跌、停損距離太遠、股數太大、太集中。部位問題已經修好。
6. **持股停損線（2027-01-02 起）**：存在持股資料裡（`sl` 停損價、`sd` 設定日、`sp` 當天收盤、`su` 使用者改過、`tr` 移動停利），固定不變；`rule:"surge"` 代表照噴出規則買的。模擬單同樣有 `rule`。不要改回每天重算。

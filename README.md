# ChineseEmoBank_ValenceArousal
 
以 Pipelined Neural Networks 預測中文**詞、短語、句子**的 Valence-Arousal（VA）：`NNword → NNmod → NNsent`。
資料集為 Chinese EmoBank（CVAW 詞、CVAP 短語、CVAS 句子），詞向量來自**凍結**的 `hfl/chinese-bert-wwm-ext`。
 
研究問題：
 
1. 詞的 VA 能不能幫助短語？
2. 短語的 VA 能不能幫助句子？
3. 沒看過的詞，能不能透過詞或短語推估？
4. 如果句子沒有因此變好，原因是什麼？
 
**目前最好、也是建議閱讀的版本是 `v9-clean`**；`v8-UniCtx4`～`v8-UniCtx7` 是它之前的實驗版本，保留作為紀錄。
 
---
 
## 1. v9-clean 的結果（測試集，MAE 為 1–9 分尺度）
 
| 層級 | 系統 | r_V | r_A | MAE_V | MAE_A |
|---|---|---|---|---|---|
| 詞（沒看過的詞，n=1,103） | NNword | .875 | .632 | 0.600 | 0.875 |
| | 字元袋 Ridge（不用 BERT） | .686 | .539 | 0.938 | 0.962 |
| 短語（n=450） | Pipeline（NNword + NNmod） | .946 | .891 | 0.444 | 0.450 |
| | 只用 NNword（不看修飾詞） | .451 | .622 | 1.429 | 0.854 |
| 句子（n=517） | 整句 BERT 基準 | .795 | .529 | 0.658 | 0.848 |
| | NNsent | .795 | .531 | 0.657 | 0.844 |
 
- **詞級**：NNword 優於只看字組成的基線。
- **句子級**：NNsent 與整句基準的 RMSE_VA 差 −0.0004，95% 配對 bootstrap 區間 [−0.0014, +0.0005] 跨 0，**看不出 Stage 3 有幫助**。
- **短語級**：「只用 NNword」是對照組，證明修飾詞（否定詞、程度詞）很重要；它**不能**直接當作「詞幫助短語」的證據。
- **已知問題**：短語的「核心詞沒看過」（119 筆）有 116 筆的核心詞出現在 NNmod 的訓練短語裡，所以這組目前不能當作未見詞估計的證據（見第 7 節）。
 
---
 
## 2. 模型架構
 
```
Stage 1  NNword   BERT([CLS] of 詞) → 殘差 adapter → 預測頭 → VA
Stage 2  NNmod    NNword（凍結）給核心詞分數 → BERT(修飾詞 [SEP] 目前短語) → 在 logit 空間移動分數
                  修飾詞鏈由內向外遞迴套用（例：「完全」「無法」＋ 核心詞「接受」）
Stage 3  NNsent   整句 BERT 基準（MLP×3 + Ridge，5 折 out-of-fold）當起點
                  jieba 切 span → 每個 span 的 [NNword/NNmod 先驗, 是否命中詞典…] + BERT(span [SEP] 整句)
                  遞迴修正，輸出層零初始化，所以起點 = 基準，span 只學「修正量」
```
 
**span** 指一個情感詞加上它前面的否定詞／程度詞。例：「非常憤怒，完全無法接受這種行為！」→「非常憤怒」「完全無法接受」，以及詞典以外的「行為」；句中沒有任何 span 時，整句當一個 span。
 
標籤以 `(x − 1) / 8` 正規化到 0–1，報告 MAE、RMSE 時乘 8 換回 1–9 分。
 
---
 
## 3. 資料與切分
 
資料集需自行取得（Chinese EmoBank，Lee, Li, Yu 2022），並請遵守原作者的使用條件。程式預設讀取：
 
```
ChineseEmoBank/
├── CVAW_SD/   詞，5,512
├── CVAP_SD/   短語，2,250（其中 2,249 筆能對齊「修飾詞＋CVAW 核心詞」）
└── CVAS_SD/   句子，2,583
```
 
所有切分固定 `random_state=42`，先 8:2 切出測試集，再從訓練集切 15% 當驗證集：
 
| 資料 | 訓練 / 驗證 / 測試 |
|---|---|
| CVAW | 3,747 / 662 / 1,103 |
| CVAP | 1,799 / — / 450 |
| CVAS | 1,756 / 310 / 517 |
 
---
 
## 4. 程式一覽
 
### 建議使用
 
| 檔案 | 用途 |
|---|---|
| `v9-clean.py` / `v9-clean_colab.ipynb` | **主程式**。Stage 1–3、整句基準、各層級對照組、評估與 bootstrap；輸出 `results_summary.json` |
| `compare_with_papers.py` / `compare_with_papers_colab.ipynb` | 讀 `results_summary.json`，和文獻數字並排比較，產生 5 張圖與比較表 |
 
### 歷代版本（`chinese_pipelined_bert_pipeline_*.py`，各有對應的 `_colab.ipynb`）
 
| 版本 | 主要內容 |
|---|---|
| `v7-2` | BERT 遞迴 pipeline 修正版：修飾詞語境化 `BERT(修飾詞 [SEP] 目標)`、右到左找核心詞並切出修飾詞鏈、NNmod 加 V/A 互動特徵 |
| `v8-Simple` | 簡化 NNsent：不再區分有／無修飾詞兩種路徑 |
| `v8-UniCtx` | 簡化版 + kNN 特徵與 gate + OOV span；整句語境長度 16 → 128 |
| `v8-UniCtx2` | NNword 加 adapter、移除 kNN、jieba 斷詞、加強正則化 |
| `v8-UniCtx3` | 相關係數 loss、多種子比較、不經 pipeline 的整句基準 |
| `v8-UniCtx4` / `4b` / `4c` | span 切割、OOV 修飾詞、Arousal 極端度特徵、否定／程度詞修飾後面的詞 |
| `v8-UniCtx5` | span 語境改 mean-pool；整句基準當全域先驗 |
| `v8-UniCtx6` | 4c + 5 合併；Stage 1/2 存檔共用；強化基準；否定詞別名；統一評估指標 |
| `v8-UniCtx7` | UniCtx6 + 14.8：span 資訊當輸入、解凍 BERT 最後 1～2 層（額外實驗） |
 
### 診斷與輔助
 
| 檔案 | 用途 |
|---|---|
| `diag_word_to_sentence.py` | 獨立診斷「為什麼詞沒幫到句子」：A. oracle 上限（用人工真實詞 VA）、B. 探測（整句向量是否已含詞資訊）、C. 詞典覆蓋率 |
| `diagnose_raw_signal.py` | 繞過 NNword/NNmod，用 CVAW 原始標註的句中平均 VA 與 CVAS 真實 VA 求相關，檢查訊號天花板（需在 UniCtx 的變數已存在後執行） |
| `chinese_nnword_oov_knn.py` | 只做 Stage 1：沒看過的詞能否參考向量相近的看過的詞（kNN 鄰居） |
| `plot_cvaw_scatter.py` | 重現 CVAW 詞典的 V-A 散佈圖 |
| `shared_setup.py` | 共用的執行環境與繪圖字型設定 |
 
---
 
## 5. 快速開始（Google Colab）
 
1. 把資料夾放到 Google Drive，確認路徑（預設 `BASE` 為 `.../ChineseEmoBank`，`SAVE_DIR` 為存模型的資料夾；也可用環境變數 `EMOBANK_DIR`、`V9_SAVE_DIR` 覆寫）。
2. 開 `v9-clean_colab.ipynb`，從頭執行到底。
   - Drive 裡已有 `stage12_nnword_nnmod.pt` 且資料與 BERT 指紋相符時，會直接載入，Stage 1/2 不重訓。
   - 沒有存檔時才訓練（Stage 2 較久）。
3. 輸出在 `SAVE_DIR/v9_results/`：`results_summary.json`、`predictions_v9.npz`、`v9_curves.png`、`v9_scatter.png`。
4. 再開 `compare_with_papers_colab.ipynb`，輸出在 `SAVE_DIR/v9_results/compare/`：`fig1`～`fig5` 圖、`comparison_table.csv`、`design_comparison.csv`、`not_obtained.csv`、`comparison.md`。找不到 `results_summary.json` 時會改用 UniCtx6 的實測值，MAE 欄位標「待補」。
 
`v9-clean` 的設定集中在程式開頭的一個區塊（`SEED`、`SENT_SEEDS`、各階段 epoch、正則化強度等）。`SENT_SEEDS` 放多個種子即可輸出 mean ± std。
 
---
 
## 6. 版本演進摘要
 
CVAS 測試集，單次、單一種子（seed 42）：
 
| 版本 | NNsent r_V | NNsent r_A | 備註 |
|---|---|---|---|
| UniCtx4 | .7552 | .4844 | 3 個種子比較時，不經 pipeline 的整句基準（.787 / .508）高於所有 NNsent 設定 |
| UniCtx4b | .7426 | .4610 | RMSE_VA 0.1847 |
| UniCtx4c | .7169 | .4559 | RMSE_VA 0.1884；這幾版同時改多項設定，下降無法歸因 |
| UniCtx5 | .7849 | .4942 | 同版整句基準 .7818 / .4877 |
| UniCtx6 | .7949 | .5306 | RMSE_VA 0.1719；基準 .7946 / .5289，差 −0.0003，區間跨 0 |
| UniCtx7 | .7949 | .5306 | 解凍 BERT／span 當輸入，沒有任何一組贏過凍結對照 |
| v9-clean | .7949 | .5315 | RMSE_VA 0.1718；基準 0.1723 |
 
結論：**UniCtx4 到 UniCtx6 的進步主要來自整句基準變強，而不是 span 資訊**。UniCtx5 以前 Stage 1/2 每版各自重訓，同一份程式重訓 NNword 就曾讓測試 Arousal r 從 .632 掉到 .608，所以版本之間差 ±0.01 以內不宜解讀；UniCtx6 起共用 Stage 1/2 存檔。
 
診斷（`diag_word_to_sentence`，UniCtx6 之上、真實 BERT）：即使把句中詞的 VA 換成人工真實標籤，RMSE_VA 也只能再降約 0.002；詞典只涵蓋約 19% 的 token，89% 的句子至少有一個命中。
 
---
 
## 7. 限制與注意事項
 
- **短語切分**：CVAP 是隨機切分，測試短語的核心詞常出現在訓練短語。目前的 seen / unseen 只代表「NNword 有沒有看過」，NNmod 已看過這些核心詞，所以不能解讀為未見詞估計。需改成依核心詞分組切分。
- **單一切分、單一種子**：句子層級預設只跑 seed 42，NNsent 與基準只差 0.0004，需要多種子確認。
- **和論文比較只能比量級**：本研究是同領域（CVAS 訓練與測試），ROCLING-2025 是跨領域（EmoBank 訓練、醫療文本測試），Yu 2016 與 IJCNLP-2017 用別的資料集。RMSE 一定不小於 MAE，不能和論文的 MAE 對照。
- **否定詞別名（`NEG_ALIAS`）尚未驗證**：把「無法」「難以」換成「無」送進 NNmod 後，被否定的正向詞 Valence 反而升高（例：「完全無法接受」3.08 → 5.30），方向與預期相反。
- **未取得的文獻資料**：Deng 2022 / 2023 的表格數字、Lee 2022 的 CVAS 評分者人數，列在 `not_obtained.csv`。
- **圖上中文顯示成方框**：多半是 Colab 沒有載入中文字型，重新啟動執行階段後再跑一次比較程式。
- 雲端環境無法下載 BERT，`v9-clean` 的流程以假 BERT 驗證過（切分人數、存檔載入、輸出格式）；**實際數字都來自 Colab 上的真實 BERT 執行**。
### 後續（尚未有結果）
 
- `diag_word_to_sentence`（獨立 notebook）：用「句中 CVAW 詞的人工真實 VA」做上限測試（oracle）、探測整句向量是否已包含詞分數、並統計詞典覆蓋率，用來回答「為什麼 span 沒幫到句子」。**尚未在真實 BERT 上執行，目前沒有結果可報告。**
- 詞 → 短語（CVAP 上比「短語直接丟 BERT」、「只用 NNword(核心詞)」、「NNword + NNmod」）與沒看過的詞（NNword、kNN、字元組合）的對照實驗，尚未實作。

# 期末本機分類模型實驗

## 本次範圍與停止條件

2026-12-09 開始，最晚 **2026-12-10 08:00（Asia/Taipei）**停止。共同訓練、PCGrad、兩個獨立模型，各最多三次完整實驗；不是只有三個 epoch。每種策略先完成第一輪，再進行下一輪。獨立模型的一輪包含垃圾及殘留兩個各自的 EfficientNet-B0，依序訓練。

每次最多 30 epoch，驗證選擇指標連續 5 epoch 未改善就提早停止。每個 batch 檢查時間，截止前 90 秒停止新運算並留下紀錄；父程序另設硬性期限，必要時終止自己啟動的訓練子程序。Windows 執行期間暫時防止閒置睡眠，結束即還原，不改永久電源設定；電腦仍須保持開機並接電，不要手動睡眠。本機 Python 程序依序執行，不使用排程服務。

## 資料與可比較條件

- 固定 `training/artifacts/v3`，保留原來群組 70/20/10、seed=42。啟動前驗證 manifest、標籤、資格、圖片及分組的指紋，不重新切分。
- 使用所有 train，忽略歷史 stage1/stage2 欄位。垃圾有效 1297 張；殘留有效 813 張。未確認殘留標籤維持遮罩；不擅自轉成「無法判斷」。
- 所有模型由官方 ImageNet `EfficientNet_B0_Weights.IMAGENET1K_V1` 開始，對齊骨幹及對應分類頭的初始化。共同訓練與 PCGrad 同設定使用相同資料次序。
- 沿用期中 224 letterbox、白底、ImageNet normalize、水平翻轉 0.5、亮度/對比 0.05；不加入新圖片或新資料增強。
- batch=8、workers=0、FP32、AMP 關閉、AdamW、weight_decay=0.0001、Dropout=0.2。骨幹與分類頭皆訓練。ReduceLROnPlateau：factor=0.5、patience=2、min_lr=1e-7。
- 每個任務只對自己的有效標籤算平均交叉熵。共同訓練使用兩個 loss 相加（權重均 1）。PCGrad 先算兩個任務的共同骨幹梯度，內積小於零才做投影，最後相加；分類頭不投影。只有一個任務有標籤的 batch，僅更新該任務。
- PCGrad 依 [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf) 的兩任務投影公式，投影都參照原梯度。共同訓練也記錄投影前梯度相似度與衝突比例，供對照；這會增加共同訓練的診斷成本，時間報告須註明。
- 獨立模型的殘留網路只讀有效殘留 train，不讓未知標籤影響其 BatchNorm；兩個網路各有完整骨幹。這與共同網路的資料曝光與參數量差異會如實報告。

## 三輪調參

1. 基準：骨幹 LR=1e-5、分類頭 LR=1e-4；三種策略對齊。
2. LR 同時乘 3：骨幹 3e-5、分類頭 3e-4；其餘條件相同。
3. 各策略選前兩輪中驗證表現較好的 LR，再乘 0.5 做保守細調。第三輪各策略可能不同，不能把其差異全部歸因於訓練方法。

共同訓練/PCGrad 的最佳權重按 **原圖 val 的垃圾與殘留 Macro-F1 平均**選取；獨立模型分別以對應任務的原圖 val Macro-F1 選取。Generated 與全部 val 的指標另外記錄。三輪僅使用相同固定種子，屬初步調參，不能視為三個種子的穩定性實驗。保留測試集本次不評估、不調參；期中歷史結果另外標明資料量差異。

## 執行與產物

從專案根目錄：

```powershell
.\.venv\Scripts\python.exe -B -m unittest training.test_final_experiments -v
.\.venv\Scripts\python.exe -B -u -m training.final_experiments --output training/runs/final_20261209 --deadline 2026-12-10T08:00:00+08:00
```

輸出資料夾必須是新路徑，防止覆寫。單一管理程序依序啟動子程序；遇錯停止佇列，先查 log。可用 Ctrl+C 停止前台執行；由 Codex 啟動時請要求停止實驗。

- `plan.json`、`status.json`：計畫、截止時間、目前進度與停止原因。
- `*_spec.json`、`*.log`：每次設定與執行紀錄。
- `summary.json`、`summary.csv`：已執行實驗比較，會隨每次完成更新。
- `REPORT.md`：依全域 AGENTS.md 的七項要求整理結果、修改、決策、限制、知識與後續建議；`comparison.csv` 是含兩任務指標、最佳 epoch 與衝突比例的詳細比較。
- `selected_models.json`：各策略最佳候選的權重路徑、選擇分數及 SHA256；`verification.json`：最終資料指紋、權重重載與暫存檔核對；`files.json`：實際產物大小清單。這些是用途不同的實驗紀錄，沒有建立報告備份副本。
- 每次子資料夾：`config.json`、`history.json/csv`、`best_validation.json`、`best_validation_predictions.csv`、`result.json`。
- `history` 的 `learning_rates` 記錄驗證及 scheduler 更新後、供下一個 epoch 使用的 LR；第 1 個 epoch 的實際 LR 見 config，其後見上一個 history entry 的 learning_rates。`train_loss` 為有效樣本的加權平均，獨立模型未使用任務的位置是空值。
- `best.pt`：最佳模型權重、設定、類別與資料指紋，**新的 format_version=2，尚未接入舊網站 Predictor**。
- `last.pt`：執行中每個完整 epoch 暫存 optimizer/RNG；完成時自動刪除並在 `result.json` 記錄。被截止中止時保留，最後一次完整 epoch 後的局部更新不保存。本版尚未提供接續 CLI。

新實驗不覆寫 `experiment_v3`，不改網站、不部署遠端、不改原圖、標籤或固定切分。

## 本次檔案異動與可清理項目

| 路徑 | 變動與用途 | 是否可刪 |
| --- | --- | --- |
| `training/final_experiments.py` | 新增：三策略、調參與截止時間控制 | 保留以重現 |
| `training/test_final_experiments.py` | 新增：PCGrad、遮罩及調參測試 | 保留 |
| `training/final_report.py` | 新增：讀取既有驗證結果，輸出 REPORT.md、comparison.csv、files.json；不載入測試圖片 | 保留 |
| `training/FINAL_EXPERIMENTS.md` | 新增：計畫、規則、異動說明 | 保留 |
| 根 `README.md`、`training/README.md` | 更新：加入本實驗入口 | 保留 |
| `.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth` | 新增：官方 ImageNet 權重，約 20 MB；SHA256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` | 可刪，但下次從 ImageNet 訓練須重下載 |
| `training/runs/final_preflight_20261209/` | 新增：短程流程驗證；驗證後只清除此目錄內測試權重，保留小型紀錄 | 全部可刪，非正式成績 |
| `training/runs/final_20261209/` | 新增：正式結果、必要權重、log；不建立時間戳備份 | 比較表及部署選定前保留 |

不建立新 Python 環境，不安裝新套件。既有期中權重及既有備份本次不刪；只清理由本次程式建立、用途已結束的明確暫存檔，刪除會記錄。

短程驗證的首次嘗試因連續取樣沒有有效殘留標籤而中止，已改成各任務各類別抽樣；僅刪除本次新建失敗的 `final_preflight_20261209` 小型輸出後在同一路徑重跑，未觸及正式或歷史結果。

## 本次完成狀態

2026-12-10 01:19（台灣時間）已完成全部 9 次實驗，因三輪上限先達到而停止，未延長至 08:00。正式輸出約 190.6 MiB，保留各輪最佳權重共 12 份；全部正式 last.pt 與測試權重已清除，沒有新增備份副本。最終資料指紋與四份最佳候選重載檢查通過。完整結果、決策、驗證、限制與知識交付見 [REPORT.md](runs/final_20261209/REPORT.md)，此為本機實驗產物，未隨 Git 上傳。該訓練階段未執行測試集評估或遠端部署；後續狀態見下段。

## 後續最終評估（2026-12-11）

以上為 12/10 訓練階段的歷史紀錄。12/11 已完成鎖定模型的一次性測試與驗證集互補分析，見 [final_test/REPORT.md](runs/final_20261209/final_test/REPORT.md)。沒有重訓或改原有權重；新增 `training/final_evaluation.py`、`training/test_final_evaluation.py`，更新兩份 README 與本說明。新增產物只在 `runs/final_20261209/final_test/`：指標、預測 CSV、選擇鎖定、互補統計、交付報告與大小清單；沒有新增圖片、權重、環境、套件或備份，未刪除既有專案檔案。

主模型 PCGrad 第三輪、第二意見 joint 第二輪，在新模型 test 之前依 val 鎖定。三組 test 指標與期中歷史結果完整保存；即使獨立模型這次 test 平均較高，也不以 test 重選。簡單切換的增益很小，不宣稱已證明 Agent 決策有效。`--report-only` 只整理既有結果，不會重跑 test。遠端 Agent 和網站仍待實作。
